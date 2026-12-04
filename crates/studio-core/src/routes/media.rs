use crate::{
    authorized, engine, error, omni, omni_realtime, omni_runtime, InferenceGuard, Message, Studio,
};
use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::{atomic::Ordering, Arc};

pub(crate) async fn omni_count(
    State(studio): State<Arc<Studio>>,
    h: HeaderMap,
    Json(mut body): Json<Value>,
) -> Response {
    if !authorized(&h, &studio) {
        return error(StatusCode::UNAUTHORIZED, "Studio token required");
    }
    let _lifecycle = studio.lifecycle.lock().await;
    let settings = studio.settings.read().await.clone();
    if settings.engine != engine::Engine::Lfm3Omni
        || studio.active_requests.load(Ordering::SeqCst) != 0
    {
        return error(StatusCode::CONFLICT, "Select an idle qualified Omni engine");
    }
    let (port, key) = {
        let mut p = studio.process.lock().await;
        if !p.is_running() {
            return error(StatusCode::SERVICE_UNAVAILABLE, "Engine is offline");
        }
        (p.port, p.key.clone())
    };
    let user: Message = match body["messages"]
        .as_array()
        .and_then(|m| m.last())
        .and_then(|m| serde_json::from_value::<Message>(m.clone()).ok())
    {
        Some(m) if m.role == "user" => m,
        _ => return error(StatusCode::BAD_REQUEST, "Invalid Omni user message"),
    };
    let d = studio.document.read().await;
    if d.generating
        || body["conversationId"]
            .as_str()
            .is_some_and(|id| id != d.conversations.active_id)
    {
        return error(StatusCode::CONFLICT, "Conversation changed or generating");
    }
    let pending = d.prompt_with(user);
    body["messages"] = match omni_runtime::messages(&pending, &settings.omni) {
        Ok(m) => json!(m),
        Err(e) => return error(StatusCode::UNPROCESSABLE_ENTITY, e),
    };
    body["model"] = json!(omni::MODEL_ID);
    body["temperature"] = json!(0);
    match studio
        .check_omni(port, &key, &body, settings.omni.context)
        .await
    {
        Ok(tokens) => {
            Json(json!({"inputTokens":tokens,"context":settings.omni.context,"exact":true}))
                .into_response()
        }
        Err(e) => e.response(),
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct OmniImport {
    pub(super) path: String,
    pub(super) kind: omni::InputMode,
}
pub(crate) async fn omni_import(
    State(studio): State<Arc<Studio>>,
    h: HeaderMap,
    Json(input): Json<OmniImport>,
) -> Response {
    if !authorized(&h, &studio) {
        return error(StatusCode::UNAUTHORIZED, "Studio token required");
    }
    let root = studio.settings.read().await.omni.media_root.clone();
    let _assets = studio.omni_assets.lock().await;
    match tokio::task::spawn_blocking(move || {
        omni_runtime::import_asset(&root, &input.path, input.kind)
    })
    .await
    {
        Ok(Ok(asset)) => Json(json!(asset)).into_response(),
        Ok(Err(e)) => error(StatusCode::UNPROCESSABLE_ENTITY, e),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}
pub(crate) async fn omni_capabilities(State(studio): State<Arc<Studio>>, h: HeaderMap) -> Response {
    if !authorized(&h, &studio) {
        return error(StatusCode::UNAUTHORIZED, "Studio token required");
    }
    Json(omni::capabilities()).into_response()
}
pub(crate) async fn omni_realtime_route(
    State(studio): State<Arc<Studio>>,
    headers: HeaderMap,
    upgrade: axum::extract::ws::WebSocketUpgrade,
) -> Response {
    let browser_session = headers
        .get("origin")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|origin| {
            matches!(
                origin,
                "tauri://localhost"
                    | "http://tauri.localhost"
                    | "https://tauri.localhost"
                    | "http://127.0.0.1:5180"
            ) || origin == format!("http://127.0.0.1:{}", studio.port)
        })
        && headers
            .get("sec-websocket-protocol")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|protocols| {
                protocols
                    .split(',')
                    .any(|value| value.trim().strip_prefix("soliton-token.") == Some(&studio.token))
            });
    if !authorized(&headers, &studio) && !browser_session {
        return error(StatusCode::UNAUTHORIZED, "Studio token required");
    }
    let lifecycle = studio.lifecycle.lock().await;
    let settings = studio.settings.read().await.clone();
    if settings.engine != engine::Engine::Lfm3Omni {
        return error(StatusCode::SERVICE_UNAVAILABLE, "Omni must be selected");
    }
    let config = settings.omni.clone();
    let qualification = studio.omni_realtime_qualification;
    let approval = tokio::task::spawn_blocking(move || {
        let identity = config.verify()?;
        if identity["runtimeSha256"] != omni_runtime::REALTIME_RUNTIME_HASH {
            return Err("Native Realtime reservation capability required".into());
        }
        if qualification {
            return Ok(());
        }
        use std::io::Read;
        let mut bytes = Vec::new();
        std::fs::File::open(&config.realtime_evidence)
            .map_err(|e| e.to_string())?
            .take(65537)
            .read_to_end(&mut bytes)
            .map_err(|e| e.to_string())?;
        if bytes.len() > 65536 {
            return Err("Realtime evidence too large".into());
        }
        let proof = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|e| e.to_string())?
            .as_secs();
        omni_realtime::verify_audio_scope(&proof, &identity, now)
    })
    .await;
    if !matches!(approval, Ok(Ok(()))) {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "Realtime qualification required",
        );
    }
    if studio.active_requests.load(Ordering::SeqCst) != 0 {
        return error(StatusCode::CONFLICT, "Omni is busy");
    }
    let (port, key) = {
        let mut process = studio.process.lock().await;
        if !process.is_running() {
            return error(StatusCode::SERVICE_UNAVAILABLE, "Omni is offline");
        }
        (process.port, process.key.clone())
    };
    let inference = InferenceGuard::new(studio.clone()).await;
    drop(lifecycle);
    upgrade
        .protocols(["soliton.realtime"])
        .max_message_size(1024 * 1024)
        .on_upgrade(move |socket| async move {
            let _inference = inference;
            let _ = omni_realtime::relay_with_playback(
                socket,
                port,
                key,
                settings.omni.context.into(),
                browser_session.then_some(&studio.omni_playback),
            )
            .await;
        })
}

pub(crate) async fn omni_realtime_audio(
    State(studio): State<Arc<Studio>>,
    axum::extract::Path(id): axum::extract::Path<String>,
    headers: HeaderMap,
) -> Response {
    if !authorized(&headers, &studio) {
        return error(StatusCode::UNAUTHORIZED, "Studio token required");
    }
    let Ok(id) = uuid::Uuid::parse_str(&id) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    match studio.omni_playback.take(id).await {
        Some(bytes) => (
            [("content-type", "audio/wav"), ("cache-control", "no-store")],
            bytes,
        )
            .into_response(),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}
