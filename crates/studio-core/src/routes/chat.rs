use super::media::OmniImport;
use crate::{
    authorized, coded_error, engine, error, inference, native_gguf, omni, omni_runtime, push_log,
    InferenceGuard, Message, Studio,
};
use axum::{
    body::Body,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use serde_json::{json, Value};
use std::{
    sync::{atomic::Ordering, Arc},
    time::Duration,
};
use tokio::sync::oneshot;

const ENGINE_BODY_LIMIT: usize = 64 * 1024;
const ENGINE_ERROR_WINDOW: Duration = Duration::from_secs(1);
const MLX_BUSY_RETRY_INTERVAL: Duration = Duration::from_millis(25);
const OMNI_SLOT_POLL_INTERVAL: Duration = Duration::from_millis(100);

// The conversation and in-flight generation live here, rather than in a WebView.
fn plain_chat_messages(messages: &[Message]) -> Value {
    json!(messages
        .iter()
        .map(|m| json!({"role":m.role,"content":m.content}))
        .collect::<Vec<_>>())
}

async fn photon_chat_budget(
    studio: &Studio,
    port: u16,
    key: &str,
    messages: &[Message],
    output: u64,
) -> Result<Value, Response> {
    let invalid_reply = || {
        coded_error(
            StatusCode::BAD_GATEWAY,
            "tokenization_unavailable",
            "Could not verify the Photon token count",
        )
    };
    let mut response = studio
        .client
        .post(format!("http://127.0.0.1:{port}/count"))
        .bearer_auth(key)
        .json(&json!({"messages":plain_chat_messages(messages),"max_tokens":output}))
        .timeout(Duration::from_secs(15))
        .send()
        .await
        .map_err(|e| error(StatusCode::BAD_GATEWAY, e))?;
    let status = response.status();
    let bytes = read_engine_body(&mut response).await.ok_or_else(invalid_reply)?;
    let body: Value = serde_json::from_slice(&bytes).map_err(|_| invalid_reply())?;
    if !status.is_success() {
        return Err(error(
            status,
            body["error"]["message"].as_str().unwrap_or("Could not count chat tokens"),
        ));
    }
    let input = body["inputTokens"].as_u64().filter(|&n| n > 0).ok_or_else(invalid_reply)?;
    let context = body["context"].as_u64().filter(|&n| n > 0).ok_or_else(invalid_reply)?;
    let fits = input.checked_add(output).is_some_and(|total| total <= context);
    if body["outputTokens"].as_u64() != Some(output) || body["fits"].as_bool() != Some(fits) {
        return Err(invalid_reply());
    }
    Ok(body)
}

fn conversation_changed() -> Response {
    coded_error(
        StatusCode::CONFLICT,
        "conversation_changed",
        "Conversation changed; refresh before sending",
    )
}

fn generation_in_progress(message: &str) -> Response {
    coded_error(StatusCode::CONFLICT, "generation_in_progress", message)
}

fn photon_revision_content(
    document: &crate::Document,
    request: &Value,
    content: &str,
    context_profile: bool,
    language: &str,
) -> Result<Option<String>, Response> {
    let Some(selection) = request.get("photonRevisionSet") else {
        if context_profile && crate::photon::is_file_revision_request(content) {
            return Err(error(StatusCode::BAD_REQUEST, "Select the attached revisions before sending"));
        }
        return Ok(None);
    };
    if !context_profile {
        return Err(error(StatusCode::UNPROCESSABLE_ENTITY, "Select Three-axis PHOTON for text revisions"));
    }
    let selection = selection.as_str().filter(|value| !value.is_empty());
    if request["conversationId"].as_str() != Some(document.conversations.active_id.as_str())
        || selection != document.photon_revisions.id() || selection.is_none()
    {
        return Err(coded_error(StatusCode::CONFLICT, "photon_revisions_changed",
                               "The source versions changed. Refresh and try again."));
    }
    document.photon_revisions.request(content, language).map(Some)
        .map_err(|message| error(StatusCode::UNPROCESSABLE_ENTITY, message))
}

pub(crate) async fn chat_budget(
    State(studio): State<Arc<Studio>>,
    headers: HeaderMap,
    Json(input): Json<Value>,
) -> Response {
    if !authorized(&headers, &studio) {
        return error(StatusCode::UNAUTHORIZED, "Studio token required");
    }
    // Let a disconnected preview leave the queue before it acquires the engine.
    // Once admitted, finish the exchange and any media cleanup even on disconnect.
    let lifecycle = studio.lifecycle.clone().lock_owned().await;
    tokio::spawn(async move {
        let _lifecycle = lifecycle;
        let settings = studio.settings.read().await.clone();
        let (port, key, native, inkling_vision, strata_text_context) = {
            let mut process = studio.process.lock().await;
            if !process.is_running() {
                return error(StatusCode::SERVICE_UNAVAILABLE, "Engine is offline");
            }
            (process.port, process.key.clone(), native_gguf::Profile::active(process.memory.as_ref()),
                process.memory.as_ref().is_some_and(|m| m["inklingVision"] == true),
                process.memory.as_ref().and_then(|m| m["strataTextContext"].as_u64()))
        };
        let mlx = settings.engine == engine::Engine::VllmApple
            && settings.vllm.backend == "mlx_lm" && !settings.vllm.launch_evidence().is_empty();
        let prefix = settings.engine == engine::Engine::MlxPrefix;
        let omni = settings.engine == engine::Engine::Lfm3Omni;
        let photon = settings.engine == engine::Engine::Photon;
        let photon_context = photon && crate::photon::selected(&settings) == crate::photon::CONTEXT_MODEL;
        if !mlx && native.is_none() && !prefix && !omni && !photon && strata_text_context.is_none() {
            return error(StatusCode::UNPROCESSABLE_ENTITY, "Exact text counting is unavailable for this engine");
        }
        let media = match input.get("media") {
            None => None,
            Some(value) if omni || inkling_vision => match serde_json::from_value::<OmniImport>(value.clone()) {
                Ok(media) => Some(media),
                Err(_) => return error(StatusCode::BAD_REQUEST, "Invalid Omni media draft"),
            },
            Some(_) => return error(StatusCode::UNPROCESSABLE_ENTITY, "Select Omni for media counting"),
        };
        let Some(content) = input["content"].as_str().filter(|s| (!s.trim().is_empty() || media.is_some()) && s.len() <= 1_000_000) else {
            return error(StatusCode::BAD_REQUEST, "A plain-text draft is required");
        };
        let Some(output) = input["max_tokens"].as_u64().filter(|n| *n > 0 && *n <= u64::from(u32::MAX)) else {
            return error(StatusCode::BAD_REQUEST, "Positive output budget required");
        };
        let mut messages = {
            let doc = studio.document.read().await;
            if input["conversationId"].as_str() != Some(doc.conversations.active_id.as_str()) {
                return conversation_changed();
            }
            if doc.generating || studio.active_requests.load(Ordering::SeqCst) != 0 {
                return generation_in_progress("A conversation is already generating or the engine is busy");
            }
            let content = match photon_revision_content(&doc, &input, content, photon_context, &settings.language) {
                Ok(Some(content)) => content,
                Ok(None) => content.into(),
                Err(response) => return response,
            };
            let draft = Message { role: "user".into(), content, ..Message::default() };
            let has_media = |messages: &[Message]| messages.iter().any(|m| !m.attachments.is_empty());
            if photon_context {
                if has_media(&doc.messages) {
                    return error(StatusCode::UNPROCESSABLE_ENTITY, "Text counting requires a conversation without media");
                }
                // The evidence worker reads only the final user request.
                vec![draft]
            } else {
                let messages = doc.prompt_with(draft);
                if !omni && !inkling_vision && has_media(&messages) {
                    return error(StatusCode::UNPROCESSABLE_ENTITY, "Text counting requires a conversation without media");
                }
                messages
            }
        };
        if photon && crate::photon::selected(&settings) != crate::photon::MODEL {
            return match photon_chat_budget(&studio, port, &key, &messages, output).await {
                Ok(value) => Json(value).into_response(), Err(response) => response,
            };
        }
        if photon {
            let window = crate::photon::ChatWindow::new(&messages, output);
            return Json(json!({"inputTokens":window.input, "outputTokens":window.output,
                "context":crate::photon::CONTEXT, "fits":window.fits(), "omittedMessages":window.omitted})).into_response();
        }
        if omni || inkling_vision {
            let asset = if let Some(media) = media {
                let _assets = studio.omni_assets.lock().await;
                let root = settings.omni.media_root.clone();
                match tokio::task::spawn_blocking(move || {
                    omni_runtime::PreviewAsset::import(&root, &media.path, media.kind)
                }).await {
                    Ok(Ok(asset)) => Some(asset),
                    Ok(Err(reason)) => return error(StatusCode::UNPROCESSABLE_ENTITY, reason),
                    Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, e),
                }
            } else {
                None
            };
            if let Some(asset) = &asset {
                messages.last_mut().unwrap().attachments.push(asset.attachment.clone());
            }
            if inkling_vision {
                let rendered = match native_gguf::messages(&messages, &settings.omni.media_root) {
                    Ok(rendered) => rendered,
                    Err(reason) => return error(StatusCode::UNPROCESSABLE_ENTITY, reason),
                };
                let mut body = json!({"model":"inkling-2-mini","messages":rendered,"max_tokens":output,"stream":true});
                return match native_gguf::count_chat(native_gguf::Profile::Inkling, &studio.client, port, &key, &mut body, true).await {
                    Ok((count, output)) => Json(json!({"inputTokens":count,"outputTokens":output,"context":native_gguf::CONTEXT,
                        "fits":count.checked_add(output).is_some_and(|total| total <= native_gguf::CONTEXT)})).into_response(),
                    Err(response) => response,
                };
            }
            let rendered = match omni_runtime::messages(&messages, &settings.omni) {
                Ok(rendered) => rendered,
                Err(reason) => return error(StatusCode::UNPROCESSABLE_ENTITY, reason),
            };
            let body = json!({"model":omni::MODEL_ID,"messages":rendered,"max_tokens":output,
                "temperature":0,"stream":true,"stream_options":{"include_usage":true}});
            let context = u64::from(settings.omni.context);
            return match studio.omni_token_count(port, &key, &body, None).await {
                Ok(count) => Json(json!({"inputTokens":count,"outputTokens":output,"context":context,
                    "fits":count.checked_add(output).is_some_and(|total| total <= context)})).into_response(),
                Err(e) => e.response(),
            };
        }
        if prefix {
            // The qualified worker rejects over-budget tokenization requests without a count.
            // Reserve its minimum output to obtain the count whenever the input can fit.
            let output = output.clamp(1, 128);
            let body = json!({"model":"default_model","messages":plain_chat_messages(&messages),
                "max_tokens":1,"temperature":0,"seed":0,"stream":true,
                "stream_options":{"include_usage":true}});
            return match studio.count_prefix(port, &key, &body).await {
                Ok(count) => Json(json!({"inputTokens":count,"outputTokens":output,"context":512,
                    "fits":count.is_some_and(|n| n + output <= 512)})).into_response(),
                Err(response) => response,
            };
        }
        let mut body = json!({"messages":plain_chat_messages(&messages),"max_tokens":output,"stream":true});
        let (count, context) = if let Some(profile) = native {
            match native_gguf::count_chat(profile, &studio.client, port, &key, &mut body, false).await {
                Ok((count, _)) => (count, native_gguf::CONTEXT),
                Err(response) => return response,
            }
        } else if let Some(context) = strata_text_context {
            match native_gguf::input_token_count("Strata Gemma 3", &studio.client, port, &key, &body).await {
                Ok(count) => (count, context),
                Err(response) => return response,
            }
        } else {
            match studio.token_counter.lock().await.count_chat(&settings, &body).await {
                Ok(count) => (count, u64::from(settings.vllm.context)),
                Err(rejection) => return rejection.response(),
            }
        };
        Json(json!({"inputTokens":count,"outputTokens":output,"context":context,
            "fits":count.checked_add(output).is_some_and(|total| total <= context)})).into_response()
    }).await.unwrap_or_else(|e| error(StatusCode::INTERNAL_SERVER_ERROR, e))
}

pub(crate) async fn chat(
    State(s): State<Arc<Studio>>,
    h: HeaderMap,
    Json(mut body): Json<Value>,
) -> Response {
    let received = std::time::Instant::now();
    if !authorized(&h, &s) {
        return error(StatusCode::UNAUTHORIZED, "Studio token required");
    }
    let user = body["messages"]
        .as_array()
        .and_then(|a| a.last())
        .and_then(|v| serde_json::from_value::<Message>(v.clone()).ok());
    let mut user = match user {
        Some(m)
            if m.role == "user"
                && (!m.content.trim().is_empty() || !m.attachments.is_empty())
                && m.content.len() <= 1_000_000 =>
        {
            m
        }
        _ => return error(StatusCode::BAD_REQUEST, "Invalid user message"),
    };
    let waiting = std::time::Instant::now();
    let lifecycle = s.lifecycle.lock().await;
    let lifecycle_wait_ms = waiting.elapsed().as_secs_f64() * 1000.0;
    let (port, key, engine_session, native, inkling_vision, strata_text_context) = {
        let mut p = s.process.lock().await;
        if !p.is_running() {
            return error(StatusCode::SERVICE_UNAVAILABLE, "Engine is offline");
        }
        (
            p.port,
            p.key.clone(),
            p.metrics_session.clone(),
            native_gguf::Profile::active(p.memory.as_ref()),
            p.memory
                .as_ref()
                .is_some_and(|m| m["inklingVision"] == true),
            p.memory.as_ref().and_then(|m| m["strataTextContext"].as_u64()),
        )
    };
    let settings = s.settings.read().await.clone();
    if settings.engine == engine::Engine::VllmApple {
        body["model"] = json!(if settings.vllm.backend == "mlx_lm" {
            "default_model"
        } else {
            &settings.vllm.model
        });
        body["stream_options"] = json!({"include_usage":true});
    }
    let is_photon = settings.engine == engine::Engine::Photon;
    let photon_general = is_photon && crate::photon::selected(&settings) != crate::photon::MODEL;
    let photon_context = is_photon && crate::photon::selected(&settings) == crate::photon::CONTEXT_MODEL;
    if is_photon {
        body["model"] = json!(crate::photon::model_id(&settings));
    }
    let is_prefix = settings.engine == engine::Engine::MlxPrefix;
    if is_prefix {
        body["model"] = json!("default_model");
        body["temperature"] = json!(0);
        body["seed"] = json!(0);
        body["max_tokens"] = json!(body["max_tokens"].as_u64().unwrap_or(128).clamp(1, 128));
        body["stream_options"] = json!({"include_usage":true});
    }
    let is_omni = settings.engine == engine::Engine::Lfm3Omni;
    let omni_settings = settings.omni.clone();
    if is_omni {
        body["model"] = json!(omni::MODEL_ID);
        body["temperature"] = json!(0);
        body["stream_options"] = json!({"include_usage":true});
    }
    if !is_omni && !inkling_vision && !user.attachments.is_empty() {
        return error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "Media requires the qualified Omni engine",
        );
    }
    let engine_label = settings.engine.label().to_string();
    let is_managed_mlx =
        settings.engine == engine::Engine::VllmApple && settings.vllm.backend == "mlx_lm";
    let mut tracker = inference::Tracker::new("chat", body["model"].as_str().unwrap_or(""));
    if photon_context {
        body["soliton_include_evidence"] = json!(true);
    }
    tracker.info.metrics.engine = Some(engine_label);
    tracker.begin_gateway(received);
    let gateway = tracker.info.metrics.gateway.as_mut().unwrap();
    gateway.engine_session = engine_session;
    gateway.lifecycle_wait_ms = Some(lifecycle_wait_ms);
    let (conversation, revision, pending) = {
        let d = s.document.read().await;
        if body["conversationId"]
            .as_str()
            .is_some_and(|id| id != d.conversations.active_id)
        {
            return conversation_changed();
        }
        if d.generating {
            return generation_in_progress("A conversation is already generating");
        }
        if is_omni && s.active_requests.load(Ordering::SeqCst) != 0 {
            return generation_in_progress("Omni inference or media processing is busy");
        }
        if d.messages.len() >= 1000 {
            return error(StatusCode::BAD_REQUEST, "Start a new conversation");
        }
        match photon_revision_content(&d, &body, &user.content, photon_context, &settings.language) {
            Ok(Some(content)) => user.content = content,
            Ok(None) => {}
            Err(response) => return response,
        }
        let pending = if photon_context {
            if d.messages.iter().any(|m| !m.attachments.is_empty()) {
                return error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "Conversation contains Omni media; use Omni or a new conversation",
                );
            }
            vec![user.clone()]
        } else {
            d.prompt_with(user.clone())
        };
        (d.conversations.active_id.clone(), d.messages_revision, pending)
    };
    if photon_context {
        tracker.capture_photon_evidence(&user.content);
    }
    body.as_object_mut().unwrap().remove("photonRevisionSet");
    tracker.admission_started();
    if is_omni {
        let messages = match omni_runtime::messages(&pending, &omni_settings) {
            Ok(v) => v,
            Err(e) => return error(StatusCode::UNPROCESSABLE_ENTITY, e),
        };
        body["messages"] = json!(messages);
        if let Err(e) = s.check_omni(port, &key, &body, omni_settings.context).await {
            tracker.reject();
            s.record_request(tracker.info.metrics.clone()).await;
            return e.response();
        }
    } else {
        if !inkling_vision && pending.iter().any(|m| !m.attachments.is_empty()) {
            return error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "Conversation contains Omni media; use Omni or a new conversation",
            );
        }
        body["messages"] = if photon_general {
            let Some(output) = body.get("max_tokens").map_or(Some(256), Value::as_u64).filter(|n| *n > 0) else {
                return error(StatusCode::BAD_REQUEST, "Positive output budget required");
            };
            match photon_chat_budget(&s, port, &key, &pending, output).await {
                Ok(count) if count["fits"] == true => plain_chat_messages(&pending),
                Ok(_) => return coded_error(StatusCode::UNPROCESSABLE_ENTITY, "context_length_exceeded",
                    "The conversation and output budget exceed this model's context."),
                Err(response) => return response,
            }
        } else if is_photon {
            let requested = body.get("max_tokens").map_or(Some(64), Value::as_u64);
            let Some(requested) = requested.filter(|n| *n > 0) else {
                return error(StatusCode::BAD_REQUEST, "Positive output budget required");
            };
            let window = crate::photon::ChatWindow::new(&pending, requested);
            if !window.fits() {
                tracker.reject();
                s.record_request(tracker.info.metrics.clone()).await;
                return coded_error(StatusCode::UNPROCESSABLE_ENTITY, "photon_input_too_long",
                    "The current message and system instructions exceed the Photon context. Shorten the text or attachment.");
            }
            body["max_tokens"] = json!(window.output);
            window.messages(&pending)
        } else if inkling_vision {
            match native_gguf::messages(&pending, &omni_settings.media_root) {
                Ok(rendered) => rendered,
                Err(reason) => return error(StatusCode::UNPROCESSABLE_ENTITY, reason),
            }
        } else {
            plain_chat_messages(&pending)
        };
        if let Some(profile) = native {
            if s.active_requests.load(Ordering::SeqCst) != 0 {
                return generation_in_progress("Native GGUF inference is busy");
            }
            body.as_object_mut().unwrap().remove("conversationId");
            body["model"] = json!(profile.alias());
            body["stream_options"] = json!({"include_usage":true});
            if let Err(response) =
                native_gguf::admit(profile, &s.client, port, &key, &mut body, inkling_vision).await
            {
                tracker.reject();
                s.record_request(tracker.info.metrics.clone()).await;
                return response;
            }
        }
        if let Some(context) = strata_text_context {
            body["stream_options"] = json!({"include_usage":true});
            if let Err(response) =
                native_gguf::admit_gemma3_text(&s.client, port, &key, &body, context).await
            {
                tracker.reject();
                s.record_request(tracker.info.metrics.clone()).await;
                return response;
            }
        }
        if is_prefix {
            body.as_object_mut().unwrap().remove("conversationId");
            if s.active_requests.load(Ordering::SeqCst) != 0 {
                return generation_in_progress("MLX SSD inference is busy");
            }
            if let Err(response) = s.check_prefix(port, &key, &body).await {
                tracker.reject();
                s.record_request(tracker.info.metrics.clone()).await;
                return response;
            }
        }
        if let Err(rejection) = s
            .token_counter
            .lock()
            .await
            .check(&settings, &body)
            .await
        {
            tracker.reject();
            s.record_request(tracker.info.metrics.clone()).await;
            return rejection.response();
        }
    }
    let inference = {
        let mut d = s.document.write().await;
        // The engine lifecycle is held during admission, but the user may
        // switch or edit the active conversation while the tokenizer runs.
        if d.conversations.active_id != conversation || d.messages_revision != revision {
            return conversation_changed();
        }
        if d.generating {
            return generation_in_progress("A conversation is already generating");
        }
        let inference = InferenceGuard::new(s.clone()).await;
        d.generating = true;
        d.conversations.touch();
        let mut user = user;
        user.inference = None;
        d.messages_mut().push(user);
        body["stream"] = json!(true);
        d.messages_mut().push(Message {
            attachments: Vec::new(),
            role: "assistant".into(),
            content: String::new(),
            inference: Some(tracker.info.clone()),
        });
        inference
    };
    body.as_object_mut().unwrap().remove("conversationId");
    drop(lifecycle);
    if is_omni {
        body["_ssdConversation"] = json!(conversation);
    }
    dispatch_chat(
        s,
        inference,
        tracker,
        port,
        key,
        body,
        is_omni,
        is_managed_mlx,
    )
    .await
}

enum OmniDispatchState {
    Unconfirmed,
    Processing,
}

async fn omni_worker_running(studio: &Studio, port: u16, key: &str) -> bool {
    let mut process = studio.process.lock().await;
    process.port == port
        && process.key == key
        && process
            .child
            .as_mut()
            .is_some_and(|child| !matches!(child.try_wait(), Ok(Some(_))))
}

async fn wait_for_omni_worker_exit(studio: &Studio, port: u16, key: &str) {
    while omni_worker_running(studio, port, key).await {
        tokio::time::sleep(OMNI_SLOT_POLL_INTERVAL).await;
    }
}

async fn wait_for_omni_slot_idle(
    studio: &Studio,
    port: u16,
    key: &str,
    mut state: OmniDispatchState,
) {
    #[derive(serde::Deserialize)]
    struct Slot {
        id: usize,
        is_processing: bool,
    }

    push_log(
        &studio.logs,
        match state {
            OmniDispatchState::Unconfirmed => "[studio] Omni dispatch was interrupted before generation was confirmed. Waiting for a busy-to-idle transition. Restart the engine if it stays unavailable.",
            OmniDispatchState::Processing => "[studio] Waiting for Omni slot after an interrupted response",
        }.into(),
    )
    .await;
    while omni_worker_running(studio, port, key).await {
        if let Ok(response) = studio
            .client
            .get(format!("http://127.0.0.1:{port}/slots"))
            .bearer_auth(key)
            .timeout(Duration::from_secs(1))
            .send()
            .await
        {
            if response.status().is_success() {
                if let Ok(
                    [Slot {
                        id: 0,
                        is_processing,
                    }],
                ) = response.json::<[Slot; 1]>().await
                {
                    // Native slot probes have priority over queued completion requests.
                    // An idle observation alone cannot clear an unacknowledged dispatch.
                    if is_processing {
                        state = OmniDispatchState::Processing;
                    } else if matches!(state, OmniDispatchState::Processing) {
                        return;
                    }
                }
            }
        }
        tokio::time::sleep(OMNI_SLOT_POLL_INTERVAL).await;
    }
}

async fn fail_omni_ssd_dispatch(
    studio: Arc<Studio>,
    guard: InferenceGuard,
    tracker: inference::Tracker,
    port: u16,
    key: String,
) -> Response {
    finish_chat(&studio, tracker, "error").await;
    tokio::spawn(async move {
        let _guard = guard;
        wait_for_omni_slot_idle(&studio, port, &key, OmniDispatchState::Unconfirmed).await;
    });
    error(StatusCode::BAD_GATEWAY, "Omni SSD slot operation failed")
}

async fn recover_interrupted_omni_stream(
    studio: &Studio,
    port: u16,
    key: &str,
    mut response: reqwest::Response,
    mut saw_content: bool,
    cancelled: bool,
) {
    if cancelled && !saw_content {
        // Keep post-disconnect tokens separate from the completed transcript.
        let mut discarded = inference::Tracker::new("chat", "");
        let drain = async {
            loop {
                match response.chunk().await {
                    Ok(Some(bytes)) => {
                        discarded.feed(&bytes);
                        if !discarded.answer.is_empty() {
                            return Some(true);
                        }
                    }
                    Ok(None) => return None,
                    Err(_) => return Some(false),
                }
            }
        };
        let seen = tokio::select! {
            biased;
            _ = wait_for_omni_worker_exit(studio, port, key) => return,
            seen = drain => seen,
        };
        let Some(seen) = seen else { return };
        saw_content = seen;
    }
    drop(response);
    let state = if saw_content {
        OmniDispatchState::Processing
    } else {
        OmniDispatchState::Unconfirmed
    };
    wait_for_omni_slot_idle(studio, port, key, state).await;
}

pub(crate) async fn dispatch_chat(
    s: Arc<Studio>,
    inference: InferenceGuard,
    tracker: inference::Tracker,
    port: u16,
    key: String,
    body: Value,
    is_omni: bool,
    is_managed_mlx: bool,
) -> Response {
    let (mut reply, response) = oneshot::channel();
    // Keep ownership of the admitted turn and its cleanup after the handler exits.
    tokio::spawn(async move {
        if let Some(response) = dispatch_owned_chat(
            s, inference, tracker, port, key, body, is_omni, is_managed_mlx, &mut reply,
        )
        .await
        {
            let _ = reply.send(response);
        }
    });
    response
        .await
        .unwrap_or_else(|e| error(StatusCode::INTERNAL_SERVER_ERROR, e))
}

async fn finish_chat(studio: &Studio, mut tracker: inference::Tracker, fallback: &str) {
    tracker.finish(fallback, false);
    let metrics = tracker.info.metrics.clone();
    {
        let mut document = studio.document.write().await;
        document.generating = false;
        document.conversations.touch();
        if let Some(last) = document.messages_mut().last_mut() {
            last.content = tracker.answer;
            last.inference = Some(tracker.info);
        }
    }
    studio.record_request(metrics).await;
    if let Err(e) = studio.persist().await {
        push_log(&studio.logs, format!("[studio] Save failed: {e}")).await;
    }
}

async fn read_engine_body(response: &mut reqwest::Response) -> Option<Vec<u8>> {
    if response.content_length().is_some_and(|bytes| bytes > ENGINE_BODY_LIMIT as u64) {
        return None;
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = response.chunk().await.ok()? {
        if chunk.len() > ENGINE_BODY_LIMIT - bytes.len() {
            return None;
        }
        bytes.extend_from_slice(&chunk);
    }
    Some(bytes)
}

async fn dispatch_owned_chat(
    s: Arc<Studio>,
    inference: InferenceGuard,
    mut tracker: inference::Tracker,
    port: u16,
    key: String,
    mut body: Value,
    is_omni: bool,
    is_managed_mlx: bool,
    reply: &mut oneshot::Sender<Response>,
) -> Option<Response> {
    if reply.is_closed() {
        finish_chat(&s, tracker, "cancelled").await;
        return None;
    }
    let conversation = body
        .as_object_mut()
        .and_then(|body| body.remove("_ssdConversation"));
    let cache = s
        .process
        .lock()
        .await
        .omni_ssd
        .clone()
        .filter(|cache| is_omni && cache.matches(&key));
    let mut snapshot = None;
    let mut cache_status = "miss";
    if let (Some(cache), Some(conversation), Some(messages)) = (
        &cache,
        conversation.as_ref().and_then(Value::as_str),
        body["messages"].as_array(),
    ) {
        // Every diagnostic request starts with an erased slot, including misses and media.
        if cache.action(&s.client, port, "erase").await.is_err() {
            return Some(fail_omni_ssd_dispatch(s, inference, tracker, port, key).await);
        }
        if messages
            .iter()
            .all(|message| message["content"].is_string())
        {
            snapshot = Some(cache.identity(conversation, messages));
            if messages.len() >= 3 {
                let predecessor = cache.identity(conversation, &messages[..messages.len() - 2]);
                let reader = cache.clone();
                if matches!(
                    tokio::task::spawn_blocking(move || reader.restore(&predecessor)).await,
                    Ok(Ok(true))
                ) {
                    push_log(&s.logs, "[studio] Omni SSD restoring".into()).await;
                    tokio::time::sleep(cache.verification_delay).await;
                    let restored = cache.action(&s.client, port, "restore").await.is_ok();
                    if !restored {
                        return Some(fail_omni_ssd_dispatch(s, inference, tracker, port, key).await);
                    }
                    cache.clear();
                    cache_status = "hit";
                    push_log(&s.logs, "[studio] Omni SSD cache restored".into()).await;
                }
            }
        }
    }
    if reply.is_closed() {
        finish_chat(&s, tracker, "cancelled").await;
        return None;
    }
    tracker.dispatched();
    let upstream = {
        let send = || {
            s.client
                .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
                .bearer_auth(&key)
                .json(&body)
                .send()
        };
        let mut upstream = std::pin::pin!(async {
            let mut retry_deadline = None;
            loop {
                let mut response = send().await?;
                let headers_at = std::time::Instant::now();
                let status = response.status();
                if status.is_success() {
                    return Ok::<_, reqwest::Error>((response, None, headers_at));
                }
                let busy_status = is_managed_mlx && status == StatusCode::SERVICE_UNAVAILABLE;
                let read_deadline = tokio::time::Instant::now() + ENGINE_ERROR_WINDOW;
                let deadline = if busy_status {
                    *retry_deadline.get_or_insert(read_deadline)
                } else {
                    read_deadline
                };
                let bytes = tokio::time::timeout_at(deadline, read_engine_body(&mut response))
                    .await
                    .ok()
                    .flatten();
                // Only a complete, explicit pre-generation refusal may be retried.
                let retry = busy_status && bytes.as_deref().is_some_and(|bytes| {
                    serde_json::from_slice::<Value>(bytes).is_ok_and(|body| {
                        matches!(body["error"]["code"].as_str(), Some("server_busy" | "engine_busy"))
                    })
                });
                let next = tokio::time::Instant::now() + MLX_BUSY_RETRY_INTERVAL;
                if !retry || next >= deadline {
                    return Ok((response, bytes, headers_at));
                }
                tokio::time::sleep_until(next).await;
            }
        });
        tokio::select! {
            biased;
            // Poll the dispatch before handling a simultaneous disconnect. A
            // completion that already reached Omni may still be queued natively.
            result = &mut upstream => result,
            _ = reply.closed() => {
                if is_omni {
                    let recovery = async {
                        let result = tokio::select! {
                            biased;
                            _ = wait_for_omni_worker_exit(&s, port, &key) => return,
                            result = upstream => result,
                        };
                        match result {
                            Ok((response, _, _)) if response.status().is_success() => {
                                recover_interrupted_omni_stream(&s, port, &key, response, false, true).await;
                            }
                            Err(error) if !error.is_connect() && !error.is_builder() => {
                                wait_for_omni_slot_idle(&s, port, &key, OmniDispatchState::Unconfirmed).await;
                            }
                            _ => {}
                        }
                    };
                    tokio::join!(finish_chat(&s, tracker, "cancelled"), recovery);
                } else {
                    finish_chat(&s, tracker, "cancelled").await;
                }
                return None;
            }
        }
    };
    if let Ok((_, _, headers_at)) = &upstream {
        tracker.upstream_headers_received_at(*headers_at);
    }
    let mut response = match upstream {
        Ok((r, _, _)) if r.status().is_success() => r,
        other => {
            finish_chat(&s, tracker, "error").await;
            return Some(match other {
                Ok((r, Some(bytes), _)) => (r.status(), bytes).into_response(),
                Ok((r, None, _)) => {
                    let settings = s.settings.read().await;
                    let message = match settings.language.as_str() {
                        "ja" => "推論エンジンのエラー応答が途中で途切れたか、サイズの上限を超えました。",
                        "zh" => "推理引擎的错误响应不完整，或超出了大小限制。",
                        _ => "Engine returned an incomplete or oversized error response",
                    };
                    error(r.status(), message)
                }
                Err(e) => {
                    if is_omni && !e.is_connect() && !e.is_builder() {
                        tokio::spawn(async move {
                            let _inference = inference;
                            wait_for_omni_slot_idle(&s, port, &key, OmniDispatchState::Unconfirmed)
                                .await;
                        });
                    }
                    error(StatusCode::BAD_GATEWAY, e)
                }
            });
        }
    };
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<axum::body::Bytes, std::io::Error>>(8);
    let report_cache = cache.is_some();
    tokio::spawn(async move {
        let _inference = inference;
        let mut fallback = "error";
        let mut transport_lost = false;
        loop {
            let chunk = tokio::select! {
                biased;
                _ = tx.closed() => { fallback = "cancelled"; break }
                chunk = response.chunk() => chunk,
            };
            match chunk {
                Ok(Some(bytes)) => {
                    let previous_answer_len = tracker.answer.len();
                    if tracker.feed(&bytes) {
                        let mut d = s.document.write().await;
                        if let Some(last) = d.messages_mut().last_mut() {
                            if last.content.len() == previous_answer_len {
                                last.content.push_str(&tracker.answer[previous_answer_len..]);
                            } else {
                                last.content.clone_from(&tracker.answer);
                            }
                            last.inference = Some(tracker.info.clone());
                        }
                    }
                    if tx.send(Ok(bytes)).await.is_err() {
                        fallback = "cancelled";
                        break;
                    }
                }
                Ok(None) => {
                    tracker.finish_event_stream();
                    break;
                }
                Err(e) => {
                    transport_lost = true;
                    tracker.transport_failed();
                    let _ = tx.send(Err(std::io::Error::other(e))).await;
                    break;
                }
            }
        }
        let cancelled = fallback == "cancelled";
        if is_omni && (transport_lost || cancelled) {
            let saw_content = !tracker.answer.is_empty();
            drop(tx);
            // Slot recovery keeps the inference guard, independently of the finished turn.
            tokio::join!(
                finish_chat(&s, tracker, fallback),
                recover_interrupted_omni_stream(&s, port, &key, response, saw_content, cancelled),
            );
            return;
        }
        drop(response);
        if fallback != "cancelled"
            && !transport_lost
            && tracker.info.metrics.status != "error"
            && tracker.info.metrics.finish_reason.as_deref() == Some("stop")
        {
            if let (Some(cache), Some(identity)) = (cache, snapshot) {
                push_log(&s.logs, "[studio] Omni SSD saving".into()).await;
                tokio::time::sleep(cache.verification_delay).await;
                let exported = cache.action(&s.client, port, "save").await;
                if exported.is_ok() {
                    let writer = cache.clone();
                    if matches!(
                        tokio::task::spawn_blocking(move || writer.save(&identity)).await,
                        Ok(Ok(()))
                    ) {
                        push_log(&s.logs, "[studio] Omni SSD cache saved".into()).await;
                    }
                } else if exported.is_err_and(|error| !error.is_status()) {
                    wait_for_omni_slot_idle(&s, port, &key, OmniDispatchState::Unconfirmed).await;
                }
                cache.clear();
            }
        }
        finish_chat(&s, tracker, fallback).await;
    });
    let mut r = Response::new(Body::from_stream(
        tokio_stream::wrappers::ReceiverStream::new(rx),
    ));
    if report_cache {
        r.headers_mut().insert(
            "x-soliton-omni-ssd",
            axum::http::HeaderValue::from_static(cache_status),
        );
    }
    r.headers_mut()
        .insert("content-type", "text/event-stream".parse().unwrap());
    r.headers_mut()
        .insert("cache-control", "no-cache".parse().unwrap());
    Some(r)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{routing::post, Router};

    #[tokio::test]
    async fn photon_budget_accepts_exact_counts_and_rejects_inconsistent_replies() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let replies = Arc::new(std::sync::Mutex::new([
            (StatusCode::OK, json!({"inputTokens":12,"outputTokens":8,"context":20,"fits":true})),
            (StatusCode::OK, json!({"inputTokens":13,"outputTokens":8,"context":20,"fits":false})),
            (StatusCode::CONFLICT, json!({"error":{"message":"Photon generation is busy"}})),
            (StatusCode::OK, json!({"inputTokens":13,"outputTokens":8,"context":20,"fits":true})),
            (StatusCode::OK, json!({"inputTokens":12,"outputTokens":7,"context":20,"fits":true})),
            (StatusCode::OK, json!({"inputTokens":12,"outputTokens":8,"context":20,"fits":true,
                "extra":"x".repeat(ENGINE_BODY_LIMIT)})),
        ].into_iter()));
        let backend = Router::new().route("/count", post(move || {
            let (status, value) = replies.lock().unwrap().next().unwrap();
            async move { (status, Json(value)) }
        }));
        let server = tokio::spawn(async move { axum::serve(listener, backend).await.unwrap() });
        let studio = Studio::new(std::path::PathBuf::new(), 8080);
        let messages = [Message { role: "user".into(), content: "Test".into(), ..Message::default() }];
        let budget = || photon_chat_budget(&studio, port, "fixture", &messages, 8);

        assert_eq!(budget().await.unwrap()["fits"], true);
        assert_eq!(budget().await.unwrap()["fits"], false);
        assert_eq!(budget().await.unwrap_err().status(), StatusCode::CONFLICT);
        for _ in 0..3 {
            assert_eq!(budget().await.unwrap_err().status(), StatusCode::BAD_GATEWAY);
        }
        server.abort();
    }
}
