use crate::{
    authorized, engine, error, inference, native_gguf, omni_runtime, InferenceGuard, Message, Studio,
};
use axum::{
    body::Body,
    extract::{Request, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use serde_json::{json, Value};
use std::sync::{atomic::Ordering, Arc};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum RetryConstraint {
    Ok,
    YesNo,
}

// Exact evidence and controller bytes from the certified diagnostic profile.
pub(crate) fn qualified_ack_constraint(settings: &engine::VllmSettings) -> Option<RetryConstraint> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    fn matches(path: &std::path::Path, expected: &str) -> bool {
        let Ok(file) = std::fs::File::open(path) else {
            return false;
        };
        let mut bytes = Vec::new();
        file.take(65537).read_to_end(&mut bytes).is_ok()
            && bytes.len() <= 65536
            && Sha256::digest(bytes)
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>()
                == expected
    }

    if settings.backend != "mlx_lm"
        || settings.context != 4096
        || settings.kv_cache_mib != 1536
        || settings.allocator_cache_mib != 512
    {
        return None;
    }
    let launcher = std::path::Path::new(&settings.root).join("vllm_apple/mlx_internal_spans.py");
    let evidence = std::path::Path::new(&settings.evidence);
    [
        (
            RetryConstraint::Ok,
            "3fe156b8527016f9d8ae63c43ba133a8da4e7d2b3b8a1df1a01bf84c4ebd00ac",
            "655f5454d7b275d135d1a332b0d0d43f89ce0423c91963ef4929e1a86c0e4143",
        ),
        (
            RetryConstraint::YesNo,
            "bf2484cc2fe3d6171ee75105bd2548f06c72772c8b2cf6d6e6a8c4f067236c42",
            "b67df33fa7d83f00c1e01816799dc1f4dc5de7b468cecf0f4b5d60b15a629324",
        ),
    ]
    .into_iter()
    .find_map(|(kind, source, proof)| {
        (matches(&launcher, source) && matches(evidence, proof)).then_some(kind)
    })
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct OutputValidation {
    one_of: Vec<String>,
    #[serde(default)]
    quote_previous_user: bool,
    #[serde(default)]
    retry_once: bool,
    retry_language: Option<RetryLanguage>,
    #[serde(default)]
    retry_acknowledgement: bool,
    #[serde(default)]
    constrain_ok_retry: bool,
    #[serde(default)]
    constrain_yes_no_retry: bool,
}

#[derive(serde::Deserialize)]
enum RetryLanguage {
    #[serde(rename = "en")]
    English,
    #[serde(rename = "ja")]
    Japanese,
    #[serde(rename = "zh-CN")]
    SimplifiedChinese,
}

impl RetryLanguage {
    fn acknowledgement(&self) -> &'static str {
        match self {
            Self::English => "Acknowledge the update. Reply only OK (two letters, no period).",
            Self::Japanese => "変更を確認し、英字2文字のOKだけを返してください。句読点は不要です。",
            Self::SimplifiedChinese => "确认更改，只回复两个字母 OK，不加句号。",
        }
    }

    fn instruction(&self, allowed: &[String]) -> String {
        let single = matches!(allowed, [text] if !text.chars().any(char::is_control));
        let format = match (self, single) {
            (Self::English, true) => "Copy this answer exactly:",
            (Self::Japanese, true) => "次の答えだけをそのまま出力：",
            (Self::SimplifiedChinese, true) => "只原样输出以下答案：",
            (Self::English, false) => "Output one listed string only, without quotes:",
            (Self::Japanese, false) => "次の候補から1つだけ、引用符なしで出力：",
            (Self::SimplifiedChinese, false) => "只输出一个候选字符串，不加引号：",
        };
        if single {
            format!("{format}\n{}", allowed[0])
        } else {
            format!("{format}\n{}", json!(allowed))
        }
    }
}

impl OutputValidation {
    fn from_request(mut raw: Value, request: &Value) -> Option<Self> {
        let quote = raw.get("quote_previous_user") == Some(&Value::Bool(true));
        if quote {
            if raw.get("one_of").is_some() || !native_gguf::plain_text_chat(request) {
                return None;
            }
            let (last, history) = request["messages"].as_array()?.split_last()?;
            if last["role"] != "user" {
                return None;
            }
            let text = history.iter().rev().find(|m| m["role"] == "user")?["content"].as_str()?;
            if text.trim().is_empty() || text.len() > 4096
                || text.contains(['\r', '\n', '\u{000b}', '\u{000c}', '\u{001c}', '\u{001d}', '\u{001e}', '\u{0085}', '\u{2028}', '\u{2029}'])
            {
                return None;
            }
            raw["one_of"] = json!([text]);
        }
        let rule: Self = serde_json::from_value(raw).ok()?;
        if quote && (rule.constrain_ok_retry || rule.constrain_yes_no_retry || rule.retry_acknowledgement) {
            return None;
        }
        Some(rule)
    }

    fn validate(&self, response: &mut Vec<u8>) -> Option<bool> {
        let mut value = serde_json::from_slice::<Value>(response).ok()?;
        let [choice] = value["choices"].as_array()?.as_slice() else {
            return None;
        };
        if choice["finish_reason"] != "stop" || !choice["message"]["tool_calls"].is_null() {
            return None;
        }
        let text = choice["message"]["content"].as_str()?;
        if !self.quote_previous_user {
            return Some(self.one_of.iter().any(|allowed| text.trim() == allowed));
        }
        let literal = &self.one_of[0];
        if text == literal {
            return Some(true);
        }
        // Only remove whitespace outside a complete verbatim span. Never
        // manufacture missing source whitespace or rewrite scored token data.
        if text.trim() != literal.trim() || !text.contains(literal) || !choice["logprobs"].is_null() {
            return Some(false);
        }
        value["choices"][0]["message"]["content"] = json!(literal);
        *response = serde_json::to_vec(&value).ok()?;
        Some(true)
    }

    fn retry_body(&self, value: &Value) -> Option<Value> {
        if !self.retry_once {
            return None;
        }
        let mut retry = value.clone();
        let last = retry.get_mut("messages")?.as_array_mut()?.last_mut()?;
        if last["role"] != "user" {
            return None;
        }
        let original = last["content"].as_str()?;
        let instruction = match &self.retry_language {
            Some(language) if self.retry_acknowledgement && self.one_of == ["OK"] => {
                language.acknowledgement().into()
            }
            Some(language) => language.instruction(&self.one_of),
            None => format!(
                "Output format: return exactly one of these literal strings, without quotes, added punctuation, units, or explanation. Allowed strings (JSON array): {}",
                json!(self.one_of)
            ),
        };
        last["content"] = json!(format!("{original}\n\n{instruction}"));
        if self.constrain_ok_retry {
            retry["seed"] = json!(0);
            retry["logit_bias"] = json!({"4083": 100.0});
        }
        if self.constrain_yes_no_retry {
            retry["seed"] = json!(0);
            retry["logit_bias"] = json!({"17480": 100.0, "5349": 100.0});
        }
        Some(retry)
    }
}

async fn read_validated_output(upstream: reqwest::Response) -> Option<Vec<u8>> {
    use tokio_stream::StreamExt;
    let mut stream = upstream.bytes_stream();
    let mut bytes = Vec::new();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.ok()?;
        if chunk.len() > 1024 * 1024 - bytes.len() {
            return None;
        }
        bytes.extend_from_slice(&chunk);
    }
    Some(bytes)
}

pub(crate) async fn proxy(State(s): State<Arc<Studio>>, req: Request) -> Response {
    let received = std::time::Instant::now();
    let (parts, body) = req.into_parts();
    // Inference stays loopback-only; Studio clients authenticate with the process session token.
    let authenticated = authorized(&parts.headers, &s)
        || parts
            .headers
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            == Some(format!("Bearer {}", s.token).as_str())
        || parts.headers.get("x-api-key").and_then(|v| v.to_str().ok()) == Some(&s.token);
    if !authenticated {
        return error(StatusCode::UNAUTHORIZED, "Use the Studio session API key");
    }
    let path = parts
        .uri
        .path_and_query()
        .map(|x| x.as_str())
        .unwrap_or("/");
    let model_discovery = parts.method == axum::http::Method::GET && parts.uri.path() == "/v1/models";
    let mut trace = ProxyTrace {
        studio: s.clone(),
        tracker: inference::Tracker::new(
            if matches!(
                path.split('?').next(),
                Some("/v1/chat/completions" | "/v1/completions" | "/v1/messages")
            ) {
                "api"
            } else {
                "skip"
            },
            "",
        ),
        json: false,
        eof: false,
    };

    trace.tracker.begin_gateway(received);
    // A request whose body is still arriving has not entered engine admission.
    let mut body = match axum::body::to_bytes(body, 16 * 1024 * 1024).await {
        Ok(b) => b,
        Err(_) => {
            return trace.reject(error(
                StatusCode::PAYLOAD_TOO_LARGE,
                "Request exceeds 16 MiB",
            ))
        }
    };
    let waiting = std::time::Instant::now();
    // Discovery reads the owned endpoint without entering the inference queue.
    let lifecycle = if model_discovery {
        None
    } else {
        Some(s.lifecycle.lock().await)
    };
    trace
        .tracker
        .info
        .metrics
        .gateway
        .as_mut()
        .unwrap()
        .lifecycle_wait_ms = Some(waiting.elapsed().as_secs_f64() * 1000.0);
    trace.tracker.info.metrics.engine = Some(s.settings.read().await.engine.label().into());
    let (port, key, ack_constraint, native, inkling_vision, strata_text_context, inkling_ok_profile) = {
        let mut p = s.process.lock().await;
        if !p.is_running() {
            return trace.reject(error(StatusCode::SERVICE_UNAVAILABLE, "Engine is offline"));
        }
        trace
            .tracker
            .info
            .metrics
            .gateway
            .as_mut()
            .unwrap()
            .engine_session = p.metrics_session.clone();
        let native = native_gguf::Profile::active(p.memory.as_ref());
        (
            p.port,
            p.key.clone(),
            p.qualified_ack_constraint,
            native,
            p.memory
                .as_ref()
                .is_some_and(|m| m["inklingVision"] == true),
            p.memory.as_ref().and_then(|m| m["strataTextContext"].as_u64()),
            native == Some(native_gguf::Profile::Inkling)
                && p.memory.as_ref().is_some_and(|m| m["runtimeRelease"] == "b12600"),
        )
    };
    trace.tracker.admission_started();
    let mut output_validation = None;
    let mut retry_body = None;
    if ack_constraint.is_some()
        && serde_json::from_slice::<Value>(&body)
            .ok()
            .is_some_and(|value| value.get("logit_bias").is_some())
    {
        return trace.reject(error(
            StatusCode::BAD_REQUEST,
            "Custom logit bias is unavailable on the acknowledgement constraint profile",
        ));
    }
    if path.split('?').next() == Some("/v1/chat/completions") {
        let Ok(mut value) = serde_json::from_slice::<Value>(&body) else {
            return trace.reject(error(StatusCode::BAD_REQUEST, "Invalid inference JSON"));
        };
        if let Some(raw) = value
            .as_object_mut()
            .and_then(|v| v.remove("soliton_output_validation"))
        {
            let validation = OutputValidation::from_request(raw, &value)
                .filter(|rule| {
                    (rule.retry_language.is_none() || rule.retry_once)
                        && (!rule.retry_acknowledgement || rule.retry_language.is_some())
                        && (1..=32).contains(&rule.one_of.len())
                        && rule
                            .one_of
                            .iter()
                            .all(|s| !s.is_empty() && s.len() <= 4096 && (rule.quote_previous_user || s.trim() == s))
                });
            if validation.is_none()
                || !matches!(value.get("stream"), None | Some(Value::Bool(false)))
                || value.get("n").is_some_and(|n| n.as_u64() != Some(1))
            {
                return trace.reject(error(StatusCode::BAD_REQUEST,
                    "Output validation requires one non-streaming choice and either allowed strings or a prior single-line user message to quote"));
            }
            if validation
                .as_ref()
                .is_some_and(|rule| rule.constrain_ok_retry)
            {
                let rule = validation.as_ref().unwrap();
                if !rule.retry_once || rule.one_of != ["OK"] || rule.retry_acknowledgement {
                    return trace.reject(error(
                        StatusCode::BAD_REQUEST,
                        "Token constraint requires retry_once and exactly one allowed value: OK",
                    ));
                }
                if ack_constraint != Some(RetryConstraint::Ok) {
                    return trace.reject(error(
                        StatusCode::UNPROCESSABLE_ENTITY,
                        "Token constraint requires the qualified acknowledgement profile",
                    ));
                }
            }
            if let Some(rule) = validation
                .as_ref()
                .filter(|rule| rule.constrain_yes_no_retry)
            {
                if !rule.retry_once
                    || rule.constrain_ok_retry
                    || rule.retry_acknowledgement
                    || (rule.one_of != ["YES", "NO"] && rule.one_of != ["NO", "YES"])
                {
                    return trace.reject(error(
                        StatusCode::BAD_REQUEST,
                        "YES/NO constraint requires retry_once and exactly YES and NO",
                    ));
                }
                if ack_constraint != Some(RetryConstraint::YesNo) {
                    return trace.reject(error(
                        StatusCode::UNPROCESSABLE_ENTITY,
                        "Token constraint requires the qualified YES/NO profile",
                    ));
                }
            }
            if let Some(rule) = validation.as_ref().filter(|rule| rule.retry_once) {
                retry_body = rule.retry_body(&value);
                let supported = s.settings.read().await.engine == engine::Engine::VllmApple
                    || native.is_some() && native_gguf::plain_text_chat(&value)
                    || strata_text_context.is_some() && native_gguf::gemma3_output_reservation(&value).is_some();
                if retry_body.is_none() || !supported {
                    return trace.reject(error(
                        StatusCode::BAD_REQUEST,
                        "Output retry requires a supported text profile and a final plain-text user message",
                    ));
                }
            }
            output_validation = validation;
            body = serde_json::to_vec(&value)
                .expect("JSON value serializes")
                .into();
        }
    }
    let omni_config = s.settings.read().await.clone();
    if !model_discovery && omni_config.engine == engine::Engine::MlxPrefix {
        if s.active_requests.load(Ordering::SeqCst) != 0 {
            return trace.reject(error(StatusCode::CONFLICT, "MLX SSD inference is busy"));
        }
        match path.split('?').next() {
            Some("/v1/models" | "/studio/ssd-cache") => (),
            Some("/v1/chat/completions") => {
                let value: Value = match serde_json::from_slice(&body) {
                    Ok(v) => v,
                    Err(_) => {
                        return trace
                            .reject(error(StatusCode::BAD_REQUEST, "Invalid inference JSON"))
                    }
                };
                if let Err(response) = s.check_prefix(port, &key, &value).await {
                    return trace.reject(response);
                }
            }
            _ => {
                return trace.reject(error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "MLX SSD supports text chat and model discovery only",
                ));
            }
        }
    }
    if !model_discovery && omni_config.engine == engine::Engine::Lfm3Omni {
        if s.active_requests.load(Ordering::SeqCst) != 0 {
            return trace.reject(error(
                StatusCode::CONFLICT,
                "Omni inference or media processing is busy",
            ));
        }
        if path.split('?').next() != Some("/v1/chat/completions")
            && path.split('?').next() != Some("/v1/models")
        {
            return trace.reject(error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "Unqualified Omni API mode",
            ));
        }
        if path.split('?').next() == Some("/v1/chat/completions") {
            let mut v: Value = match serde_json::from_slice(&body) {
                Ok(v) => v,
                Err(_) => return trace.reject(error(StatusCode::BAD_REQUEST, "Invalid Omni JSON")),
            };
            let messages: Vec<Message> = match serde_json::from_value(v["messages"].clone()) {
                Ok(v) => v,
                Err(_) => {
                    return trace.reject(error(
                        StatusCode::UNPROCESSABLE_ENTITY,
                        "Use text and Rust-owned Omni attachment IDs",
                    ));
                }
            };
            v["messages"] = match omni_runtime::messages(&messages, &omni_config.omni) {
                Ok(v) => json!(v),
                Err(e) => return trace.reject(error(StatusCode::UNPROCESSABLE_ENTITY, e)),
            };
            v["temperature"] = json!(0);
            if let Err(e) = s.check_omni(port, &key, &v, omni_config.omni.context).await {
                return trace.reject(e.response());
            }
            body = axum::body::Bytes::from(serde_json::to_vec(&v).unwrap());
        }
    }
    if matches!(
        path.split('?').next(),
        Some("/v1/chat/completions" | "/v1/completions")
    ) {
        let settings = s.settings.read().await.clone();
        let value = match serde_json::from_slice::<Value>(&body) {
            Ok(v) => v,
            Err(_) => {
                return trace.reject(error(StatusCode::BAD_REQUEST, "Invalid inference JSON"))
            }
        };
        if let Err(rejection) = s.token_counter.lock().await.check(&settings, &value).await {
            return trace.reject(rejection.response());
        }
        if let Some(context) = strata_text_context.filter(|_| path.split('?').next() == Some("/v1/chat/completions")) {
            if let Err(response) = native_gguf::admit_gemma3_text(&s.client, port, &key, &value, context).await {
                return trace.reject(response);
            }
        }
    }
    if let Some(profile) = native {
        match (parts.method.as_str(), path) {
            ("GET", "/v1/models" | "/status") => {}
            ("POST", "/v1/chat/completions" | "/v1/chat/completions/input_tokens") => {
                if s.active_requests.load(Ordering::SeqCst) != 0 {
                    return trace.reject(error(StatusCode::CONFLICT, format!("{} inference is busy", profile.name())));
                }
                let mut value: Value = match serde_json::from_slice(&body) {
                    Ok(v) => v,
                    Err(_) => {
                        return trace
                            .reject(error(StatusCode::BAD_REQUEST, "Invalid inference JSON"))
                    }
                };
                if path == "/v1/chat/completions/input_tokens" {
                    return match native_gguf::count_chat(profile, &s.client, port, &key, &mut value, inkling_vision).await {
                        Ok((count, output)) => Json(json!({"inputTokens":count,"outputTokens":output,"context":native_gguf::CONTEXT,
                            "fits":count.checked_add(output).is_some_and(|total| total <= native_gguf::CONTEXT)})).into_response(),
                        Err(response) => trace.reject(response),
                    };
                }
                if let Err(response) =
                    native_gguf::admit(profile, &s.client, port, &key, &mut value, inkling_vision).await
                {
                    return trace.reject(response);
                }
                body = serde_json::to_vec(&value)
                    .expect("JSON value serializes")
                    .into();
            }
            _ => {
                return trace.reject(error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    format!("{} supports chat and model discovery only", profile.name()),
                ))
            }
        }
    }
    let model = serde_json::from_slice::<Value>(&body)
        .ok()
        .and_then(|v| v["model"].as_str().map(str::to_owned))
        .unwrap_or_default();
    trace.tracker.info.metrics.model = model.chars().take(128).collect();
    trace.tracker.restart_legacy_clock();
    let mut request = s
        .client
        .request(parts.method, format!("http://127.0.0.1:{port}{path}"))
        .bearer_auth(&key)
        .body(body);
    for name in ["content-type", "anthropic-version", "anthropic-beta"] {
        if let Some(value) = parts.headers.get(name) {
            request = request.header(name, value);
        }
    }
    let retry_request = retry_body.as_ref().and_then(|_| request.try_clone());
    let inference = if model_discovery {
        None
    } else {
        Some(InferenceGuard::new(s.clone()).await)
    };
    drop(lifecycle);
    trace.tracker.dispatched();
    let upstream = match request.send().await {
        Ok(r) => r,
        Err(e) => {
            trace.fail();
            return error(StatusCode::BAD_GATEWAY, e);
        }
    };
    trace.tracker.upstream_headers_received();
    let status = upstream.status();
    if !status.is_success() {
        trace.fail();
    }
    trace.json = upstream
        .headers()
        .get("content-type")
        .and_then(|h| h.to_str().ok())
        .is_some_and(|h| h.contains("application/json"));
    if let Some(validation) = output_validation.filter(|_| status.is_success()) {
        trace.eof = true;
        let Some(mut bytes) = read_validated_output(upstream).await else {
            trace.fail();
            return error(
                StatusCode::BAD_GATEWAY,
                "Validated response could not be read within 1 MiB",
            );
        };
        let mut retried = false;
        let mut constrained = validation.constrain_ok_retry || validation.constrain_yes_no_retry;
        let mut matched = validation.validate(&mut bytes);
        if matched == Some(false) {
            if let (Some(mut value), Some(request)) = (retry_body, retry_request) {
                let lifecycle = s.lifecycle.lock().await;
                {
                    let mut process = s.process.lock().await;
                    if process.key != key || process.port != port || !process.is_running() {
                        trace.fail();
                        return error(
                            StatusCode::SERVICE_UNAVAILABLE,
                            "Engine changed before output retry",
                        );
                    }
                }
                let settings = s.settings.read().await.clone();
                if let Err(rejection) = s.token_counter.lock().await.check(&settings, &value).await
                {
                    trace.fail();
                    return rejection.response();
                }
                let admission = if let Some(profile) = native {
                    native_gguf::admit(profile, &s.client, port, &key, &mut value, false).await
                } else if let Some(context) = strata_text_context {
                    native_gguf::admit_gemma3_text(&s.client, port, &key, &value, context).await
                } else {
                    Ok(())
                };
                if let Err(response) = admission {
                    trace.fail();
                    return response;
                }
                if inkling_ok_profile
                    && validation.retry_acknowledgement
                    && validation.one_of == ["OK"]
                    && value["continue_final_message"] == "content"
                {
                    // The admitted short text prompt stays intact. This fixed grammar
                    // affects only sampling and is never read from a client request.
                    value["grammar"] = json!("root ::= \"OK\"");
                    constrained = true;
                }
                drop(lifecycle);
                let reply = match request.body(serde_json::to_vec(&value).expect("JSON value serializes")).send().await {
                    Ok(reply) if reply.status().is_success() => read_validated_output(reply).await,
                    _ => None,
                };
                let Some(reply) = reply else {
                    trace.fail();
                    return error(StatusCode::BAD_GATEWAY, "Output retry failed");
                };
                bytes = reply;
                matched = validation.validate(&mut bytes);
                retried = true;
            }
        }
        if matched != Some(true) {
            trace.fail();
            return error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "Model output failed validation",
            );
        }
        trace.json = true;
        trace.feed(&bytes);
        let retry_status =
            if retried && constrained {
                "constrained"
            } else if retried {
                "instruction"
            } else {
                "none"
            };
        return (
            status,
            [
                ("content-type", "application/json"),
                ("x-soliton-output-retry", retry_status),
            ],
            bytes,
        )
            .into_response();
    }
    let headers = upstream.headers().clone();
    use tokio_stream::StreamExt;
    let stream = upstream
        .bytes_stream()
        .map(Some)
        .chain(tokio_stream::once(None))
        .map(move |event| {
            let _ = &inference;
            match event {
                Some(chunk) => {
                    match &chunk {
                        Ok(bytes) => trace.feed(bytes),
                        Err(_) => trace.tracker.transport_failed(),
                    };
                    chunk
                }
                None => {
                    trace.eof = true;
                    Ok(axum::body::Bytes::new())
                }
            }
        });
    let mut response = Response::new(Body::from_stream(stream));
    *response.status_mut() = status;
    for name in ["content-type", "cache-control"] {
        if let Some(value) = headers.get(name) {
            response.headers_mut().insert(name, value.clone());
        }
    }
    response
}
struct ProxyTrace {
    studio: Arc<Studio>,
    tracker: inference::Tracker,
    json: bool,
    eof: bool,
}
impl ProxyTrace {
    fn reject(&mut self, response: Response) -> Response {
        self.tracker.reject();
        response
    }
    fn feed(&mut self, bytes: &[u8]) {
        if self.json {
            self.tracker.feed_json(bytes);
        } else {
            self.tracker.feed(bytes);
        }
    }
    fn fail(&mut self) {
        self.tracker.info.metrics.status = "error".into();
    }
}
impl Drop for ProxyTrace {
    fn drop(&mut self) {
        // Non-inference proxy endpoints must not create misleading request rows.
        if self.tracker.info.metrics.source == "skip" {
            return;
        }
        self.tracker
            .finish(if self.eof { "error" } else { "cancelled" }, self.json);
        let s = self.studio.clone();
        let metrics = self.tracker.info.metrics.clone();
        tokio::spawn(async move {
            s.record_request(metrics).await;
        });
    }
}

#[cfg(test)]
mod quote_tests {
    use super::*;

    #[test]
    fn prior_user_literal_is_isolated_and_optional() {
        let request = json!({"messages":[{"role":"user","content":"old"},
            {"role":"assistant","content":"009"},{"role":"user","content":"  007  "},
            {"role":"assistant","content":"008"},{"role":"user","content":"Quote."}]});
        let raw = json!({"quote_previous_user":true});
        let rule = OutputValidation::from_request(raw.clone(), &request).unwrap();
        assert_eq!(rule.one_of, ["  007  "]);
        for (reply, expected) in [("  007  ", true), ("\n  007  \n", true), ("007", false), ("  008  ", false)] {
            let mut body = json!({"choices":[{"message":{"content":reply},"finish_reason":"stop"}]}).to_string().into_bytes();
            assert_eq!(rule.validate(&mut body), Some(expected));
            if expected {
                assert_eq!(serde_json::from_slice::<Value>(&body).unwrap()["choices"][0]["message"]["content"], "  007  ");
            }
        }
        assert!(OutputValidation::from_request(json!({"quote_previous_user":true,"one_of":["008"]}), &request).is_none());
        for src in [json!(""),json!("a\nb"),json!("x".repeat(4097)), json!([{"type":"image_url"}])] {
            let mut changed = request.clone();
            changed["messages"][2]["content"] = src;
            assert!(OutputValidation::from_request(raw.clone(), &changed).is_none());
        }
    }
}
