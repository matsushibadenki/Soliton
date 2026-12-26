//! Opt-in profiles for checksum-pinned GGUF models and the shared llama-server build.
use axum::http::StatusCode;
use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{io::Read, path::{Path, PathBuf}};

pub(crate) const INKLING_BACKEND: &str = "strata-inkling-metal";
pub(crate) const RWKV_BACKEND: &str = "strata-rwkv7-metal";
pub(crate) const GEMMA3_BACKEND: &str = "strata-gemma3-metal";
pub(crate) const GEMMA3_CONTEXT: u64 = 2048;
pub(crate) const CONTEXT: u64 = 4096;
pub(crate) const INKLING_PROJECTOR_BYTES: u64 = 639_348_448;
pub(crate) const MIN_MEMORY_BYTES: u64 = 32 * 1024 * 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Profile {
    Inkling,
    Rwkv7,
}

impl Profile {
    pub(crate) fn from_backend(backend: &str) -> Option<Self> {
        match backend {
            INKLING_BACKEND => Some(Self::Inkling),
            RWKV_BACKEND => Some(Self::Rwkv7),
            _ => None,
        }
    }

    pub(crate) fn active(memory: Option<&Value>) -> Option<Self> {
        Self::from_backend(memory?.get("engine")?.as_str()?)
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Inkling => "Inkling",
            Self::Rwkv7 => "RWKV-7",
        }
    }

    pub(crate) fn alias(self) -> &'static str {
        match self {
            Self::Inkling => "inkling-2-mini",
            Self::Rwkv7 => "rwkv7-g1m-1.5b",
        }
    }

    pub(crate) fn artifacts(self, config: &Value) -> Result<Artifacts<'_>, String> {
        let executable = config["exe"].as_str().unwrap_or_default();
        let model = config["model"].as_str().unwrap_or_default();
        let executable_path = Path::new(executable);
        if !executable_path.is_absolute()
            || executable_path.file_name() != Some(std::ffi::OsStr::new("llama-server"))
            || !Path::new(model).is_absolute()
        {
            return Err(format!("Select absolute {} llama-server and model paths", self.name()));
        }
        let projector = match (self, config.get("mmproj")) {
            (_, None) => None,
            (Self::Rwkv7, Some(_)) => return Err("RWKV-7 supports text only".into()),
            (Self::Inkling, Some(value)) => Some(value.as_str()
                .filter(|path| Path::new(path).is_absolute())
                .ok_or("Select an absolute Inkling projector path")?),
        };
        Ok(Artifacts { executable, model, projector })
    }

    pub(crate) fn weights(self) -> (&'static str, u64) {
        match self {
            Self::Inkling => (
                "23a8e6792481b6f1d0ebad51399e9ee2a2c2be8525b09ed1ae6737811159f892",
                13_340_510_176,
            ),
            Self::Rwkv7 => (
                "b0185a37690a897475dba1ce93b48d87190091e6060407ad4ab0dae8044edead",
                1_336_087_072,
            ),
        }
    }
}

pub(crate) struct Artifacts<'a> {
    pub executable: &'a str,
    pub model: &'a str,
    pub projector: Option<&'a str>,
}

pub(crate) fn gemma3_text_context(args: &[&str], model: &str) -> Option<u64> {
    // The bundled single-slot profile has a fixed context and no context shift.
    // Custom launch arguments keep their existing admission path.
    (args
        == [
            "--model",
            model,
            "--ctx-size",
            "2048",
            "--parallel",
            "1",
            "--n-gpu-layers",
            "99",
            "--jinja",
            "--alias",
            "strata-gemma3",
            "--no-webui",
            "--no-context-shift",
        ])
    .then_some(GEMMA3_CONTEXT)
}

pub(crate) fn plain_text_chat(body: &Value) -> bool {
    body["messages"].as_array().is_some_and(|messages| {
        !messages.is_empty()
            && messages.iter().all(|message| {
                message.as_object().is_some_and(|fields| fields.len() == 2)
                    && matches!(
                        message["role"].as_str(),
                        Some("system" | "user" | "assistant")
                    )
                    && message["content"].is_string()
            })
    })
}

pub(crate) async fn admit_gemma3_text(
    client: &reqwest::Client,
    port: u16,
    key: &str,
    body: &Value,
    context: u64,
) -> Result<(), axum::response::Response> {
    let Some(output) = gemma3_output_reservation(body) else {
        return Ok(());
    };
    let count = input_token_count("Strata Gemma 3", client, port, key, body).await?;
    if count
        .checked_add(output)
        .is_none_or(|total| total > context)
    {
        return Err(crate::context_length_error(format!(
            "Strata Gemma 3 prompt ({count}) plus output ({output}) exceeds {context} tokens"
        )));
    }
    Ok(())
}

pub(crate) fn gemma3_output_reservation(body: &Value) -> Option<u64> {
    if !plain_text_chat(body)
        || !body.as_object().is_some_and(|fields| {
            fields.keys().all(|name| {
                matches!(
                    name.as_str(),
                    "model"
                        | "messages"
                        | "max_tokens"
                        | "stream"
                        | "stream_options"
                        | "temperature"
                        | "seed"
                        | "conversationId"
                )
            })
        })
    {
        return None;
    }
    body["max_tokens"].as_u64().filter(|&n| n > 0)
}

pub(crate) async fn verify(
    profile: Profile, artifacts: &Artifacts<'_>, stop: tokio::sync::watch::Receiver<()>,
) -> Result<(PathBuf, &'static str), String> {
    if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return Err(format!("{} requires Apple Silicon", profile.name()));
    }
    let executable = PathBuf::from(artifacts.executable);
    let model = PathBuf::from(artifacts.model);
    let projector = artifacts.projector.map(PathBuf::from);
    tokio::task::spawn_blocking(move || {
        let check = || crate::check_launch_cancelled(&stop);
        check()?;
        let root = executable
            .parent()
            .ok_or("Missing llama.cpp runtime directory")?
            .canonicalize()
            .map_err(|e| e.to_string())?;
        let release = crate::native_runtime::verify_runtime(&root)?;
        check()?;
        if let Some(projector) = projector {
            verify_file_cancellable(
                &projector,
                "5a72e0b6e2bef13c3f455f4edb85df0c752b92ff76ab46af879eae088163efe6",
                Some(INKLING_PROJECTOR_BYTES),
                &check,
            )?;
        }
        let (hash, bytes) = profile.weights();
        let verified = verify_file_cancellable(&model, hash, Some(bytes), &check);
        check()?;
        verified.map_err(|e| format!("{} weights: {e}", profile.name()))?;
        Ok((root, release))
    })
    .await
    .map_err(|_| format!("{} verification failed", profile.name()))?
}

pub(crate) fn verify_file(path: &Path, expected: &str, size: Option<u64>) -> Result<(), String> {
    verify_file_cancellable(path, expected, size, &|| Ok(()))
}

fn verify_file_cancellable(
    path: &Path, expected: &str, size: Option<u64>, check: &impl Fn() -> Result<(), String>,
) -> Result<(), String> {
    if file_sha256_cancellable(path, size, check)? != expected {
        return Err("SHA-256 mismatch".into());
    }
    Ok(())
}

pub(crate) fn file_sha256(path: &Path, size: Option<u64>) -> Result<String, String> {
    file_sha256_cancellable(path, size, &|| Ok(()))
}

fn file_sha256_cancellable(
    path: &Path, size: Option<u64>, check: &impl Fn() -> Result<(), String>,
) -> Result<String, String> {
    check()?;
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let metadata = file.metadata().map_err(|e| e.to_string())?;
    if !metadata.is_file() || size.is_some_and(|n| metadata.len() != n) {
        return Err("Unexpected file type or size".into());
    }
    let mut hash = Sha256::new();
    let mut buffer = vec![0; 1024 * 1024];
    loop {
        check()?;
        let bytes = file.read(&mut buffer).map_err(|e| e.to_string())?;
        if bytes == 0 {
            break;
        }
        hash.update(&buffer[..bytes]);
    }
    Ok(hash
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

pub(crate) async fn admit(
    profile: Profile,
    client: &reqwest::Client,
    port: u16,
    key: &str,
    body: &mut Value,
    vision: bool,
) -> Result<(), axum::response::Response> {
    let (count, output) = count_chat(profile, client, port, key, body, vision).await?;
    if count
        .checked_add(output)
        .is_none_or(|total| total > CONTEXT)
    {
        return Err(crate::context_length_error(format!(
            "{} prompt ({count}) plus output ({output}) exceeds {CONTEXT} tokens",
            profile.name()
        )));
    }
    Ok(())
}

pub(crate) async fn count_chat(
    profile: Profile,
    client: &reqwest::Client,
    port: u16,
    key: &str,
    body: &mut Value,
    vision: bool,
) -> Result<(u64, u64), axum::response::Response> {
    let bad = || {
        crate::error(
            StatusCode::UNPROCESSABLE_ENTITY,
            match profile {
                Profile::Inkling => {
                    "Inkling requires text, enabled inline images, and an explicit output budget"
                }
                Profile::Rwkv7 => {
                    "RWKV-7 requires plain text, the configured model and an explicit output budget"
                }
            },
        )
    };
    let fields = body.as_object_mut().ok_or_else(bad)?;
    if profile == Profile::Rwkv7
        && fields
            .get("model")
            .is_some_and(|model| model != profile.alias())
    {
        return Err(bad());
    }
    if fields.keys().any(|key| {
        !matches!(
            key.as_str(),
            "model"
                | "messages"
                | "max_tokens"
                | "temperature"
                | "seed"
                | "stream"
                | "stream_options"
        )
    }) {
        return Err(bad());
    }
    let messages = fields
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(bad)?;
    if messages.is_empty()
        || messages.iter().any(|m| {
            m.as_object().is_none_or(|o| o.len() != 2)
                || !matches!(m["role"].as_str(), Some("system" | "user" | "assistant"))
                || !(m["content"].is_string() || vision && valid_image_content(m))
        })
    {
        return Err(bad());
    }
    let output = fields
        .get("max_tokens")
        .and_then(Value::as_u64)
        .filter(|n| *n > 0 && *n < CONTEXT)
        .ok_or_else(bad)?;
    let prefill_inkling_text = profile == Profile::Inkling
        && (64..=128).contains(&output)
        && messages.last().is_some_and(|message| message["role"] == "user")
        && messages.iter().all(|message| message["content"].is_string());
    match profile {
        Profile::Inkling => {
            fields.insert(
                "chat_template_kwargs".into(),
                json!({"reasoning_effort":"none"}),
            );
        }
        Profile::Rwkv7 => {
            fields.insert("stop".into(), json!(["✿", "\nUser:", "\n### User"]));
        }
    }
    if prefill_inkling_text {
        // The pinned Inkling template lacks an assistant opener and can spend
        // short output reservations in its thinking channel. Continue a blank
        // assistant prefix so the template opens the visible text channel.
        fields
            .get_mut("messages")
            .and_then(Value::as_array_mut)
            .ok_or_else(bad)?
            .push(json!({"role":"assistant","content":" "}));
        fields.insert("add_generation_prompt".into(), json!(false));
        fields.insert("continue_final_message".into(), json!("content"));
        fields.insert(
            "stop".into(),
            json!(["<|end_message|>", "<|content_model_end_sampling|>"]),
        );
    }
    let mut count = input_token_count(profile.name(), client, port, key, body).await?;
    if prefill_inkling_text && count.saturating_add(output) > CONTEXT {
        // A prompt that already fits keeps its exact reservation at the edge.
        // Count the same unprefilled body that the caller will send to generation.
        let fields = body.as_object_mut().ok_or_else(bad)?;
        fields
            .get_mut("messages")
            .and_then(Value::as_array_mut)
            .ok_or_else(bad)?
            .pop();
        fields.remove("add_generation_prompt");
        fields.remove("continue_final_message");
        fields.remove("stop");
        count = input_token_count(profile.name(), client, port, key, body).await?;
    }
    Ok((count, output))
}

pub(crate) async fn input_token_count(
    profile_name: &str,
    client: &reqwest::Client,
    port: u16,
    key: &str,
    body: &Value,
) -> Result<u64, axum::response::Response> {
    let unavailable = || {
        crate::tokenization_unavailable(format!(
            "{profile_name} native token count unavailable"
        ))
    };
    // The pinned server renders and tokenizes this chat request in one call.
    // It returns only the count, including for text-only sessions.
    let response = client
        .post(format!(
            "http://127.0.0.1:{port}/v1/chat/completions/input_tokens"
        ))
        .bearer_auth(key)
        .timeout(std::time::Duration::from_secs(15))
        .json(body)
        .send()
        .await
        .map_err(|_| unavailable())?;
    let (value, _) = super::backend_budget::bounded_json(response, 64 * 1024)
        .await
        .map_err(|_| unavailable())?;
    value["input_tokens"]
        .as_u64()
        .filter(|&n| n > 0)
        .ok_or_else(unavailable)
}

const MAX_IMAGE_BYTES: u64 = 4 * 1024 * 1024;

fn image_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("image/png")
    } else if bytes.starts_with(b"\xff\xd8\xff") {
        Some("image/jpeg")
    } else {
        None
    }
}

fn valid_image_content(message: &Value) -> bool {
    message["role"] == "user"
        && message["content"].as_array().is_some_and(|parts| {
            parts.len() == 2
                && parts[0]["type"] == "text"
                && parts[0]["text"].is_string()
                && parts[1]["type"] == "image_url"
                && parts[1]["image_url"]["url"].as_str().is_some_and(|url| {
                    let Some((prefix, data)) = url.split_once(",") else {
                        return false;
                    };
                    matches!(prefix, "data:image/png;base64" | "data:image/jpeg;base64")
                        && data.len() <= (MAX_IMAGE_BYTES as usize).div_ceil(3) * 4
                        && STANDARD.decode(data).ok().is_some_and(|bytes| {
                            bytes.len() <= MAX_IMAGE_BYTES as usize
                                && image_mime(&bytes)
                                    .is_some_and(|mime| prefix == format!("data:{mime};base64"))
                        })
                })
        })
}

pub(crate) fn messages(history: &[super::Message], root: &str) -> Result<Value, String> {
    let mut rendered = Vec::with_capacity(history.len());
    let mut image_bytes = 0;
    for message in history {
        let content = match message.attachments.as_slice() {
            [] => json!(message.content),
            [attachment]
                if message.role == "user" && attachment.kind == super::omni::InputMode::Image =>
            {
                let id = uuid::Uuid::parse_str(&attachment.id)
                    .map_err(|_| "Invalid Inkling asset ID")?;
                let path = Path::new(root).join(id.to_string());
                if !std::fs::symlink_metadata(&path)
                    .map_err(|_| "Inkling image missing")?
                    .is_file()
                {
                    return Err("Invalid Inkling image location".into());
                }
                let mut bytes = Vec::new();
                std::fs::File::open(path)
                    .and_then(|file| file.take(MAX_IMAGE_BYTES + 1).read_to_end(&mut bytes))
                    .map_err(|_| "Inkling image unreadable")?;
                image_bytes += bytes.len() as u64;
                if bytes.len() as u64 > MAX_IMAGE_BYTES || image_bytes > 2 * MAX_IMAGE_BYTES {
                    return Err(
                        "Inkling images exceed the per-image or conversation byte limit".into(),
                    );
                }
                let mime = image_mime(&bytes).ok_or("Inkling accepts PNG or JPEG images")?;
                json!([{"type":"text","text":message.content},
                    {"type":"image_url","image_url":{"url":format!("data:{mime};base64,{}",STANDARD.encode(&bytes))}}])
            }
            _ => return Err("Inkling accepts one PNG or JPEG per user message".into()),
        };
        rendered.push(json!({"role":message.role,"content":content}));
    }
    Ok(json!(rendered))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vision_accepts_only_inline_png_or_jpeg_for_user_messages() {
        let inline = format!(
            "data:image/png;base64,{}",
            STANDARD.encode(b"\x89PNG\r\n\x1a\n")
        );
        let mut message = json!({"role":"user","content":[
            {"type":"text","text":"Describe the image"},
            {"type":"image_url","image_url":{"url":inline}}
        ]});
        assert!(valid_image_content(&message));

        message["content"][1]["image_url"]["url"] = json!("file://example.png");
        assert!(!valid_image_content(&message));
        message["content"][1]["image_url"]["url"] = json!("https://example.invalid/image.png");
        assert!(!valid_image_content(&message));
        message["content"][1]["image_url"]["url"] = json!(inline);
        message["role"] = json!("assistant");
        assert!(!valid_image_content(&message));
    }
}
