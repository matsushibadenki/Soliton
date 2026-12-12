//! Soliton ships the reading checkpoint and adapter. The selected interpreter owns the numerical runtime.
use std::path::{Path, PathBuf};
use tokio::process::Command;

pub(crate) const READER_HASH: &str = "eb515531df06d9057ecf097320843d99a2ba880165478ab7b8a9446d30656bb1";
pub(crate) const READER_BYTES: u64 = 476441;
pub(crate) const MODEL: &str = "photon-long-reading-fp16";
pub(crate) const CONTEXT_MODEL: &str = "photon-context-experimental";

pub(crate) fn runtime(settings: &crate::Settings) -> &'static str {
    if settings.photon_cpu { "cpu" } else { "mlx" }
}

pub(crate) fn chat_backend(settings: &crate::Settings) -> &'static str {
    if settings.photon_cpu { "Photon / CPU" } else { "Photon / MLX LM" }
}

pub(crate) fn selected(settings: &crate::Settings) -> &str {
    if settings.photon_model.is_empty() { MODEL } else { &settings.photon_model }
}

pub(crate) fn model_id(settings: &crate::Settings) -> &str {
    Path::new(selected(settings)).file_name().and_then(|name| name.to_str()).unwrap_or("")
}

#[derive(serde::Deserialize)]
pub(crate) struct ChatProfile {
    pub path: String,
    pub context: u64,
}

pub(crate) async fn chat_profiles(settings: &crate::Settings) -> Vec<ChatProfile> {
    if !settings.photon_cpu && !cfg!(all(target_os = "macos", target_arch = "aarch64")) { return vec![]; }
    let Some(python) = interpreter(settings) else { return vec![] };
    let mut folders = std::collections::BTreeSet::new();
    for folder in [&settings.photon_model, &settings.photon_chat_directory, &settings.vllm.model] {
        let path = Path::new(folder);
        if path.is_absolute() && path.join("config.json").is_file() { folders.insert(folder); }
    }
    if folders.is_empty() { return vec![]; }
    let mut probe = Command::new(python);
    probe.env("SOLITON_PHOTON_RUNTIME", runtime(settings));
    probe.arg("-B").arg(resources().join("mlx_chat_worker.py")).arg("--inspect").args(folders)
        .kill_on_drop(true);
    match tokio::time::timeout(std::time::Duration::from_secs(25), probe.output()).await {
        Ok(Ok(output)) if output.status.success() => serde_json::from_slice(&output.stdout).unwrap_or_default(),
        _ => vec![],
    }
}

pub(crate) fn resources() -> PathBuf {
    if let Ok(executable) = std::env::current_exe() {
        if let Some(macos) = executable
            .parent()
            .filter(|dir| dir.ends_with("Contents/MacOS"))
        {
            return macos.join("../Resources/photon");
        }
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Photon-apple")
}

pub(crate) fn interpreter(settings: &crate::Settings) -> Option<PathBuf> {
    let backend = Path::new(&settings.vllm.executable);
    let path = if settings.photon_cpu {
        PathBuf::from(&settings.photon_cpu_python)
    } else if !settings.photon_python.trim().is_empty() {
        PathBuf::from(&settings.photon_python)
    } else if settings.vllm.backend == "mlx_lm" && backend.ends_with("mlx_lm.server") {
        backend.with_file_name("python")
    } else {
        return None;
    };
    (path.is_absolute() && path.is_file()).then_some(path)
}

pub(crate) fn command(
    settings: &crate::Settings,
    port: u16,
    key: &str,
    language: &str,
) -> Result<Command, String> {
    if !settings.photon_cpu && !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return Err("The Photon MLX runtime requires Apple Silicon".into());
    }
    let root = resources();
    let mut cmd = Command::new(interpreter(settings).ok_or("Select an installed Python interpreter for the chosen Photon runtime")?);
    cmd.env("SOLITON_PHOTON_RUNTIME", runtime(settings));
    if selected(settings) == CONTEXT_MODEL {
        if !context_available(settings) {
            return Err("The experimental Photon evidence profile requires MLX and its bundled readout".into());
        }
        cmd.args(["-B", "-u"])
            .arg(root.join("context_worker.py"))
            .arg(port.to_string())
            .arg(language)
            .env("SOLITON_PHOTON_KEY", key);
        return Ok(cmd);
    }
    if selected(settings) != MODEL {
        let folder = Path::new(selected(settings));
        if !folder.is_absolute() || !folder.join("config.json").is_file() {
            return Err("Select an installed local chat model directory".into());
        }
        cmd.arg("-B").arg("-u").arg(root.join("mlx_chat_worker.py"))
            .arg(port.to_string()).arg(folder).env("SOLITON_PHOTON_KEY", key);
        return Ok(cmd);
    }
    if !reader_files_present(&root) {
        return Err("Missing Photon worker or reading checkpoint".into());
    }
    cmd.arg("-B")
        .arg("-u")
        .arg(root.join("studio_worker.py"))
        .arg(port.to_string())
        .arg(language)
        .env("SOLITON_PHOTON_KEY", key);
    Ok(cmd)
}

fn reader_files_present(root: &Path) -> bool {
    ["studio_worker.py", "photon.py", "run.py", "document_reading.py", "numeric_evidence.py",
     "checkpoints/long-reading-fp16.safetensors"].iter().all(|file| root.join(file).is_file())
}

pub(crate) fn context_available(settings: &crate::Settings) -> bool {
    let root = resources();
    cfg!(all(target_os = "macos", target_arch = "aarch64"))
        && !settings.photon_cpu
        && reader_files_present(&root)
        && ["context_worker.py", "context_photon.py", "context_passages.py", "context_semantic.py", "temporal_terms.py", "record_ack.py",
            "checkpoints/context-readout.safetensors", "checkpoints/paper-subword/temporal-terms.json"]
            .iter().all(|file| root.join(file).is_file())
}

pub(crate) async fn reader_available(settings: &crate::Settings) -> bool {
    let root = resources();
    if !settings.photon_cpu && !cfg!(all(target_os = "macos", target_arch = "aarch64")) || !reader_files_present(&root) {
        return false;
    }
    let Some(python) = interpreter(settings) else { return false };
    let mut probe = Command::new(python);
    let imports = if settings.photon_cpu { "import torch, safetensors.torch" } else { "import mlx.core, mlx_lm.models.llama" };
    probe.args(["-B", "-c", imports])
        .stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).kill_on_drop(true);
    matches!(tokio::time::timeout(std::time::Duration::from_secs(15), probe.status()).await,
        Ok(Ok(status)) if status.success())
}

pub(crate) async fn wait_ready(client: &reqwest::Client, child: &mut tokio::process::Child, port: u16, key: &str, settings: &crate::Settings) -> Result<(), String> {
    use std::time::Duration;
    let model = selected(settings);
    let url = format!("http://127.0.0.1:{port}/health");
    let wait = async {
        loop {
            if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
                return Err(format!("Photon could not load {model} ({status}). Check the engine log."));
            }
            if let Ok(response) = client.get(&url).bearer_auth(key).timeout(Duration::from_secs(1)).send().await {
                if response.status().is_success() {
                    let health = response.json::<serde_json::Value>().await.map_err(|_| "Invalid Photon health response")?;
                    if health["inference_ready"] == true {
                        if health["runtime"].as_str() == Some(runtime(settings))
                            && health["model"].as_str() == Some(model_id(settings)) && health["status"] == "ok"
                            && (model == MODEL || health["model_path"].as_str() == Some(model)) {
                            return Ok(());
                        }
                        return Err(format!("Photon did not confirm the requested model {model}."));
                    }
                }
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    };
    tokio::time::timeout(Duration::from_secs(if model == MODEL { 30 } else { 120 }), wait).await
        .map_err(|_| format!("Timed out loading Photon model {model}. Check the engine log."))?
}

pub(crate) const CONTEXT: usize = 8192;
const OUTPUT_LIMIT: u64 = 96;

// Match run.py's assistant_prompt: one trailing newline, one language marker,
// then padding to the 16-byte generation block. All three language IDs are two bytes.
fn input_tokens(prefix_bytes: usize, last: &str) -> usize {
    let last = last.trim_end_matches('\n');
    let marker = "[assistant response, language=en]";
    let preformatted = [
        marker,
        "[assistant response, language=ja]",
        "[assistant response, language=zh]",
    ]
    .iter()
    .any(|suffix| {
        last.strip_suffix(*suffix)
            .is_some_and(|before| before.ends_with('\n') || (before.is_empty() && prefix_bytes > 0))
    });
    let suffix_len = marker.len() + 2;
    let bytes = prefix_bytes + last.len() + 1 + if preformatted { 0 } else { suffix_len };
    bytes.next_multiple_of(16)
}

pub(crate) struct ChatWindow {
    start: usize,
    pub input: usize,
    pub output: u64,
    pub omitted: usize,
}

impl ChatWindow {
    // Only the inference copy is windowed. Keep system instructions, the current
    // user message (including files), and a suffix starting at a turn boundary.
    pub fn new(messages: &[crate::Message], requested: u64) -> Self {
        let (last, history) = messages
            .split_last()
            .expect("chat always appends the user's draft");
        let output = requested.min(OUTPUT_LIMIT);
        let mut prefix = history.iter().map(|m| m.content.len() + 1).sum();
        let mut input = input_tokens(prefix, &last.content);
        let mut start = 0;
        let mut omitted = 0;
        while start < history.len() && input + output as usize > CONTEXT {
            loop {
                let m = &history[start];
                if m.role != "system" {
                    prefix -= m.content.len() + 1;
                    omitted += 1;
                }
                start += 1;
                if start == history.len() || history[start].role == "user" {
                    break;
                }
            }
            input = input_tokens(prefix, &last.content);
        }
        Self {
            start,
            input,
            output,
            omitted,
        }
    }

    pub fn fits(&self) -> bool {
        self.input + self.output as usize <= CONTEXT
    }

    pub fn messages(&self, messages: &[crate::Message]) -> serde_json::Value {
        serde_json::Value::Array(messages.iter().enumerate()
            .filter(|(index, message)| *index >= self.start || message.role == "system")
            .map(|(_, message)| serde_json::json!({"role":message.role, "content":message.content}))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Message;

    fn message(role: &str, content: &str) -> Message {
        Message {
            role: role.into(),
            content: content.into(),
            ..Message::default()
        }
    }

    #[test]
    fn photon_accepts_exact_limit_and_rejects_one_more_reserved_token() {
        let marker_bytes = "\n[assistant response, language=en]\n".len();
        let messages = [message(
            "user",
            &"x".repeat(CONTEXT - 16 - marker_bytes - 1),
        )];
        let exact = ChatWindow::new(&messages, 16);
        assert_eq!(exact.input + 16, CONTEXT);
        assert!(exact.fits());
        assert!(!ChatWindow::new(&messages, 17).fits());
    }

    #[test]
    fn photon_counts_utf8_and_preformatted_prompts() {
        for language in ["en", "ja", "zh"] {
            let marker = format!("[assistant response, language={language}]");
            let document = "確認テスト、简体中文";
            let rendered = format!("{document}\n{marker}\n");
            assert_eq!(
                input_tokens(0, &rendered),
                rendered.len().next_multiple_of(16)
            );
            assert_eq!(
                input_tokens(document.len() + 1, &marker),
                rendered.len().next_multiple_of(16)
            );
            let expected = format!("{document}\n\n{marker}\n")
                .len()
                .next_multiple_of(16);
            assert_eq!(input_tokens(0, &format!("{document}\n\n")), expected);
        }
    }

    #[test]
    fn photon_preserves_instructions_and_recent_complete_turns() {
        let dialog = [
            message("user", &"x".repeat(CONTEXT)),
            message("system", "use metric units"),
            message("assistant", "old answer"),
            message("user", "new value is 42"),
            message("assistant", "OK"),
            message("user", "repeat the value"),
        ];
        let window = ChatWindow::new(&dialog, 1024);
        assert!(window.fits());
        assert_eq!((window.output, window.omitted), (96, 2));
        let retained = window.messages(&dialog);
        assert_eq!(retained.as_array().unwrap().len(), 4);
        assert_eq!(retained[0]["content"], "use metric units");
        assert_eq!(retained[1]["content"], "new value is 42");
        assert_eq!(retained[3]["content"], "repeat the value");
        let pinned = [
            message("system", &"s".repeat(CONTEXT)),
            message("user", "hello"),
        ];
        assert!(!ChatWindow::new(&pinned, 1).fits());
    }
}
