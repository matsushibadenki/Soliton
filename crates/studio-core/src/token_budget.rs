//! Fail-closed text budget for qualified MLX requests when upstream /tokenize is absent.
use crate::{
    engine::{Engine, VllmSettings},
    Settings,
};
use serde_json::{json, Value};
use std::{path::Path, process::Stdio, time::Duration};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
    time::Instant,
};

#[derive(Debug)]
pub struct Rejection {
    pub code: &'static str,
    pub message: &'static str,
}
impl Rejection {
    pub fn response(&self) -> axum::response::Response {
        use axum::response::IntoResponse;
        (
            if self.code == "tokenization_unavailable" {
                axum::http::StatusCode::SERVICE_UNAVAILABLE
            } else {
                axum::http::StatusCode::UNPROCESSABLE_ENTITY
            },
            axum::Json(json!({"error":{"code":self.code,"type":self.code,"message":self.message}})),
        )
            .into_response()
    }
}
fn invalid() -> Rejection {
    Rejection{code:"invalid_request_token_budget", message:"Qualified MLX inference requires bounded plain text and an explicit positive max_tokens"}
}
fn unavailable() -> Rejection {
    Rejection {
        code: "tokenization_unavailable",
        message: "Local token counting failed; inference was not started. Stop and restart the engine before retrying",
    }
}
fn template_rejected() -> Rejection {
    Rejection {
        code: "chat_template_rejected",
        message: "This model cannot format the conversation. Start a new conversation or choose a compatible model.",
    }
}
fn request_budget(body: &Value) -> Result<u64, Rejection> {
    let output = body["max_tokens"]
        .as_u64()
        .filter(|v| *v > 0)
        .ok_or_else(invalid)?;
    if body["max_completion_tokens"]
        .as_u64()
        .is_some_and(|v| v != output)
        || body
            .get("max_completion_tokens")
            .is_some_and(|v| !v.is_u64())
        || body.get("n").is_some_and(|v| v != 1)
        || [
            "tools",
            "functions",
            "tool_choice",
            "chat_template",
            "add_generation_prompt",
            "continue_final_message",
            "add_special_tokens",
            "role_mapping",
            "images",
        ]
        .iter()
        .any(|k| body.get(*k).is_some())
    {
        return Err(invalid());
    }
    if let Some(kwargs) = body.get("chat_template_kwargs") {
        let Some(map) = kwargs.as_object() else {
            return Err(invalid());
        };
        if map
            .iter()
            .any(|(k, v)| k != "enable_thinking" || !v.is_boolean())
        {
            return Err(invalid());
        }
    }
    if let Some(messages) = body.get("messages") {
        let Some(messages) = messages
            .as_array()
            .filter(|v| !v.is_empty() && v.len() <= 1000)
        else {
            return Err(invalid());
        };
        if messages.iter().any(|m| {
            m.as_object()
                .is_none_or(|o| o.keys().any(|k| k != "role" && k != "content"))
                || !matches!(m["role"].as_str(), Some("system" | "user" | "assistant"))
                || !m["content"].is_string()
        }) {
            return Err(invalid());
        }
    } else if !body["prompt"].is_string() {
        return Err(invalid());
    }
    Ok(output)
}
fn within_limit(prompt: u64, output: u64, context: u32) -> Result<(), Rejection> {
    if prompt
        .checked_add(output)
        .is_none_or(|n| n > u64::from(context))
    {
        Err(Rejection{code:"context_length_exceeded",message:"Prompt plus requested output exceeds the qualified context; shorten the conversation or start a new one"})
    } else {
        Ok(())
    }
}
#[derive(Default)]
pub(crate) struct Counter {
    worker: Option<Worker>,
    invalidated: bool,
}
struct Worker {
    settings: VllmSettings,
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
    pending: Option<PendingCount>,
}
struct PendingCount {
    input: Vec<u8>,
    written: usize,
    reply: Vec<u8>,
    is_chat: bool,
    deadline: Instant,
}
enum CountReply {
    Tokens(u64),
    TemplateRejected,
}
impl Drop for Worker {
    fn drop(&mut self) {
        // Covers application teardown as well as faults during process cleanup.
        if matches!(self.child.try_wait(), Ok(None)) {
            #[cfg(unix)]
            if let Some(id) = self.child.id() {
                unsafe {
                    libc::kill(-(id as i32), libc::SIGKILL);
                }
            }
            let _ = self.child.start_kill();
        }
    }
}
impl Worker {
    fn spawn(settings: &VllmSettings) -> Result<Self, Rejection> {
        let python = Path::new(&settings.executable)
            .parent()
            .ok_or_else(unavailable)?
            .join("python");
        let mut command = Command::new(python);
        command
            .args([
                "-I",
                "-u",
                "-c",
                include_str!("token_budget.py"),
                &settings.model,
                "--soliton-token-counter",
            ])
            .env("HF_HUB_OFFLINE", "1")
            .env("TRANSFORMERS_OFFLINE", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        #[cfg(unix)]
        command.process_group(0);
        let mut child = command.spawn().map_err(|_| unavailable())?;
        Ok(Self {
            settings: settings.clone(),
            stdin: child.stdin.take().unwrap(),
            stdout: BufReader::new(child.stdout.take().unwrap()),
            child,
            next_id: 0,
            pending: None,
        })
    }
    async fn exchange(&mut self, body: &Value) -> Result<CountReply, Rejection> {
        // A disconnected caller may have left a partial request or reply in the
        // pipes. Settle that frame before assigning an ID to the next caller.
        if self.pending.is_some() {
            self.finish_pending().await?;
        }
        self.next_id = self.next_id.checked_add(1).ok_or_else(unavailable)?;
        let mut input = serde_json::to_vec(&json!({"id":self.next_id,"request":body}))
            .map_err(|_| invalid())?;
        input.push(b'\n');
        if input.len() > 2 * 1024 * 1024 {
            return Err(invalid());
        }
        self.pending = Some(PendingCount {
            input,
            written: 0,
            reply: Vec::new(),
            is_chat: body.get("messages").is_some(),
            deadline: Instant::now() + Duration::from_secs(30),
        });
        self.finish_pending().await
    }
    async fn finish_pending(&mut self) -> Result<CountReply, Rejection> {
        let deadline = self.pending.as_ref().unwrap().deadline;
        let reply = tokio::time::timeout_at(deadline, self.read_reply())
            .await
            .map_err(|_| unavailable())?;
        self.pending = None;
        reply
    }
    async fn read_reply(&mut self) -> Result<CountReply, Rejection> {
        let frame = self.pending.as_mut().unwrap();
        // `write` and `fill_buf` are cancellation safe. Record progress before
        // the next await, including partial reads without a newline.
        while frame.written < frame.input.len() {
            let n = self.stdin.write(&frame.input[frame.written..]).await.map_err(|_| unavailable())?;
            if n == 0 {
                return Err(unavailable());
            }
            frame.written += n;
        }
        frame.input = Vec::new();
        frame.written = 0;
        self.stdin.flush().await.map_err(|_| unavailable())?;
        loop {
            let buffer = self.stdout.fill_buf().await.map_err(|_| unavailable())?;
            if buffer.is_empty() {
                return Err(unavailable());
            }
            let newline = buffer.iter().position(|b| *b == b'\n');
            let n = newline.map_or(buffer.len(), |i| i + 1);
            if frame.reply.len() + n > 4096 {
                return Err(unavailable());
            }
            frame.reply.extend_from_slice(&buffer[..n]);
            self.stdout.consume(n);
            if newline.is_some() {
                break;
            }
        }
        let result: Value = serde_json::from_slice(&frame.reply).map_err(|_| unavailable())?;
        if result["id"].as_u64() != Some(self.next_id) {
            return Err(unavailable());
        }
        match (result.get("prompt_tokens"), result.get("error")) {
            (Some(count), None) => count.as_u64().map(CountReply::Tokens).ok_or_else(unavailable),
            (None, Some(error))
                if error.as_str() == Some("chat_template_rejected") && frame.is_chat =>
            {
                Ok(CountReply::TemplateRejected)
            }
            _ => Err(unavailable()),
        }
    }
    async fn stop(&mut self) -> Result<(), String> {
        if matches!(self.child.try_wait(), Ok(None)) {
            #[cfg(unix)]
            if let Some(id) = self.child.id() {
                unsafe {
                    libc::kill(-(id as i32), libc::SIGKILL);
                }
            }
            self.child
                .start_kill()
                .map_err(|_| "Cannot stop token counter")?;
        }
        tokio::time::timeout(Duration::from_secs(3), self.child.wait())
            .await
            .map_err(|_| "Token counter did not exit")?
            .map_err(|_| "Cannot reap token counter")?;
        Ok(())
    }
}
impl Counter {
    pub async fn stop(&mut self) -> Result<(), String> {
        if let Some(mut worker) = self.worker.take() {
            if let Err(e) = worker.stop().await {
                self.worker = Some(worker);
                return Err(e);
            }
        }
        self.invalidated = false;
        Ok(())
    }
    // Called only after the owned daemon exposes control_ready (startup gates passed).
    // Spawn is nonblocking: Python loads its tokenizer before reading the first frame.
    // Never send a synthetic prompt, consume protocol bytes or revive a failed worker.
    pub fn prepare(&mut self, settings: &Settings) -> Result<bool, Rejection> {
        if settings.engine != Engine::VllmApple
            || settings.vllm.backend != "mlx_lm"
            || settings.vllm.launch_evidence().is_empty()
        {
            return Ok(false);
        }
        if self.invalidated {
            return Err(unavailable());
        }
        if let Some(worker) = self.worker.as_mut() {
            if worker.settings != settings.vllm || !matches!(worker.child.try_wait(), Ok(None)) {
                self.invalidated = true;
                return Err(unavailable());
            }
            return Ok(false);
        }
        match Worker::spawn(&settings.vllm) {
            Ok(worker) => {
                self.worker = Some(worker);
                Ok(true)
            }
            Err(error) => {
                self.invalidated = true;
                Err(error)
            }
        }
    }
    // Caller holds the Studio lifecycle lock. An interrupted exchange keeps
    // its frame in the worker so another caller can settle it or stop it.
    pub async fn check(&mut self, settings: &Settings, body: &Value) -> Result<(), Rejection> {
        if settings.engine != Engine::VllmApple
            || settings.vllm.backend != "mlx_lm"
            || settings.vllm.launch_evidence().is_empty()
        {
            self.stop().await.map_err(|_| unavailable())?;
            return Ok(());
        }
        let output = request_budget(body)?;
        within_limit(0, output, settings.vllm.context)?;
        let count = self.count_chat(settings, body).await?;
        within_limit(count, output, settings.vllm.context)
    }

    pub(crate) async fn count_chat(
        &mut self,
        settings: &Settings,
        body: &Value,
    ) -> Result<u64, Rejection> {
        request_budget(body)?;
        if self.invalidated {
            return Err(unavailable());
        }
        if serde_json::to_vec(body).map_err(|_| invalid())?.len() + 64 > 2 * 1024 * 1024 {
            return Err(invalid());
        }
        if !self.worker.as_ref().is_some_and(|worker| worker.settings == settings.vllm) {
            self.invalidated = true;
            if let Some(mut worker) = self.worker.take() {
                worker.stop().await.map_err(|_| unavailable())?;
            }
            self.worker = Some(Worker::spawn(&settings.vllm)?);
            self.invalidated = false;
        }
        let reply = match self.worker.as_mut().unwrap().exchange(body).await {
            Ok(reply) => reply,
            Err(_) => {
                self.invalidated = true;
                if let Some(mut worker) = self.worker.take() {
                    let _ = worker.stop().await;
                }
                return Err(unavailable());
            }
        };
        match reply {
            CountReply::Tokens(count) => Ok(count),
            CountReply::TemplateRejected => Err(template_rejected()),
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    #[tokio::test]
    async fn preparation_never_counts_or_restarts_a_failed_worker() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("soliton-prewarm-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let python = dir.join("python");
        std::fs::write(&python, "#!/usr/bin/python3\nimport sys,json\nfor line in sys.stdin:\n v=json.loads(line)\n assert v['id']==1\n print(json.dumps({'id':v['id'],'prompt_tokens':10}),flush=True)\n").unwrap();
        std::fs::set_permissions(&python, std::fs::Permissions::from_mode(0o700)).unwrap();
        let mut settings = Settings::default();
        let mut counter = Counter::default();
        assert!(!counter.prepare(&settings).unwrap());
        assert!(counter.worker.is_none());
        settings.engine = Engine::VllmApple;
        settings.vllm.backend = "mlx_lm".into();
        settings.vllm.evidence = "/fixture/qualified".into();
        settings.vllm.executable = dir.join("server").to_string_lossy().into();
        assert!(counter.prepare(&settings).unwrap());
        let pid = counter.worker.as_ref().unwrap().child.id().unwrap();
        assert_eq!(counter.worker.as_ref().unwrap().next_id, 0);
        assert!(!counter.prepare(&settings).unwrap());
        counter
            .check(&settings, &json!({"prompt":"hello","max_tokens":16}))
            .await
            .unwrap();
        assert_eq!(counter.worker.as_ref().unwrap().child.id(), Some(pid));
        unsafe {
            libc::kill(pid as i32, libc::SIGKILL);
        }
        counter.worker.as_mut().unwrap().child.wait().await.unwrap();
        assert!(counter.prepare(&settings).is_err());
        assert!(counter.prepare(&settings).is_err());
        assert_eq!(
            counter
                .check(&settings, &json!({"prompt":"hello","max_tokens":16}))
                .await
                .unwrap_err()
                .code,
            "tokenization_unavailable"
        );
        counter.stop().await.unwrap();
        assert!(counter.prepare(&settings).unwrap());
        counter.stop().await.unwrap();
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[cfg(unix)]
    #[tokio::test]
    async fn reuse_failure_and_stop_are_isolated() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("soliton-counter-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let python = dir.join("python");
        std::fs::write(&python, r#"#!/usr/bin/python3
import json, sys
for line in sys.stdin:
    frame = json.loads(line)
    result = {"id": frame["id"]}
    if any(m["role"] == "system" for m in frame["request"].get("messages", [])):
        result["error"] = "chat_template_rejected"
    else:
        result["prompt_tokens"] = 10
    print(json.dumps(result), flush=True)
"#).unwrap();
        std::fs::set_permissions(&python, std::fs::Permissions::from_mode(0o700)).unwrap();
        let mut settings = Settings::default();
        settings.engine = Engine::VllmApple;
        settings.vllm.evidence = "/fixture/evidence".into();
        settings.vllm.executable = dir.join("server").to_string_lossy().into();
        let request = json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":64});
        let mut counter = Counter::default();
        counter.check(&settings, &request).await.unwrap();
        let pid = counter.worker.as_ref().unwrap().child.id().unwrap();
        let unsupported = json!({"messages":[{"role":"system","content":"Use a short title."},
            {"role":"user","content":"hello"}],"max_tokens":64});
        assert_eq!(counter.check(&settings, &unsupported).await.unwrap_err().code, "chat_template_rejected");
        assert!(!counter.invalidated);
        counter.check(&settings, &request).await.unwrap();
        assert_eq!(counter.worker.as_ref().unwrap().child.id(), Some(pid));
        let mut overflow = request.clone();
        overflow["max_tokens"] = json!(1024);
        assert_eq!(
            counter.check(&settings, &overflow).await.unwrap_err().code,
            "context_length_exceeded"
        );
        counter.check(&settings, &request).await.unwrap();
        assert_eq!(counter.worker.as_ref().unwrap().child.id(), Some(pid));
        let mut changed = settings.clone();
        changed.vllm.evidence = "/fixture/new-evidence".into();
        counter.check(&changed, &request).await.unwrap();
        assert_eq!(unsafe { libc::kill(pid as i32, 0) }, -1);
        counter.stop().await.unwrap();
        assert_eq!(unsafe { libc::kill(pid as i32, 0) }, -1);
        std::fs::write(&python,"#!/usr/bin/python3\nimport sys\nfor line in sys.stdin: print('PRIVATE invalid json',flush=True)\n").unwrap();
        assert_eq!(
            counter.check(&settings, &request).await.unwrap_err().code,
            "tokenization_unavailable"
        );
        assert!(counter.worker.is_none());
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[cfg(unix)]
    #[tokio::test]
    async fn cancelled_count_settles_its_partial_reply_before_the_next_request() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("soliton-counter-cancel-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let python = dir.join("python");
        std::fs::write(&python, r#"#!/usr/bin/python3
import json, sys, time
from pathlib import Path

release = Path(sys.argv[0]).with_name("release")
for line in sys.stdin:
    frame = json.loads(line)
    response = json.dumps({"id": frame["id"], "prompt_tokens": 10 + frame["id"]})
    if frame["id"] == 2:
        sys.stdout.write(response[:8])
        sys.stdout.flush()
        while not release.exists():
            time.sleep(0.01)
        response = response[8:]
    print(response, flush=True)
"#).unwrap();
        std::fs::set_permissions(&python, std::fs::Permissions::from_mode(0o700)).unwrap();
        let mut settings = Settings::default();
        settings.engine = Engine::VllmApple;
        settings.vllm.evidence = "/fixture/evidence".into();
        settings.vllm.executable = dir.join("server").to_string_lossy().into();
        let request = json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":64});
        let mut counter = Counter::default();
        assert_eq!(counter.count_chat(&settings, &request).await.unwrap(), 11);
        let pid = counter.worker.as_ref().unwrap().child.id();
        assert!(tokio::time::timeout(Duration::from_millis(500), counter.count_chat(&settings, &request)).await.is_err());
        let pending = counter.worker.as_ref().unwrap().pending.as_ref().unwrap();
        assert_eq!(pending.reply.len(), 8);
        assert!(!counter.invalidated);
        std::fs::write(dir.join("release"), b"").unwrap();
        assert_eq!(counter.count_chat(&settings, &request).await.unwrap(), 13);
        assert_eq!(counter.worker.as_ref().unwrap().child.id(), pid);
        counter.stop().await.unwrap();
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[cfg(unix)]
    #[tokio::test]
    async fn bad_frames_and_dead_workers_require_restart() {
        use std::os::unix::fs::PermissionsExt;
        let dir =
            std::env::temp_dir().join(format!("soliton-counter-faults-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let python = dir.join("python");
        let good="#!/usr/bin/python3\nimport sys,json\nfor line in sys.stdin:\n v=json.loads(line)\n print(json.dumps({'id':v['id'],'prompt_tokens':10}),flush=True)\n";
        std::fs::write(&python, good).unwrap();
        std::fs::set_permissions(&python, std::fs::Permissions::from_mode(0o700)).unwrap();
        let mut settings = Settings::default();
        settings.engine = Engine::VllmApple;
        settings.vllm.evidence = "/fixture/evidence".into();
        settings.vllm.executable = dir.join("server").to_string_lossy().into();
        let request = json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":64});
        let mut c = Counter::default();
        c.check(&settings, &request).await.unwrap();
        let pid = c.worker.as_ref().unwrap().child.id().unwrap();
        unsafe {
            libc::kill(pid as i32, libc::SIGKILL);
        }
        assert!(c.check(&settings, &request).await.is_err());
        assert!(c.invalidated);
        assert!(c.worker.is_none());
        assert!(c.check(&settings, &request).await.is_err());
        c.stop().await.unwrap();
        for output in [
            "{\"id\":999,\"prompt_tokens\":10}",
            "{\"id\":1,\"prompt_tokens\":10,\"error\":\"chat_template_rejected\"}",
            "x".repeat(5000).as_str(),
        ] {
            std::fs::write(&python,format!("#!/usr/bin/python3\nimport sys\nfor line in sys.stdin: print({:?},flush=True)\n",output)).unwrap();
            assert!(c.check(&settings, &request).await.is_err());
            assert!(c.worker.is_none());
            c.stop().await.unwrap();
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[tokio::test]
    async fn missing_counter_fails_closed_without_launching_inference() {
        let mut settings = Settings::default();
        settings.engine = Engine::VllmApple;
        settings.vllm.evidence = "/fixture/evidence".into();
        settings.vllm.executable = "/nonexistent-soliton-backend/server".into();
        let request = json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":64});
        assert_eq!(
            Counter::default()
                .check(&settings, &request)
                .await
                .unwrap_err()
                .code,
            "tokenization_unavailable"
        );
    }
    #[test]
    fn budget_covers_templates_output_and_unsupported_shapes() {
        let plain = json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":64});
        assert_eq!(request_budget(&plain).unwrap(), 64);
        assert!(within_limit(960, 64, 1024).is_ok());
        assert_eq!(
            within_limit(961, 64, 1024).unwrap_err().code,
            "context_length_exceeded"
        );
        assert!(within_limit(u64::MAX, 64, 1024).is_err());
        for patch in [
            json!({"max_tokens":0}),
            json!({"max_completion_tokens":65}),
            json!({"n":2}),
            json!({"tools":[]}),
            json!({"chat_template_kwargs":{"anything":true}}),
            json!({"messages":[{"role":"user","content":[]} ]}),
        ] {
            let mut v = plain.clone();
            for (k, value) in patch.as_object().unwrap() {
                v[k] = value.clone();
            }
            assert!(request_budget(&v).is_err());
        }
    }
}
