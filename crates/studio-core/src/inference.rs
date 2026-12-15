//! Incremental upstream parsing. Timings/counts are reported values, never estimates.
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
const TEXT_LIMIT: usize = 1024 * 1024;
#[derive(Clone, Default, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Usage {
    pub prompt: Option<u64>,
    pub completion: Option<u64>,
    pub total: Option<u64>,
    pub cached: Option<u64>,
    #[serde(default)]
    pub cache_creation: Option<u64>,
    pub reasoning: Option<u64>,
}
#[derive(Clone, Default, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Timings {
    pub prompt_ms: Option<f64>,
    #[serde(default)]
    pub prompt_tokens: Option<u64>,
    pub decode_ms: Option<f64>,
    pub tokens_per_second: Option<f64>,
}
#[derive(Clone, Default, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PromptProcessing {
    pub uncached_tokens: Option<u64>,
    pub cache_hit_percent: Option<f64>,
    pub tokens_per_second: Option<f64>,
}
/// Gateway wall times, not GPU/kernel times. Offsets share one receipt clock.
#[derive(Clone, Default, Debug, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct GatewayTimings {
    pub engine_session: Option<String>,
    pub lifecycle_wait_ms: Option<f64>,
    pub admission_ms: Option<f64>,
    pub admission_rejected: Option<bool>,
    pub dispatch_ms: Option<f64>,
    pub upstream_headers_ms: Option<f64>,
    pub first_content_ms: Option<f64>,
    pub elapsed_ms: Option<f64>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Metrics {
    pub id: String,
    pub source: String,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
    pub started_at: u64,
    pub status: String,
    pub elapsed_ms: Option<u64>,
    pub first_output_ms: Option<u64>,
    pub first_answer_ms: Option<u64>,
    pub finish_reason: Option<String>,
    pub usage: Option<Usage>,
    pub timings: Option<Timings>,
    #[serde(default)]
    pub prompt_processing: Option<PromptProcessing>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gateway: Option<GatewayTimings>,
}
impl Metrics {
    pub fn prompt_processing(&self) -> PromptProcessing {
        let prompt = self.usage.as_ref().and_then(|u| u.prompt);
        let cached = self.usage.as_ref().and_then(|u| u.cached);
        if prompt.zip(cached).is_some_and(|(p, c)| c > p) {
            return PromptProcessing::default();
        }
        let from_usage = prompt.zip(cached).and_then(|(p, c)| p.checked_sub(c));
        let measured = self.timings.as_ref().and_then(|t| t.prompt_tokens);
        if measured.zip(prompt).is_some_and(|(n, p)| n > p) {
            return PromptProcessing::default();
        }
        let consistent = !measured.zip(from_usage).is_some_and(|(n, u)| n != u);
        let uncached_tokens = if consistent {
            measured.or(from_usage)
        } else {
            None
        };
        let cache_hit_percent = prompt
            .zip(cached)
            .filter(|(p, _)| *p > 0)
            .map(|(p, c)| c as f64 / p as f64 * 100.0);
        let tokens_per_second = uncached_tokens
            .zip(self.timings.as_ref().and_then(|t| t.prompt_ms))
            .filter(|(n, ms)| self.status == "completed" && *n > 0 && ms.is_finite() && *ms > 0.0)
            .map(|(n, ms)| n as f64 * 1000.0 / ms)
            .filter(|n| n.is_finite());
        PromptProcessing {
            uncached_tokens,
            cache_hit_percent,
            tokens_per_second,
        }
    }
}
#[derive(Clone, Default, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolCall {
    pub index: u64,
    pub id: String,
    pub name: String,
    pub arguments: String,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Inference {
    pub reasoning: String,
    pub tools: Vec<ToolCall>,
    pub metrics: Metrics,
    pub truncated: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub photon_evidence: Vec<crate::photon::EvidenceExcerpt>,
}
pub struct Tracker {
    pub info: Inference,
    pub answer: String,
    start: Instant,
    buffer: Vec<u8>,
    events: EventStream,
    finished: bool,
    stream_ended: bool,
    anthropic_input: Option<u64>,
    anthropic_cached: Option<u64>,
    anthropic_created: Option<u64>,
    gateway_start: Option<Instant>,
    admission_start: Option<Instant>,
    dispatch_start: Option<Instant>,
    photon_evidence_input: Option<crate::photon::EvidenceInput>,
    pending_photon_evidence: Vec<crate::photon::EvidenceExcerpt>,
}

#[derive(Default)]
struct EventStream {
    line: Vec<u8>,
    data: Vec<u8>,
    has_data: bool,
    saw_line: bool,
    skip_lf: bool,
    discard_line: bool,
    discard_event: bool,
}

enum Frame {
    Json(Value),
    Done,
    Invalid,
    TooLarge,
}

impl EventStream {
    fn feed(&mut self, mut bytes: &[u8], mut emit: impl FnMut(Frame)) {
        while !bytes.is_empty() {
            if std::mem::take(&mut self.skip_lf) && bytes[0] == b'\n' {
                bytes = &bytes[1..];
                continue;
            }
            let boundary = bytes.iter().position(|&b| b == b'\r' || b == b'\n');
            let segment = &bytes[..boundary.unwrap_or(bytes.len())];
            if !self.discard_line && segment.len() > TEXT_LIMIT - self.line.len() {
                self.line.clear();
                self.discard_line = true;
                self.overflow(&mut emit);
            }
            let Some(end) = boundary else {
                if !self.discard_line {
                    self.line.extend_from_slice(segment);
                }
                break;
            };
            self.skip_lf = bytes[end] == b'\r';
            bytes = &bytes[end + 1..];
            if std::mem::take(&mut self.discard_line) {
                self.saw_line = true;
            } else if self.line.is_empty() {
                self.process_line(segment, &mut emit);
            } else {
                let mut line = std::mem::take(&mut self.line);
                line.extend_from_slice(segment);
                self.process_line(&line, &mut emit);
                line.clear();
                self.line = line;
            }
        }
    }

    fn process_line(&mut self, line: &[u8], emit: &mut impl FnMut(Frame)) {
        let line = if std::mem::replace(&mut self.saw_line, true) {
            line
        } else {
            line.strip_prefix(b"\xef\xbb\xbf").unwrap_or(line)
        };
        if line.is_empty() {
            self.flush(emit);
        } else if !self.discard_event {
            let value = match line.strip_prefix(b"data:") {
                Some(value) => value.strip_prefix(b" ").unwrap_or(value),
                None if line == b"data" => b"",
                None => return,
            };
            if value.len().saturating_add(usize::from(self.has_data)) <= TEXT_LIMIT - self.data.len()
            {
                if self.has_data {
                    self.data.push(b'\n');
                }
                self.data.extend_from_slice(value);
                self.has_data = true;
            } else {
                self.overflow(emit);
            }
        }
    }

    fn overflow(&mut self, emit: &mut impl FnMut(Frame)) {
        if !std::mem::replace(&mut self.discard_event, true) {
            self.data.clear();
            emit(Frame::TooLarge);
        }
    }

    fn flush(&mut self, emit: &mut impl FnMut(Frame)) {
        if !self.discard_event && !self.data.is_empty() {
            emit(if self.data.trim_ascii() == b"[DONE]" {
                Frame::Done
            } else {
                serde_json::from_slice(&self.data).map_or(Frame::Invalid, Frame::Json)
            });
        }
        self.data.clear();
        self.has_data = false;
        self.discard_event = false;
    }

    fn finish(&mut self, mut emit: impl FnMut(Frame)) {
        // A few local servers end with a complete data line and no blank line.
        let line = std::mem::take(&mut self.line);
        if !line.is_empty() {
            self.process_line(&line, &mut emit);
        }
        self.flush(&mut emit);
    }
}

fn number(v: &Value) -> Option<f64> {
    v.as_f64().filter(|n| n.is_finite() && *n >= 0.)
}
fn append(dest: &mut String, text: &str, limit: usize) -> bool {
    let mut remaining = limit.saturating_sub(dest.len()).min(text.len());
    while !text.is_char_boundary(remaining) {
        remaining -= 1;
    }
    dest.push_str(&text[..remaining]);
    remaining < text.len()
}
impl Tracker {
    pub fn new(source: &str, model: &str) -> Self {
        Self {
            info: Inference {
                reasoning: String::new(),
                tools: Vec::new(),
                truncated: false,
                photon_evidence: Vec::new(),
                metrics: Metrics {
                    id: uuid::Uuid::new_v4().to_string(),
                    source: source.into(),
                    engine: None,
                    model: model.chars().take(128).collect(),
                    started_at: SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_millis() as u64,
                    status: "running".into(),
                    elapsed_ms: None,
                    first_output_ms: None,
                    first_answer_ms: None,
                    finish_reason: None,
                    usage: None,
                    timings: None,
                    prompt_processing: None,
                    gateway: None,
                },
            },
            answer: String::new(),
            start: Instant::now(),
            buffer: Vec::new(),
            events: EventStream::default(),
            finished: false,
            stream_ended: false,
            anthropic_input: None,
            anthropic_cached: None,
            anthropic_created: None,
            gateway_start: None,
            admission_start: None,
            dispatch_start: None,
            photon_evidence_input: None,
            pending_photon_evidence: Vec::new(),
        }
    }
    pub(crate) fn capture_photon_evidence(&mut self, content: &str) {
        self.photon_evidence_input = crate::photon::EvidenceInput::from_content(content);
    }
    pub fn begin_gateway(&mut self, received: Instant) {
        self.gateway_start = Some(received);
        self.info.metrics.gateway = Some(GatewayTimings::default());
    }
    pub fn admission_started(&mut self) {
        self.admission_start = Some(Instant::now());
    }
    pub fn reject(&mut self) {
        if let Some(g) = &mut self.info.metrics.gateway {
            g.admission_rejected = Some(true);
        }
        self.finish("error", false);
    }
    pub fn restart_legacy_clock(&mut self) {
        self.start = Instant::now();
        self.info.metrics.started_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;
    }
    fn admission_finished(&mut self) {
        if let (Some(start), Some(g)) =
            (self.admission_start.take(), &mut self.info.metrics.gateway)
        {
            g.admission_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
        }
    }
    pub fn dispatched(&mut self) {
        self.admission_finished();
        if let Some(g) = &mut self.info.metrics.gateway {
            g.admission_rejected = Some(false);
        }
        self.dispatch_start = Some(Instant::now());
        if let (Some(start), Some(g)) = (self.gateway_start, &mut self.info.metrics.gateway) {
            g.dispatch_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
        }
    }
    pub fn upstream_headers_received(&mut self) {
        self.upstream_headers_received_at(Instant::now());
    }
    pub(crate) fn upstream_headers_received_at(&mut self, received: Instant) {
        if let (Some(start), Some(g)) = (self.dispatch_start, &mut self.info.metrics.gateway) {
            g.upstream_headers_ms = Some(received.saturating_duration_since(start).as_secs_f64() * 1000.0);
        }
    }
    pub fn value(&mut self, v: &Value) {
        // Normalize Anthropic events to the same display model without executing calls.
        let kind = v["type"].as_str().unwrap_or("");
        if kind == "message_start" {
            self.value(&v["message"]);
            return;
        }
        let u = &v["usage"];
        if [
            "input_tokens",
            "output_tokens",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
        ]
        .iter()
        .any(|key| u.get(key).is_some())
        {
            if let Some(n) = u["input_tokens"].as_u64() {
                self.anthropic_input = Some(n);
            }
            if let Some(n) = u["cache_read_input_tokens"].as_u64() {
                self.anthropic_cached = Some(n);
            }
            if let Some(n) = u["cache_creation_input_tokens"].as_u64() {
                self.anthropic_created = Some(n);
            }
            let usage = self.info.metrics.usage.get_or_insert_with(Usage::default);
            usage.prompt = self
                .anthropic_input
                .and_then(|n| n.checked_add(self.anthropic_cached.unwrap_or(0)))
                .and_then(|n| n.checked_add(self.anthropic_created.unwrap_or(0)));
            usage.cached = self.anthropic_cached;
            usage.cache_creation = self.anthropic_created;
            if let Some(n) = u["output_tokens"].as_u64() {
                usage.completion = Some(n);
            }
            usage.total = usage
                .prompt
                .zip(usage.completion)
                .and_then(|(p, c)| p.checked_add(c));
        }
        if kind == "message_delta" || kind == "message" {
            let reason = if kind == "message" {
                &v["stop_reason"]
            } else {
                &v["delta"]["stop_reason"]
            };
            if let Some(reason) = reason.as_str() {
                self.finished = true;
                self.info.metrics.finish_reason = Some(reason.chars().take(80).collect());
            }
        }
        if kind == "message_stop" {
            self.finished = true;
            self.stream_ended = true;
        }
        if kind == "error" {
            self.info.metrics.status = "error".into();
        }
        if kind == "message" {
            if let Some(blocks) = v["content"].as_array() {
                for (index, block) in blocks.iter().enumerate() {
                    self.anthropic_block(block, index as u64, false);
                }
            }
        } else if kind == "content_block_start" {
            self.anthropic_block(&v["content_block"], v["index"].as_u64().unwrap_or(0), true);
        } else if kind == "content_block_delta" {
            let d = &v["delta"];
            let delta = match d["type"].as_str().unwrap_or("") {
                "thinking_delta" => serde_json::json!({"reasoning_content":d["thinking"]}),
                "text_delta" => serde_json::json!({"content":d["text"]}),
                "input_json_delta" => {
                    serde_json::json!({"tool_calls":[{"index":v["index"],"function":{"arguments":d["partial_json"]}}]})
                }
                _ => Value::Null,
            };
            if !delta.is_null() {
                self.value(&serde_json::json!({"choices":[{"delta":delta}]}));
            }
        }
        let ms = self.start.elapsed().as_millis() as u64;
        self.info.metrics.elapsed_ms = Some(ms);
        if let Some(model) = v["model"].as_str() {
            self.info.metrics.model = model.chars().take(128).collect();
        }
        if v.get("error").is_some_and(|e| !e.is_null()) {
            self.info.metrics.status = "error".into();
        }
        if v["usage"].is_object()
            && (u.get("prompt_tokens").is_some()
                || u.get("completion_tokens").is_some()
                || u.get("total_tokens").is_some()
                || u.get("prompt_tokens_details").is_some()
                || u.get("completion_tokens_details").is_some())
        {
            let u = &v["usage"];
            let usage = self.info.metrics.usage.get_or_insert_with(Usage::default);
            if let Some(n) = u["prompt_tokens"].as_u64() {
                usage.prompt = Some(n);
            }
            if let Some(n) = u["completion_tokens"].as_u64() {
                usage.completion = Some(n);
            }
            if let Some(n) = u["total_tokens"].as_u64() {
                usage.total = Some(n);
            }
            if let Some(n) = u["prompt_tokens_details"]["cached_tokens"].as_u64() {
                usage.cached = Some(n);
            }
            if let Some(n) = u["completion_tokens_details"]["reasoning_tokens"].as_u64() {
                usage.reasoning = Some(n);
            }
        }
        if let Some(ms) = number(&u["kapitsa"]["prefill_ms"]) {
            self.info
                .metrics
                .timings
                .get_or_insert_with(Timings::default)
                .prompt_ms = Some(ms);
        }
        if v["timings"].is_object() {
            let t = &v["timings"];
            let timings = self
                .info
                .metrics
                .timings
                .get_or_insert_with(Timings::default);
            if let Some(n) = number(&t["prompt_ms"]) {
                timings.prompt_ms = Some(n);
            }
            if let Some(n) = t["prompt_n"].as_u64() {
                timings.prompt_tokens = Some(n);
            }
            if let Some(n) = number(&t["predicted_ms"]) {
                timings.decode_ms = Some(n);
            }
            if let Some(n) = number(&t["predicted_per_second"]) {
                timings.tokens_per_second = Some(n);
            }
        }
        let Some(choice) = v["choices"].as_array().and_then(|a| a.first()) else {
            return;
        };
        if let Some(reason) = choice["finish_reason"].as_str() {
            self.finished = true;
            self.info.metrics.finish_reason = Some(reason.chars().take(80).collect());
            self.pending_photon_evidence = if reason == "stop" {
                self.photon_evidence_input.as_ref().and_then(|input| input.verify(&v["soliton_evidence"]))
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
        }
        let d = if choice["delta"].is_object() {
            &choice["delta"]
        } else {
            &choice["message"]
        };
        let content = d["content"].as_str().unwrap_or("");
        let reasoning = d["reasoning_content"].as_str().unwrap_or("");
        let calls = d["tool_calls"].as_array();
        if !content.is_empty() || !reasoning.is_empty() || calls.is_some_and(|c| !c.is_empty()) {
            self.info.metrics.first_output_ms.get_or_insert(ms);
            if let (Some(start), Some(g)) = (self.gateway_start, &mut self.info.metrics.gateway) {
                g.first_content_ms
                    .get_or_insert_with(|| start.elapsed().as_secs_f64() * 1000.0);
            }
        }
        if !content.is_empty() {
            self.info.metrics.first_answer_ms.get_or_insert(ms);
        }
        self.info.truncated |= append(&mut self.answer, content, TEXT_LIMIT);
        self.info.truncated |= append(&mut self.info.reasoning, reasoning, TEXT_LIMIT);
        if let Some(calls) = calls {
            for (position, call) in calls.iter().enumerate() {
                let index = call["index"].as_u64().unwrap_or(position as u64);
                if index >= 64 {
                    self.info.truncated = true;
                    continue;
                }
                if !self.info.tools.iter().any(|c| c.index == index) {
                    self.info.tools.push(ToolCall {
                        index,
                        ..Default::default()
                    });
                }
                let tool = self
                    .info
                    .tools
                    .iter_mut()
                    .find(|c| c.index == index)
                    .unwrap();
                if let Some(id) = call["id"].as_str() {
                    self.info.truncated |= append(&mut tool.id, id, 256);
                }
                if let Some(name) = call["function"]["name"].as_str() {
                    self.info.truncated |= append(&mut tool.name, name, 256);
                }
                if let Some(args) = call["function"]["arguments"].as_str() {
                    self.info.truncated |= append(&mut tool.arguments, args, 65536);
                }
            }
        }
    }
    fn anthropic_block(&mut self, b: &Value, index: u64, streaming: bool) {
        let delta = match b["type"].as_str().unwrap_or("") {
            "thinking" => serde_json::json!({"reasoning_content":b["thinking"]}),
            "text" => serde_json::json!({"content":b["text"]}),
            "tool_use" => {
                serde_json::json!({"tool_calls":[{"index":index,"id":b["id"],"function":{"name":b["name"],"arguments":if streaming && b["input"].as_object().is_some_and(|o|o.is_empty()) {String::new()}else{b["input"].to_string()}}}]})
            }
            _ => Value::Null,
        };
        if !delta.is_null() {
            self.value(&serde_json::json!({"choices":[{"delta":delta}]}));
        }
    }
    pub fn feed_json(&mut self, bytes: &[u8]) {
        self.info.metrics.elapsed_ms = Some(self.start.elapsed().as_millis() as u64);
        if self.buffer.len().saturating_add(bytes.len()) > TEXT_LIMIT {
            self.buffer.clear();
            self.info.truncated = true;
            self.info.metrics.status = "error".into();
        } else if !self.info.truncated {
            self.buffer.extend_from_slice(bytes);
        }
    }
    /// Returns true when a data frame or parser error is ready to publish.
    pub fn feed(&mut self, bytes: &[u8]) -> bool {
        if self.stream_ended {
            return false;
        }
        self.info.metrics.elapsed_ms = Some(self.start.elapsed().as_millis() as u64);
        let mut events = std::mem::take(&mut self.events);
        let mut observed = false;
        events.feed(bytes, |frame| {
            observed |= self.frame(frame);
        });
        self.events = events;
        observed
    }
    fn frame(&mut self, frame: Frame) -> bool {
        if self.stream_ended {
            return false;
        }
        match frame {
            Frame::Json(value) => self.value(&value),
            Frame::Done => {
                self.finished = true;
                self.stream_ended = true;
            }
            Frame::Invalid => self.info.metrics.status = "error".into(),
            Frame::TooLarge => {
                self.info.truncated = true;
                self.info.metrics.status = "error".into();
            }
        }
        true
    }
    pub(crate) fn transport_failed(&mut self) {
        // EOF compatibility may flush a final data line. On a broken transport
        // only frames that reached their event boundary have been received.
        self.events = EventStream::default();
        self.buffer.clear();
        if !self.stream_ended {
            self.info.metrics.status = "error".into();
        }
    }
    pub(crate) fn finish_event_stream(&mut self) {
        let mut events = std::mem::take(&mut self.events);
        events.finish(|frame| {
            self.frame(frame);
        });
    }
    pub fn finish(&mut self, fallback: &str, json: bool) {
        self.admission_finished();
        if !json && fallback != "cancelled" {
            self.finish_event_stream();
        }
        if json {
            if let Ok(v) = serde_json::from_slice::<Value>(&self.buffer) {
                self.value(&v);
                self.finished = self.finished
                    || v["choices"].is_array()
                    || (v["type"] == "message" && v["content"].is_array());
            }
        }
        self.info.metrics.elapsed_ms = Some(self.start.elapsed().as_millis() as u64);
        if let (Some(start), Some(g)) = (self.gateway_start, &mut self.info.metrics.gateway) {
            g.elapsed_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
        }
        if self.info.metrics.status != "error" {
            self.info.metrics.status = if self.finished {
                match self.info.metrics.finish_reason.as_deref() {
                    Some("cancelled") => "cancelled",
                    Some("error") => "error",
                    _ => "completed",
                }
            } else {
                fallback
            }
            .into();
        }
        self.info.metrics.prompt_processing = Some(self.info.metrics.prompt_processing());
        // The browser closes its reader after [DONE]. A completed turn keeps
        // its proof even when that close wins the race against upstream EOF.
        if self.stream_ended && !self.info.truncated
            && self.info.metrics.status == "completed"
            && self.info.metrics.finish_reason.as_deref() == Some("stop") && !self.answer.is_empty()
        {
            self.info.photon_evidence = std::mem::take(&mut self.pending_photon_evidence);
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn completed(value: Value) -> Tracker {
        let mut t = Tracker::new("chat", "fixture");
        t.value(&value);
        t.finish("error", false);
        t
    }

    #[test]
    fn photon_evidence_is_verified_and_only_published_after_completion() {
        use sha2::{Digest, Sha256};
        let source = "前文。根拠。";
        let digest = crate::omni_runtime::digest_hex(&Sha256::digest(source.as_bytes()));
        let payload = serde_json::json!({
            "record": "A",
            "sources": [
                {"record": "A", "revision": 9, "text": source},
                {"record": "A", "revision": 5, "text": source},
                {"record": "A", "revision": 1, "text": "Older."}
            ]
        });
        let frame = serde_json::json!({
            "choices": [{"delta": {"content": "8143"}, "finish_reason": "stop"}],
            "soliton_evidence": [{"record": "A", "revision": 9, "sha256": digest,
                                  "startByte": "前文。".len(), "endByte": source.len()}]
        });
        let run = |value: &Value, payload: &Value, done: bool, fallback: &str| {
            let mut t = Tracker::new("chat", crate::photon::CONTEXT_MODEL);
            t.capture_photon_evidence(&payload.to_string());
            t.feed(format!("data: {value}\n\n").as_bytes());
            assert!(t.info.photon_evidence.is_empty());
            if done {
                t.feed(b"data: [DONE]\n\n");
            }
            t.finish(fallback, false);
            serde_json::to_value(t.info).unwrap()
        };
        let verified = run(&frame, &payload, true, "error");
        assert_eq!(verified["photonEvidence"][0]["excerpt"], "根拠。");
        assert!(serde_json::from_value::<Inference>(verified).is_ok());
        assert!(run(&frame, &payload, false, "error").get("photonEvidence").is_none());
        assert!(run(&frame, &payload, false, "cancelled").get("photonEvidence").is_none());
        assert_eq!(run(&frame, &payload, true, "cancelled")["photonEvidence"][0]["excerpt"], "根拠。");
        let mut bad = frame.clone();
        bad["soliton_evidence"][0]["startByte"] = serde_json::json!(1);
        assert!(run(&bad, &payload, true, "error").get("photonEvidence").is_none());
        bad = frame.clone();
        bad["soliton_evidence"][0]["revision"] = serde_json::json!(5);
        assert!(run(&bad, &payload, true, "error").get("photonEvidence").is_none());
        let mut revised = payload.clone();
        revised["sources"][0]["text"] = serde_json::json!("前文。変更。");
        assert!(run(&frame, &revised, true, "error").get("photonEvidence").is_none());
    }
    #[test]
    fn gateway_clock_includes_admission_without_changing_legacy_clock() {
        let mut t = Tracker::new("api", "fixture");
        t.begin_gateway(Instant::now() - std::time::Duration::from_millis(100));
        t.admission_started();
        t.restart_legacy_clock();
        t.dispatched();
        t.upstream_headers_received();
        t.value(&serde_json::json!({"choices":[{"delta":{"role":"assistant"}}]}));
        assert!(t
            .info
            .metrics
            .gateway
            .as_ref()
            .unwrap()
            .first_content_ms
            .is_none());
        t.value(
            &serde_json::json!({"choices":[{"delta":{"content":"hello"},"finish_reason":"stop"}]}),
        );
        let first = t
            .info
            .metrics
            .gateway
            .as_ref()
            .unwrap()
            .first_content_ms
            .unwrap();
        t.finish("error", false);
        let g = t.info.metrics.gateway.as_ref().unwrap();
        assert!(first >= 100.0);
        assert!(first - t.info.metrics.first_output_ms.unwrap() as f64 >= 99.0);
        assert!(g.elapsed_ms.unwrap() >= first);
        assert!(g.dispatch_ms.unwrap() >= 100.0);
        assert_eq!(g.admission_rejected, Some(false));
        assert_eq!(t.info.metrics.status, "completed");
        assert!(t.info.metrics.timings.is_none());
    }
    #[test]
    fn gateway_refusal_cancel_and_legacy_do_not_invent_unreached_stages() {
        let mut t = Tracker::new("api", "fixture");
        let legacy = serde_json::to_value(&t.info.metrics).unwrap();
        assert!(legacy.get("gateway").is_none());
        let old: Metrics = serde_json::from_value(legacy).unwrap();
        assert!(old.gateway.is_none());
        t.begin_gateway(Instant::now());
        t.admission_started();
        t.reject();
        let g = t.info.metrics.gateway.as_ref().unwrap();
        assert_eq!(g.admission_rejected, Some(true));
        assert!(g.admission_ms.is_some());
        assert!(
            g.dispatch_ms.is_none()
                && g.upstream_headers_ms.is_none()
                && g.first_content_ms.is_none()
        );
        assert_eq!(t.info.metrics.status, "error");
        let mut cancelled = Tracker::new("chat", "fixture");
        cancelled.begin_gateway(Instant::now());
        cancelled.dispatched();
        cancelled.finish("cancelled", false);
        assert_eq!(cancelled.info.metrics.status, "cancelled");
        assert!(cancelled
            .info
            .metrics
            .gateway
            .unwrap()
            .upstream_headers_ms
            .is_none());
    }
    #[test]
    fn kapitsa_cache_aware_prefill_and_decode_remain_distinct() {
        let t = completed(
            serde_json::json!({"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}],
            "usage":{"prompt_tokens":1000,"prompt_tokens_details":{"cached_tokens":800},"kapitsa":{"prefill_ms":100}},
            "timings":{"predicted_per_second":50}}),
        );
        let p = t.info.metrics.prompt_processing.as_ref().unwrap();
        assert_eq!(p.uncached_tokens, Some(200));
        assert_eq!(p.cache_hit_percent, Some(80.0));
        assert_eq!(p.tokens_per_second, Some(2000.0));
        assert_eq!(
            t.info.metrics.timings.as_ref().unwrap().tokens_per_second,
            Some(50.0)
        );
    }
    #[test]
    fn terminal_cancel_or_error_reason_never_reports_successful_prefill() {
        for reason in ["cancelled", "error"] {
            let t = completed(serde_json::json!({"choices":[{"finish_reason":reason}],
                "usage":{"prompt_tokens":100,"prompt_tokens_details":{"cached_tokens":80}},
                "timings":{"prompt_ms":50}}));
            assert_eq!(t.info.metrics.status, reason);
            assert!(t
                .info
                .metrics
                .prompt_processing
                .unwrap()
                .tokens_per_second
                .is_none());
        }
    }
    #[test]
    fn missing_cache_counts_cannot_manufacture_prefill_speed() {
        let t = completed(serde_json::json!({"choices":[{"finish_reason":"stop"}],
            "usage":{"prompt_tokens":1000},"timings":{"prompt_ms":100}}));
        let p = t.info.metrics.prompt_processing.unwrap();
        assert!(
            p.uncached_tokens.is_none()
                && p.cache_hit_percent.is_none()
                && p.tokens_per_second.is_none()
        );
    }
    #[test]
    fn explicit_llama_processed_tokens_work_without_cache_usage() {
        let t = completed(serde_json::json!({"choices":[{"finish_reason":"stop"}],
            "timings":{"prompt_n":200,"prompt_ms":100}}));
        let p = t.info.metrics.prompt_processing.unwrap();
        assert_eq!(p.uncached_tokens, Some(200));
        assert_eq!(p.tokens_per_second, Some(2000.0));
        assert!(p.cache_hit_percent.is_none());
    }
    #[test]
    fn cache_metrics_reject_inconsistent_counters_and_zero_time() {
        for (prompt, cached, processed, ms, expected_cache) in [
            (100, 101, 1, 100, None),
            (100, 80, 30, 100, Some(80.0)),
            (100, 100, 0, 100, Some(100.0)),
            (100, 80, 20, 0, Some(80.0)),
        ] {
            let t = completed(serde_json::json!({"choices":[{"finish_reason":"stop"}],
                "usage":{"prompt_tokens":prompt,"prompt_tokens_details":{"cached_tokens":cached}},
                "timings":{"prompt_n":processed,"prompt_ms":ms}}));
            let p = t.info.metrics.prompt_processing.unwrap();
            assert_eq!(p.cache_hit_percent, expected_cache);
            assert!(p.tokens_per_second.is_none());
        }
    }
    #[test]
    fn partial_usage_and_timings_do_not_erase_prior_chunks() {
        let mut t = Tracker::new("chat", "fixture");
        t.value(&serde_json::json!({"usage":{"prompt_tokens":100,"prompt_tokens_details":{"cached_tokens":80}},
            "timings":{"prompt_ms":50}}));
        t.value(&serde_json::json!({"usage":{"prompt_tokens_details":{"cached_tokens":80}}}));
        t.value(&serde_json::json!({"usage":{"completion_tokens":2},"timings":{"predicted_per_second":25},
            "choices":[{"finish_reason":"stop"}]}));
        t.finish("error", false);
        assert_eq!(
            t.info.metrics.prompt_processing.unwrap().tokens_per_second,
            Some(400.0)
        );
        assert_eq!(t.info.metrics.usage.unwrap().prompt, Some(100));
    }
    #[test]
    fn anthropic_counts_include_cache_reads_and_creation_without_double_counting_deltas() {
        let mut t = Tracker::new("api", "fixture");
        for v in [
            serde_json::json!({"type":"message_start","message":{"type":"message","usage":
            {"input_tokens":10,"cache_read_input_tokens":80,"cache_creation_input_tokens":10}}}),
            serde_json::json!({"type":"message_delta","usage":{"output_tokens":2}}),
            serde_json::json!({"type":"message_delta","usage":{"output_tokens":3},"delta":{"stop_reason":"end_turn"}}),
        ] {
            t.value(&v);
        }
        t.finish("error", false);
        let u = t.info.metrics.usage.as_ref().unwrap();
        assert_eq!(u.prompt, Some(100));
        assert_eq!(u.total, Some(103));
        assert_eq!(u.cache_creation, Some(10));
        assert_eq!(
            t.info.metrics.prompt_processing.unwrap().cache_hit_percent,
            Some(80.0)
        );
    }
    #[test]
    fn cancelled_and_legacy_metrics_do_not_invent_new_rates() {
        let mut t = Tracker::new("chat", "fixture");
        t.value(&serde_json::json!({"usage":{"prompt_tokens":100,"prompt_tokens_details":{"cached_tokens":80}},
            "timings":{"prompt_ms":50}}));
        t.finish("cancelled", false);
        assert!(t
            .info
            .metrics
            .prompt_processing
            .as_ref()
            .unwrap()
            .tokens_per_second
            .is_none());
        let mut old = serde_json::to_value(&t.info.metrics).unwrap();
        old.as_object_mut().unwrap().remove("promptProcessing");
        let old: Metrics = serde_json::from_value(old).unwrap();
        assert!(old.prompt_processing.is_none());
    }
    #[test]
    fn split_utf8_crlf_reasoning_tools_and_usage_are_not_mixed() {
        let mut t = Tracker::new("chat", "test");
        let input=concat!("data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"考える\"}}]}\r\n\r\n", "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"lookup\",\"arguments\":\"{\"}}]}}]}\n\n", "data: {\"choices\":[{\"delta\":{\"content\":\"答え\",\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"}\"}}]},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":2},\"timings\":{\"predicted_per_second\":3.7}}\n\n");
        for b in input.as_bytes() {
            t.feed(&[*b]);
        }
        t.finish("error", false);
        assert_eq!(t.answer, "答え");
        assert_eq!(t.info.reasoning, "考える");
        assert_eq!(t.info.tools[0].arguments, "{}");
        assert_eq!(t.info.metrics.usage.unwrap().completion, Some(2));
        assert_eq!(t.info.metrics.timings.unwrap().tokens_per_second, Some(3.7));
        assert_eq!(t.info.metrics.status, "completed");
    }

    #[test]
    fn mixed_line_endings_and_multiline_data_work_at_every_chunk_width() {
        let stream = concat!(
            "\u{feff}: warmup\r\n\n",
            "event: completion\n",
            "data: {\"choices\":[\r",
            "data: {\"delta\":{\"content\":\"Answer 答え 回答\"}}]}\r\n\r",
            "data: {\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":3}}\n\r\n",
            "data:  [DONE]"
        );
        for width in 1..=stream.len() {
            let mut tracker = Tracker::new("chat", "fixture");
            for chunk in stream.as_bytes().chunks(width) {
                tracker.feed(chunk);
            }
            tracker.finish("error", false);
            assert_eq!(tracker.answer, "Answer 答え 回答", "chunk width {width}");
            assert_eq!(tracker.info.metrics.usage.unwrap().prompt, Some(7));
            assert_eq!(tracker.info.metrics.status, "completed");
        }
    }

    #[test]
    fn stream_terminator_preserves_completion_and_ignores_late_events() {
        for end in ["data: [DONE]\n\n", "data: {\"type\":\"message_stop\"}\n\n"] {
            let mut tracker = Tracker::new("api", "fixture");
            tracker.feed(b"data: {\"choices\":[{\"delta\":{\"content\":\"42\"}}]}\n\n");
            let tail = format!("{end}data: {{\"choices\":[{{\"delta\":{{\"content\":\"late\"}}}}]}}\n\n");
            tracker.feed(tail.as_bytes());
            tracker.transport_failed();
            tracker.finish("error", false);
            assert_eq!(tracker.answer, "42");
            assert_eq!(tracker.info.metrics.status, "completed");
        }
    }

    #[test]
    fn clean_eof_checks_a_trailing_event_before_publishing_completion() {
        let mut tracker = Tracker::new("chat", "fixture");
        tracker.feed(b"data: {\"choices\":[{\"finish_reason\":\"stop\"}]}\n\ndata: {\"choices\":[");
        assert_eq!(tracker.info.metrics.status, "running");
        tracker.finish_event_stream();
        assert_eq!(tracker.info.metrics.status, "error");
        tracker.finish("error", false);
        assert_eq!(tracker.info.metrics.status, "error");
    }

    #[test]
    fn an_oversized_event_is_discarded_until_the_next_boundary() {
        for oversized in [
            format!("data: \"{}\"", "x".repeat(TEXT_LIMIT)),
            format!(
                "data: \"{}\ndata: {}\"",
                "x".repeat(TEXT_LIMIT / 2),
                "x".repeat(TEXT_LIMIT / 2)
            ),
        ] {
            let stream = format!(
                "{oversized}\ndata: {{\"choices\":[{{\"delta\":{{\"content\":\"discarded\"}}}}]}}\n\n\
                data: {{\"choices\":[{{\"delta\":{{\"content\":\"kept\"}}}}]}}\n\n"
            );
            for width in [4096, stream.len()] {
                let mut tracker = Tracker::new("chat", "fixture");
                for chunk in stream.as_bytes().chunks(width) {
                    tracker.feed(chunk);
                }
                tracker.finish("error", false);
                assert_eq!(tracker.answer, "kept");
                assert!(tracker.info.truncated);
                assert_eq!(tracker.info.metrics.status, "error");
            }
        }
    }

    #[test]
    fn cancellation_discards_unframed_content_and_invalid_utf8_is_rejected() {
        let mut tracker = Tracker::new("chat", "fixture");
        tracker.feed(b"data: {\"choices\":[{\"delta\":{\"content\":\"pending\"}}]}\r");
        tracker.finish("cancelled", false);
        assert!(tracker.answer.is_empty());
        assert_eq!(tracker.info.metrics.status, "cancelled");

        let mut tracker = Tracker::new("api", "fixture");
        tracker.feed(b"data: {\"choices\":[{\"delta\":{\"content\":\"\xff\"}}]}\n\n");
        tracker.feed(b"data: [DONE]\n\n");
        tracker.finish("error", false);
        assert!(tracker.answer.is_empty());
        assert_eq!(tracker.info.metrics.status, "error");
    }
    #[test]
    fn cancelled_missing_and_error_results_never_invent_counts_or_speed() {
        let mut t = Tracker::new("chat", "test");
        t.feed(b": keep-alive\n\n");
        t.finish("cancelled", false);
        assert_eq!(t.info.metrics.status, "cancelled");
        assert!(t.info.metrics.usage.is_none());
        assert!(t.info.metrics.first_output_ms.is_none());
        assert!(t.info.metrics.timings.is_none());
        let mut t = Tracker::new("api", "test");
        t.feed(b"data: {\"error\":{\"message\":\"failed\"}}\n\n");
        t.finish("cancelled", false);
        assert_eq!(t.info.metrics.status, "error");
    }
    #[test]
    fn anthropic_stream_merges_usage_and_preserves_reasoning() {
        let mut t = Tracker::new("api", "test");
        for v in [
            serde_json::json!({"type":"message_start","message":{"type":"message","usage":{"input_tokens":10,"cache_read_input_tokens":3}}}),
            serde_json::json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"考える"}}),
            serde_json::json!({"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"4"}}),
            serde_json::json!({"type":"message_delta","usage":{"output_tokens":2},"delta":{"stop_reason":"end_turn"}}),
        ] {
            t.value(&v);
        }
        t.finish("error", false);
        assert_eq!(t.answer, "4");
        assert_eq!(t.info.reasoning, "考える");
        assert_eq!(t.info.metrics.status, "completed");
        let u = t.info.metrics.usage.unwrap();
        assert_eq!(u.prompt, Some(13));
        assert_eq!(u.completion, Some(2));
        assert_eq!(u.cached, Some(3));
        assert_eq!(u.total, Some(15));
    }
    #[test]
    fn nonstream_json_and_unicode_limits_work() {
        let mut t = Tracker::new("api", "test");
        t.feed_json(
            br#"{

"choices":[{"message":{"content":"answer"},"finish_reason":"stop"}],"usage":{"total_tokens":8}}"#,
        );
        t.finish("cancelled", true);
        assert_eq!(t.answer, "answer");
        assert_eq!(t.info.metrics.status, "completed");
        assert_eq!(t.info.metrics.usage.unwrap().total, Some(8));
        let mut out = String::new();
        assert!(append(&mut out, "日本語", 4));
        assert_eq!(out, "日");
    }
}

pub fn mark_interrupted(messages: &mut [crate::Message]) {
    for message in messages {
        if let Some(info) = message.inference.as_mut() {
            if info.metrics.status == "running" {
                info.metrics.status = "cancelled".into();
                info.metrics.elapsed_ms = None; // Final duration cannot be recovered after a crash.
            }
        }
    }
}
