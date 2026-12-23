//! Soliton ships the reading checkpoint and adapter. The selected interpreter owns the numerical runtime.
use std::path::{Path, PathBuf};
use tokio::process::Command;

pub(crate) const READER_HASH: &str = "eb515531df06d9057ecf097320843d99a2ba880165478ab7b8a9446d30656bb1";
pub(crate) const READER_BYTES: u64 = 476441;
pub(crate) const MODEL: &str = "photon-long-reading-fp16";
pub(crate) const CONTEXT_MODEL: &str = "photon-context-experimental";
const FILE_RECORD_PREFIX: &str = "studio-revisions-";
const REVISION_TEXT_LIMIT: usize = 2048;
const REVISION_LAYOUT_LIMIT: usize = 48 * 1024;
const REVISION_PDF_LIMIT: usize = 1024 * 1024;
const PDF_LAYOUT: &str = "[PHOTON PDF LAYOUT]\n";
const HTML_LAYOUT: &str = "[PHOTON HTML TABLE]\n";

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct PdfBox {
    page: u8,
    start_byte: usize,
    end_byte: usize,
    #[serde(rename = "box")]
    coordinates: [f64; 4],
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
struct RevisionPdf {
    data: String,
    boxes: Vec<PdfBox>,
}

impl RevisionPdf {
    fn checked(value: &serde_json::Value, text: &str) -> Option<Self> {
        use base64::Engine;
        let data = value["data"].as_str()?;
        if data.len() > REVISION_PDF_LIMIT.div_ceil(3) * 4
            || value["boxes"].as_array()?.len() > 2048
        {
            return None;
        }
        let original = base64::engine::general_purpose::STANDARD.decode(data).ok()?;
        if original.len() > REVISION_PDF_LIMIT || !original.starts_with(b"%PDF-") {
            return None;
        }
        let pdf: Self = serde_json::from_value(value.clone()).ok()?;
        if pdf.boxes.is_empty() {
            return None;
        }
        let mut end = 0;
        let mut page = 0;
        for region in &pdf.boxes {
            let [left, top, right, bottom] = region.coordinates;
            if !(1..=64).contains(&region.page) || region.page < page
                || region.start_byte < end || region.start_byte >= region.end_byte
                || text.get(region.start_byte..region.end_byte).is_none()
                || !(0.0 <= left && left < right && right <= 1.0
                    && 0.0 <= top && top < bottom && bottom <= 1.0)
            {
                return None;
            }
            end = region.end_byte;
            page = region.page;
        }
        Some(pdf)
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
struct RevisionFile {
    name: String,
    text: String,
    sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pdf: Option<RevisionPdf>,
}

#[derive(Default, serde::Serialize, serde::Deserialize)]
pub(crate) struct RevisionSet {
    id: String,
    files: [Option<RevisionFile>; 2],
}

fn hash_text(text: &str) -> String {
    use sha2::{Digest, Sha256};
    crate::omni_runtime::digest_hex(&Sha256::digest(text.as_bytes()))
}

impl RevisionSet {
    pub(crate) fn is_empty(&self) -> bool {
        self.files.iter().all(Option::is_none)
    }

    pub(crate) fn id(&self) -> Option<&str> {
        (!self.is_empty()).then_some(self.id.as_str())
    }

    pub(crate) fn size(&self) -> usize {
        self.files.iter().flatten().map(|file| {
            file.text.len() + file.name.len() + 64
                + file.pdf.as_ref().map_or(0, |pdf| pdf.data.len() + pdf.boxes.len() * 160)
        }).sum()
    }

    pub(crate) fn metadata(&self) -> serde_json::Value {
        serde_json::json!({
            "id": self.id(),
            "files": self.files.iter().map(|file| file.as_ref().map(|file| serde_json::json!({
                "name": file.name, "sha256": file.sha256,
            }))).collect::<Vec<_>>(),
        })
    }

    pub(crate) fn update(&mut self, request: &serde_json::Value) -> Result<bool, &'static str> {
        if request["action"] == "swapPhotonRevisions" {
            if self.files.iter().any(Option::is_none) {
                return Err("Attach both revisions before swapping them");
            }
            self.files.swap(0, 1);
        } else {
            let slot = match request["revision"].as_u64() {
                Some(1) => 0,
                Some(2) => 1,
                _ => return Err("Select the initial or current revision"),
            };
            let file = request.get("file").ok_or("Missing revision file")?;
            let replacement = if file.is_null() {
                None
            } else {
                let name = file["name"].as_str().filter(|name| {
                    !name.trim().is_empty() && name.len() <= 1024 && !name.chars().any(char::is_control)
                }).ok_or("Invalid revision filename")?;
                let text = file["text"].as_str().filter(|text| {
                    !text.trim().is_empty() && !text.contains('\0')
                }).ok_or("Choose a nonempty revision file")?;
                let suffix = name.rsplit_once('.').map(|(_, suffix)| suffix.to_ascii_lowercase());
                let pdf = match suffix.as_deref() {
                    Some("pdf") if text.starts_with(PDF_LAYOUT) && text.len() <= REVISION_LAYOUT_LIMIT => {
                        Some(RevisionPdf::checked(&file["pdf"], text).ok_or("Invalid original PDF or evidence positions")?)
                    }
                    Some("html" | "htm") if text.starts_with(HTML_LAYOUT) && text.len() <= REVISION_LAYOUT_LIMIT => None,
                    Some("pdf" | "html" | "htm") => return Err("Unsupported document layout"),
                    _ if text.len() <= REVISION_TEXT_LIMIT
                        && !text.starts_with(PDF_LAYOUT) && !text.starts_with(HTML_LAYOUT) => None,
                    _ => return Err("Choose UTF-8 text of at most 2,048 bytes per revision"),
                };
                Some(RevisionFile { name: name.into(), text: text.into(), sha256: hash_text(text), pdf })
            };
            if self.files[slot] == replacement {
                return Ok(false);
            }
            self.files[slot] = replacement;
        }
        self.id = format!("{FILE_RECORD_PREFIX}{}", uuid::Uuid::new_v4());
        Ok(true)
    }

    pub(crate) fn request(&self, question: &str, language: &str) -> Result<String, &'static str> {
        if self.files.iter().any(Option::is_none) {
            return Err("Attach both the initial and current revisions");
        }
        if question.trim().is_empty() || question.len() > 512 {
            return Err("Enter a question of at most 512 UTF-8 bytes");
        }
        let language = match language {
            "ja" | "zh" => language,
            _ => "en",
        };
        let sources = self.files.iter().flatten().enumerate().map(|(index, file)| serde_json::json!({
            "record": self.id, "revision": index + 1, "text": file.text,
        })).collect::<Vec<_>>();
        Ok(serde_json::json!({
            "record": self.id, "question": question, "language": language, "sources": sources,
        }).to_string())
    }

    pub(crate) fn open(&self, request: &serde_json::Value) -> Option<serde_json::Value> {
        let ranges = request["ranges"].as_array()?;
        if self.id().is_none() || !(1..=8).contains(&ranges.len()) {
            return None;
        }
        let ranges: Vec<EvidenceRange> = ranges.iter()
            .map(|range| serde_json::from_value(range.clone()).ok()).collect::<Option<_>>()?;
        let revision = ranges.first()?.revision;
        let file = self.files.get(revision.checked_sub(1)? as usize)?.as_ref()?;
        let digest = hash_text(&file.text);
        let mut end = if file.text.starts_with(HTML_LAYOUT) { HTML_LAYOUT.len() } else { 0 };
        let mut shown = 0;
        let mut pieces = Vec::with_capacity(ranges.len() * 2 + 1);
        for range in &ranges {
            if range.record != self.id || range.revision != revision || range.sha256 != digest
                || range.start_byte < end || range.start_byte >= range.end_byte
            {
                return None;
            }
            let before = file.text.get(end..range.start_byte)?;
            let matched = file.text.get(range.start_byte..range.end_byte)?;
            shown += matched.len();
            if shown > 1024 {
                return None;
            }
            pieces.push(serde_json::json!({"text": before, "match": false}));
            pieces.push(serde_json::json!({"text": matched, "match": true}));
            end = range.end_byte;
        }
        pieces.push(serde_json::json!({"text": &file.text[end..], "match": false}));
        let mut opened = serde_json::json!({"name": file.name, "revision": revision, "pieces": pieces});
        if let Some(pdf) = &file.pdf {
            let boxes: Vec<_> = pdf.boxes.iter().filter(|region| ranges.iter().any(|range| {
                region.start_byte < range.end_byte && range.start_byte < region.end_byte
            })).collect();
            if boxes.is_empty() {
                return None;
            }
            opened["pdf"] = serde_json::json!({"data": pdf.data, "boxes": boxes});
        }
        Some(opened)
    }
}

pub(crate) fn is_file_revision_request(content: &str) -> bool {
    if !content.contains(FILE_RECORD_PREFIX) {
        return false;
    }
    EvidenceInput::from_content(content)
        .is_some_and(|input| input.record.starts_with(FILE_RECORD_PREFIX))
}

pub(crate) fn file_revision_question(content: &str) -> Option<String> {
    #[derive(serde::Deserialize)]
    struct Title {
        record: String,
        question: String,
    }
    if !content.contains(FILE_RECORD_PREFIX) {
        return None;
    }
    let title: Title = serde_json::from_str(content).ok()?;
    title.record.starts_with(FILE_RECORD_PREFIX).then_some(title.question)
}

pub(crate) fn invalidate_file_evidence(messages: &mut [crate::Message], current: Option<&str>) {
    for message in messages {
        if let Some(inference) = &mut message.inference {
            inference.photon_evidence.retain(|evidence| {
                let record = evidence.range.record.as_str();
                !record.starts_with(FILE_RECORD_PREFIX) || Some(record) == current
            });
        }
    }
}

#[cfg(test)]
mod revision_tests {
    use super::*;
    use serde_json::json;

    fn upload(revision: u32, name: &str, text: &str) -> serde_json::Value {
        json!({"action":"photonRevisionFile","revision":revision,"file":{"name":name,"text":text}})
    }

    #[test]
    fn ordered_files_open_original_utf8_and_reject_an_old_source() {
        let mut set = RevisionSet::default();
        let first = "最初。\nRecord ID: 3217";
        let current = "現行。\nRecord ID: 6512\n";
        assert!(set.update(&upload(1, "first.txt", first)).unwrap());
        assert!(set.request("現在の番号を教えて。", "ja").is_err());
        assert!(set.update(&upload(2, "current.txt", current)).unwrap());
        let id = set.id().unwrap().to_owned();
        let content: serde_json::Value =
            serde_json::from_str(&set.request("現在の番号を教えて。", "ja").unwrap()).unwrap();
        assert_eq!(content["record"], id);
        assert_eq!(content["sources"][0]["text"], first);
        assert_eq!(content["sources"][1]["text"], current);
        assert_eq!(content["sources"][1]["revision"], 2);
        let old_range = json!({"ranges": [{
            "record":id,"revision":2,"sha256":hash_text(current),
            "startByte":"現行。\n".len(),"endByte":current.len()-1,
        }]});
        let opened = set.open(&old_range).unwrap();
        assert_eq!(opened["name"], "current.txt");
        assert_eq!(opened["pieces"], json!([
            {"text":"現行。\n","match":false},{"text":"Record ID: 6512","match":true},{"text":"\n","match":false}
        ]));
        assert!(set.update(&upload(2, "current.txt", "更新。\nRecord ID: 9001")).unwrap());
        assert!(set.open(&old_range).is_none());
        assert_ne!(set.id(), Some(id.as_str()));
        set.update(&json!({"action":"swapPhotonRevisions"})).unwrap();
        let content: serde_json::Value =
            serde_json::from_str(&set.request("Which identifier was originally assigned?", "en").unwrap()).unwrap();
        assert_eq!(content["sources"][1]["text"], first);
        assert_eq!(content["sources"][0]["text"], "更新。\nRecord ID: 9001");
    }

    #[test]
    fn pdf_original_uses_matched_pages_and_invalidates_on_byte_change() {
        use base64::Engine;

        let text = "[PHOTON PDF LAYOUT]\n[Page 2]\n年: 2024\n[Page 4]\n分母";
        let start = text.find("年: 2024").unwrap();
        let end = start + "年: 2024".len();
        let other = text.find("分母").unwrap();
        let upload = |tail: &str| {
            let data = base64::engine::general_purpose::STANDARD.encode(format!("%PDF-1.7\n{tail}"));
            json!({
                "action":"photonRevisionFile","revision":1,"file":{"name":"original.pdf","text":text,
                    "pdf":{"data":data,"boxes":[
                        {"page":2,"startByte":start,"endByte":end,"box":[0.1,0.2,0.6,0.3]},
                        {"page":4,"startByte":other,"endByte":text.len(),"box":[0.1,0.4,0.6,0.5]}
                    ]}
                }
            })
        };
        let mut set = RevisionSet::default();
        assert!(set.update(&upload("original")).unwrap());
        let request = json!({"ranges":[{
            "record":set.id(),"revision":1,"sha256":hash_text(text),"startByte":start,"endByte":end
        }]});
        let opened = set.open(&request).unwrap();
        assert_eq!(opened["pdf"]["boxes"].as_array().unwrap().len(), 1);
        assert_eq!(opened["pdf"]["boxes"][0]["page"], 2);
        assert!(set.update(&upload("same extracted text, different PDF")).unwrap());
        assert!(set.open(&request).is_none());
    }

    #[test]
    fn attached_revisions_follow_their_conversation() {
        let mut document = crate::Document::default();
        document.photon_revisions.update(&upload(1, "first.txt", "first")).unwrap();
        let conversation = document.conversations.active_id.clone();
        let selection = document.photon_revisions.id().unwrap().to_owned();
        crate::conversations::change(&mut document, "newConversation", "").unwrap();
        assert!(document.photon_revisions.is_empty());
        assert_ne!(document.conversations.active_id, conversation);
        crate::conversations::change(&mut document, "switchConversation", &conversation).unwrap();
        assert_eq!(document.photon_revisions.id(), Some(selection.as_str()));
        assert_eq!(document.photon_revisions.metadata()["files"][0]["name"], "first.txt");
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvidenceRange {
    record: String,
    revision: u32,
    sha256: String,
    start_byte: usize,
    end_byte: usize,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct EvidenceExcerpt {
    #[serde(flatten)]
    range: EvidenceRange,
    excerpt: String,
}

#[derive(serde::Deserialize)]
struct EvidenceSource {
    record: String,
    revision: u32,
    text: String,
}

#[derive(serde::Deserialize)]
pub(crate) struct EvidenceInput {
    record: String,
    sources: Vec<EvidenceSource>,
}

impl EvidenceInput {
    pub(crate) fn from_content(content: &str) -> Option<Self> {
        let mut input: Self = serde_json::from_str(content).ok()?;
        if input.sources.len() > 32 {
            return None;
        }
        input.sources.retain(|source| source.record == input.record);
        input.sources.sort_unstable_by_key(|source| source.revision);
        if input.sources.windows(2).any(|pair| pair[0].revision == pair[1].revision) {
            return None;
        }
        if input.sources.len() > 2 {
            let last = input.sources.pop()?;
            input.sources.truncate(1);
            input.sources.push(last);
        }
        Some(input)
    }

    pub(crate) fn verify(&self, raw: &serde_json::Value) -> Option<Vec<EvidenceExcerpt>> {
        let ranges = raw.as_array()?;
        if !(1..=8).contains(&ranges.len()) {
            return None;
        }
        let ranges: Vec<EvidenceRange> = ranges.iter()
            .map(|v| serde_json::from_value(v.clone()).ok()).collect::<Option<_>>()?;
        self.verify_ranges(ranges)
    }

    fn verify_ranges(&self, ranges: Vec<EvidenceRange>) -> Option<Vec<EvidenceExcerpt>> {
        if !(1..=8).contains(&ranges.len()) {
            return None;
        }
        let revision = ranges.first()?.revision;
        let source = self.sources.iter().find(|source| source.revision == revision)?;
        let digest = hash_text(&source.text);
        let (mut end, mut size) = (0, 0);
        let mut excerpts = Vec::with_capacity(ranges.len());
        for range in ranges {
            if range.record != self.record || range.revision != revision || range.sha256 != digest
                || range.start_byte < end || range.start_byte >= range.end_byte
            {
                return None;
            }
            let excerpt = source.text.get(range.start_byte..range.end_byte)?.to_owned();
            size += excerpt.len();
            if size > 1024 {
                return None;
            }
            end = range.end_byte;
            excerpts.push(EvidenceExcerpt { range, excerpt });
        }
        Some(excerpts)
    }
}

pub(crate) fn revalidate_transcript_evidence(messages: &mut [crate::Message]) {
    let mut last_user = None;
    for message in messages {
        if let Some(inference) = &mut message.inference {
            if !inference.photon_evidence.is_empty() {
                inference.photon_evidence = last_user.filter(|_| message.role == "assistant")
                    .and_then(EvidenceInput::from_content)
                    .and_then(|input| {
                        let ranges = std::mem::take(&mut inference.photon_evidence)
                            .into_iter().map(|evidence| evidence.range).collect();
                        input.verify_ranges(ranges)
                    })
                    .unwrap_or_default();
            }
        }
        last_user = (message.role == "user").then_some(message.content.as_str());
    }
}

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
        && ["context_worker.py", "context_photon.py", "context_passages.py", "context_tables.py", "context_semantic.py", "context_statistics.py", "context_annual.py", "context_public_layout.py", "temporal_terms.py", "record_ack.py",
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
