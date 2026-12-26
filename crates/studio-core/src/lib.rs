mod allocation_report;
mod backend_budget;
mod capabilities;
mod launch;
pub mod model_compatibility;
pub mod catalog;
pub mod conversations;
pub mod docking;
pub mod engine;
pub mod inference;
pub mod knowledge;
mod knowledge_planner;
pub mod layout;
pub mod local_model;
pub mod memory_usage;
pub mod metal_policy;
mod model_budget;
pub mod model_plan;
mod native_gguf;
pub mod native_runtime;
pub mod omni;
pub mod omni_realtime;
pub mod omni_runtime;
mod omni_ssd;
mod owned_process;
mod photon;
pub mod prefix_engine;
mod prefix_staging;
pub mod prefix_store;
/// Resolve upstream Terminal independently of the engine tree.
pub fn strata_terminal_root(root: &std::path::Path) -> PathBuf {
    let terminal = root.join("terminal");
    if terminal.join("serve/server.py").is_file() {
        terminal
    } else {
        root.to_path_buf()
    }
}

fn strata_data_root(root: &std::path::Path) -> PathBuf {
    let parent = root.parent().unwrap_or(root);
    let base = if parent.file_name().is_some_and(|name| name == "strata-runtimes")
        && root.join(".soliton-strata-runtime.json").is_file()
    {
        parent.parent().unwrap_or(parent)
    } else {
        parent
    };
    base.join("Strata-data")
}

pub fn strata_setup_path(root: &std::path::Path) -> PathBuf {
    if strata_terminal_root(root) != root {
        root.join("engine/metal/setup_mac.py")
    } else {
        root.join("metal/setup_mac.py")
    }
}

pub mod preparation;
mod roundtable;
mod routes;
mod token_budget;
use routes::{
    action::action,
    chat::{chat, chat_budget},
    media::{omni_capabilities, omni_count, omni_import, omni_realtime_audio, omni_realtime_route},
    proxy::{proxy, qualified_ack_constraint, RetryConstraint},
};
pub mod vllm_inspect;
use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::VecDeque,
    path::PathBuf,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};
use tokio::{
    io::{AsyncBufReadExt, BufReader},
    process::{Child, Command},
    sync::{Mutex, RwLock},
};
use tower_http::{cors::CorsLayer, services::ServeDir};

fn default_chat_font_size() -> u8 {
    13
}
fn default_workspace_mode() -> String {
    "inference".into()
}
fn default_theme() -> String {
    "dark".into()
}
fn valid_appearance(size: u8, theme: &str) -> bool {
    (12..=32).contains(&size) && matches!(theme, "light" | "dark")
}
const MODEL_SELECTION_CHANGED: &str = "The model selection changed. Check the selected model and start again.";
const PHOTON_MODEL_UNSUPPORTED: &str = "Select the bundled Photon reader or a local MLX chat model from the launch list.";
const ENGINE_START_CANCELLED: &str = "Engine startup cancelled";

fn check_launch_cancelled(stop: &tokio::sync::watch::Receiver<()>) -> Result<(), String> {
    if stop.has_changed().unwrap_or(true) {
        return Err(ENGINE_START_CANCELLED.into());
    }
    Ok(())
}
#[derive(Deserialize)]
struct LaunchSelection {
    engine: engine::Engine,
    model: String,
    mock: Option<bool>,
    #[serde(rename = "launchKey")]
    launch_key: Option<String>,
}

impl LaunchSelection {
    fn validate(&self, settings: &Settings) -> Result<(), String> {
        if self.engine != settings.engine || self.launch_key.as_ref().is_some_and(|key| key != &launch::key(settings)) {
            return Err(MODEL_SELECTION_CHANGED.into());
        }
        let configured = match self.engine {
            engine::Engine::Strata => {
                if self.mock != Some(settings.mock) { return Err(MODEL_SELECTION_CHANGED.into()); }
                settings.config.as_str()
            }
            engine::Engine::VllmApple => &settings.vllm.model,
            engine::Engine::MlxPrefix => &settings.prefix_cache.model,
            engine::Engine::Lfm3Omni => &settings.omni.model,
            engine::Engine::Photon => {
                if !matches!(self.model.as_str(), photon::MODEL | photon::CONTEXT_MODEL)
                    && !PathBuf::from(&self.model).is_absolute() {
                    return Err(PHOTON_MODEL_UNSUPPORTED.into());
                }
                photon::selected(settings)
            }
        };
        if self.model != configured { return Err(MODEL_SELECTION_CHANGED.into()); }
        if self.launch_key.is_some() && launch::prerequisite(settings).is_some() {
            return Err(MODEL_SELECTION_CHANGED.into());
        }
        Ok(())
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Settings {
    #[serde(default)]
    pub engine: engine::Engine,
    #[serde(default)]
    pub prefix_cache: prefix_engine::Settings,
    #[serde(default)]
    pub vllm: engine::VllmSettings,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mlx_ssd_previous_preference: Option<bool>,
    #[serde(default)]
    pub omni: omni_runtime::Settings,
    #[serde(default)]
    pub photon_python: String,
    #[serde(default)]
    pub photon_cpu: bool,
    #[serde(default)]
    pub photon_cpu_python: String,
    #[serde(default)]
    pub photon_model: String,
    #[serde(default)]
    pub photon_chat_directory: String,
    pub strata_root: String,
    pub python: String,
    pub config: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recent_strata_configs: Vec<String>,
    pub mock: bool,
    pub temperature: f64,
    pub max_tokens: u32,
    pub language: String,
    #[serde(default = "default_chat_font_size")]
    pub chat_font_size: u8,
    #[serde(default = "default_theme")]
    pub theme: String,
    #[serde(default)]
    pub model_directories: Vec<String>,
    #[serde(default)]
    pub metal_memory: metal_policy::MemorySettings,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            engine: engine::Engine::default(),
            prefix_cache: prefix_engine::Settings::default(),
            vllm: engine::VllmSettings::default(),
            mlx_ssd_previous_preference: None,
            omni: omni_runtime::Settings::default(),
            photon_python: String::new(),
            photon_cpu: false,
            photon_cpu_python: String::new(),
            photon_model: String::new(),
            photon_chat_directory: String::new(),
            strata_root: String::new(),
            python: "python3".into(),
            config: String::new(),
            recent_strata_configs: Vec::new(),
            mock: false,
            temperature: 0.7,
            max_tokens: 512,
            language: "ja".into(),
            chat_font_size: default_chat_font_size(),
            theme: default_theme(),
            model_directories: Vec::new(),
            metal_memory: metal_policy::MemorySettings::default(),
        }
    }
}

/// Rebase saved source paths after the Soliton checkout's Strata directory was renamed.
fn relocate_strata_source(settings: &mut Settings, root: &std::path::Path) {
    let Ok(root) = root.canonicalize() else { return };
    if root.file_name().is_none_or(|name| name != "Strata-apple")
        || !root.join("terminal/serve/server.py").is_file()
    {
        return;
    }
    let old_root = root.with_file_name("Strata");
    if old_root.exists() || std::path::Path::new(&settings.strata_root) != old_root {
        return;
    }
    settings.strata_root = root.to_string_lossy().into_owned();
    for path in [&mut settings.python, &mut settings.config]
        .into_iter()
        .chain(settings.recent_strata_configs.iter_mut())
    {
        let Ok(relative) = std::path::Path::new(path).strip_prefix(&old_root) else {
            continue;
        };
        let migrated = root.join(relative);
        if migrated.is_file() {
            *path = migrated.to_string_lossy().into_owned();
        }
    }
}
impl Settings {
    fn remember_strata_config(&mut self, config: &str) {
        if !config.is_empty() {
            self.recent_strata_configs.retain(|path| path != config);
            self.recent_strata_configs.insert(0, config.into());
            self.recent_strata_configs.truncate(8);
        }
    }
}
#[derive(Clone, Default, Serialize, Deserialize)]
pub struct Message {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<omni_runtime::Attachment>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inference: Option<inference::Inference>,
    pub role: String,
    pub content: String,
}
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Document {
    #[serde(default)]
    pub knowledge: knowledge::Workspace,
    #[serde(default, skip_serializing_if = "roundtable::Workspace::is_empty")]
    roundtable: roundtable::Workspace,
    #[serde(default = "default_workspace_mode")]
    pub workspace_mode: String,
    #[serde(default)]
    pub conversations: conversations::Library,
    #[serde(default, skip_serializing_if = "photon::RevisionSet::is_empty")]
    photon_revisions: photon::RevisionSet,
    pub messages: Vec<Message>,
    #[serde(skip, default = "uuid::Uuid::new_v4")]
    messages_revision: uuid::Uuid,
    pub detached: Vec<String>,
    #[serde(default)]
    pub generating: bool,
    #[serde(default)]
    pub layout: layout::Layout,
    #[serde(skip)]
    pub workspace_hosts: std::collections::BTreeMap<String, String>,
}
impl Document {
    fn messages_mut(&mut self) -> &mut Vec<Message> {
        self.messages_revision = uuid::Uuid::new_v4();
        &mut self.messages
    }
}
impl Default for Document {
    fn default() -> Self {
        Self {
            knowledge: knowledge::Workspace::default(),
            roundtable: roundtable::Workspace::default(),
            workspace_mode: default_workspace_mode(),
            conversations: conversations::Library::default(),
            photon_revisions: photon::RevisionSet::default(),
            messages: Vec::new(),
            messages_revision: uuid::Uuid::new_v4(),
            detached: Vec::new(),
            generating: false,
            layout: layout::Layout::default(),
            workspace_hosts: std::collections::BTreeMap::new(),
        }
    }
}
struct Startup {
    launch_preparation_ms: Option<f64>,
    artifact_verification_ms: Option<f64>,
    child_spawn_ms: Option<f64>,
    started: std::time::Instant,
    control_ms: Option<u64>,
    inference_ms: Option<u64>,
    counter_ms: Option<u64>,
    counter_preparation: Option<&'static str>,
}
impl Startup {
    fn new() -> Self {
        Self {
            launch_preparation_ms: None,
            artifact_verification_ms: None,
            child_spawn_ms: None,
            started: std::time::Instant::now(),
            control_ms: None,
            inference_ms: None,
            counter_ms: None,
            counter_preparation: None,
        }
    }
    /// Separate launcher wall durations; existing readiness clock remains unchanged.
    /// Preparation begins after prior-engine cleanup and includes command validation,
    /// port reservation and any dependency probe, not worker-side evidence verification.
    fn record_launch(
        &mut self,
        preparation_started: std::time::Instant,
        spawn_started: std::time::Instant,
        spawn_completed: std::time::Instant,
    ) {
        self.launch_preparation_ms = Some(
            spawn_started
                .duration_since(preparation_started)
                .as_secs_f64()
                * 1000.0,
        );
        self.child_spawn_ms =
            Some(spawn_completed.duration_since(spawn_started).as_secs_f64() * 1000.0);
    }
    fn observe_inkling_ready(&mut self) {
        if self.artifact_verification_ms.is_some() && self.inference_ms.is_none() {
            self.inference_ms = Some(self.started.elapsed().as_millis() as u64);
        }
    }

    fn snapshot(&self) -> Value {
        let model_loading = if self.artifact_verification_ms.is_some() {
            self.inference_ms
        } else {
            self.inference_ms
                .zip(self.control_ms)
                .map(|(ready, control)| ready.saturating_sub(control))
        };
        json!({"launchPreparationMs":self.launch_preparation_ms,"childSpawnMs":self.child_spawn_ms,
            "artifactVerificationMs":self.artifact_verification_ms,
            "controlReadyObservedMs":self.control_ms,"inferenceReadyObservedMs":self.inference_ms,
            "counterSpawnedMs":self.counter_ms,"counterPreparation":self.counter_preparation,
            "modelLoadingObservedMs":model_loading})
    }
}
struct Process {
    omni_ssd: Option<Arc<omni_ssd::Cache>>,
    metrics_session: Option<String>,
    allocation_report: Option<allocation_report::Session>,
    vllm_memory_binding: Option<engine::VllmSettings>,
    vllm_backend_port: Option<u16>,
    qualified_ack_constraint: Option<RetryConstraint>,
    backend_budget: Option<backend_budget::Sample>,
    backend_budget_request: Option<String>,
    child: Option<Child>,
    key: String,
    port: u16,
    memory: Option<Value>,
    group: Option<u32>,
    workers: Vec<owned_process::Identity>,
    startup: Option<Startup>,
}
impl Process {
    fn is_running(&mut self) -> bool {
        self.child
            .as_mut()
            .is_some_and(|child| matches!(child.try_wait(), Ok(None)))
    }
}

pub struct Studio {
    planner: Mutex<()>,
    knowledge_job: Mutex<Option<tokio::sync::watch::Sender<bool>>>,
    pub root: PathBuf,
    pub port: u16,
    omni_realtime_qualification: bool,
    omni_playback: omni_realtime::Playback,
    state_frames: tokio::sync::watch::Sender<Option<Arc<StateFrame>>>,
    state_stream_shutdown: tokio::sync::watch::Sender<bool>,
    pub token: String,
    pub settings: RwLock<Settings>,
    pub document: RwLock<Document>,
    pub docking_diagnostics: Mutex<docking::DragDiagnostics>,
    process: Mutex<Process>,
    logs: Arc<Mutex<VecDeque<String>>>,
    client: reqwest::Client,
    storage: Mutex<Option<PathBuf>>,
    memory_bytes: Option<u64>,
    memory_usage: Mutex<memory_usage::Monitor>,
    requests: Mutex<VecDeque<inference::Metrics>>,
    preparation: Mutex<preparation::Preparation>,
    lifecycle: Arc<Mutex<()>>,
    launching: Mutex<()>,
    stop_requested: tokio::sync::watch::Sender<()>,
    catalog: Mutex<Option<catalog::CachedScan>>,
    model_downloads: Option<PathBuf>,
    vllm_inspection: Mutex<Option<vllm_inspect::Cached>>,
    token_counter: Mutex<token_budget::Counter>,
    omni_assets: Mutex<()>,
    omni_counter_failed: std::sync::atomic::AtomicBool,
    prefix_counter_failed: std::sync::atomic::AtomicBool,
    active_requests: AtomicUsize,
}
impl Studio {
    pub fn new(root: PathBuf, port: u16) -> Self {
        let mut settings = Settings::default();
        settings.strata_root = root.to_string_lossy().into();
        if root.join(".venv/bin/python").exists() {
            settings.python = root.join(".venv/bin/python").to_string_lossy().into();
        } else if cfg!(target_os = "macos") {
            for candidate in ["/opt/homebrew/bin/python3", "/usr/local/bin/python3"] {
                if PathBuf::from(candidate).exists() {
                    settings.python = candidate.into();
                    break;
                }
            }
        }
        if let Ok(files) = std::fs::read_dir(&root) {
            let mut configs: Vec<_> = files
                .flatten()
                .map(|f| f.path())
                .filter(|p| {
                    p.file_name()
                        .is_some_and(|n| n.to_string_lossy().starts_with("strata-"))
                        && p.extension().is_some_and(|x| x == "json")
                })
                .collect();
            configs.sort();
            if let Some(p) = configs.first() {
                settings.config = p.to_string_lossy().into();
            }
        }
        let vllm_root = root.parent().unwrap_or(&root).join("vLLM-apple");
        settings.vllm.root = vllm_root.to_string_lossy().into();
        for env in [".venv", ".venv-vllm-metal-031"] {
            let python = vllm_root.join(env).join("bin/python");
            if python.is_file() {
                settings.vllm.python = python.to_string_lossy().into();
                break;
            }
        }
        Self {
            root,
            port,
            omni_realtime_qualification: false,
            omni_playback: Default::default(),
            state_frames: tokio::sync::watch::channel(None).0,
            state_stream_shutdown: tokio::sync::watch::channel(false).0,
            token: uuid::Uuid::new_v4().to_string(),
            settings: RwLock::new(settings),
            document: RwLock::new(Document::default()),
            docking_diagnostics: Mutex::new(docking::DragDiagnostics::default()),
            process: Mutex::new(Process {
                metrics_session: None,
                omni_ssd: None,
                allocation_report: None,
                vllm_memory_binding: None,
                vllm_backend_port: None,
                qualified_ack_constraint: None,
                backend_budget: None,
                backend_budget_request: None,
                child: None,
                key: String::new(),
                port: 0,
                memory: None,
                group: None,
                workers: Vec::new(),
                startup: None,
            }),
            logs: Arc::new(Mutex::new(VecDeque::new())),
            knowledge_job: Mutex::new(None),
            planner: Mutex::new(()),
            client: reqwest::Client::new(),
            storage: Mutex::new(None),
            preparation: Mutex::new(preparation::Preparation::default()),
            lifecycle: Arc::new(Mutex::new(())),
            launching: Mutex::new(()),
            stop_requested: tokio::sync::watch::channel(()).0,
            catalog: Mutex::new(None),
            model_downloads: None,
            vllm_inspection: Mutex::new(None),
            token_counter: Mutex::new(token_budget::Counter::default()),
            omni_assets: Mutex::new(()),
            omni_counter_failed: std::sync::atomic::AtomicBool::new(false),
            prefix_counter_failed: std::sync::atomic::AtomicBool::new(false),
            active_requests: AtomicUsize::new(0),
            memory_usage: Mutex::new(memory_usage::Monitor::default()),
            requests: Mutex::new(VecDeque::new()),
            memory_bytes: if cfg!(target_os = "macos") {
                std::process::Command::new("/usr/sbin/sysctl")
                    .args(["-n", "hw.memsize"])
                    .output()
                    .ok()
                    .filter(|o| o.status.success())
                    .and_then(|o| String::from_utf8(o.stdout).ok())
                    .and_then(|s| s.trim().parse::<u64>().ok())
            } else {
                None
            },
        }
    }
    /// Enable the media-qualified candidate on an isolated loopback test server.
    pub fn with_omni_realtime_qualification(mut self) -> Self {
        assert_ne!(self.port, 8080);
        self.omni_realtime_qualification = true;
        self
    }

    pub fn with_model_downloads(mut self, path: PathBuf) -> Self {
        self.model_downloads = Some(path);
        self
    }

    pub async fn refresh_model_catalog(&self) {
        *self.catalog.lock().await = None;
    }

    pub fn with_storage(mut self, path: PathBuf) -> Self {
        if let Ok(bytes) = std::fs::read(&path) {
            if let Ok(value) = serde_json::from_slice::<Value>(&bytes) {
                if let Ok(settings) = serde_json::from_value::<Settings>(value["settings"].clone())
                {
                    let mut settings = settings;
                    if settings.vllm.root.is_empty() {
                        settings.vllm = self.settings.get_mut().vllm.clone();
                    }
                    relocate_strata_source(&mut settings, &self.root);
                    *self.settings.get_mut() = settings;
                }
                if let Ok(mut doc) = serde_json::from_value::<Document>(value["document"].clone()) {
                    doc.knowledge.restore();
                    if !["inference", "knowledge", "roundtable"].contains(&doc.workspace_mode.as_str()) {
                        doc.workspace_mode = default_workspace_mode();
                    }
                    if doc.layout.validate().is_err() {
                        doc.layout = layout::Layout::default();
                    }
                    inference::mark_interrupted(&mut doc.messages);
                    doc.conversations.restore_runtime();
                    doc.generating = false;
                    doc.detached.clear(); // Native windows do not survive a process restart.
                    *self.document.get_mut() = doc;
                }
            }
        }
        *self.storage.get_mut() = Some(path);
        self
    }
    /// Read the previous product's state once, then save only under the new identity.
    pub fn with_legacy_storage(mut self, path: PathBuf, legacy: PathBuf) -> Self {
        let source = if path.exists() { path.clone() } else { legacy };
        self = self.with_storage(source);
        *self.storage.get_mut() = Some(path);
        self
    }
    pub async fn persist(&self) -> Result<(), String> {
        let storage = self.storage.lock().await;
        let Some(path) = storage.as_deref() else {
            return Ok(());
        };
        let data = {
            let settings = self.settings.read().await;
            let document = self.document.read().await;
            Self::state_bytes(&settings, &document)?
        };
        Self::write_state(path, data).await
    }
    fn state_bytes(settings: &Settings, document: &Document) -> Result<Vec<u8>, String> {
        serde_json::to_vec(&json!({"settings":settings,"document":document}))
            .map_err(|e| e.to_string())
    }
    async fn write_state(path: &std::path::Path, data: Vec<u8>) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            tokio::fs::create_dir_all(parent)
                .await
                .map_err(|e| e.to_string())?;
        }
        let tmp = path.with_extension("tmp");
        #[cfg(unix)]
        let mut file = tokio::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp)
            .await
            .map_err(|e| e.to_string())?;
        #[cfg(not(unix))]
        let mut file = tokio::fs::File::create(&tmp)
            .await
            .map_err(|e| e.to_string())?;
        use tokio::io::AsyncWriteExt;
        file.write_all(&data).await.map_err(|e| e.to_string())?;
        file.flush().await.map_err(|e| e.to_string())?;
        drop(file);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            tokio::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600))
                .await
                .map_err(|e| e.to_string())?;
        }
        tokio::fs::rename(tmp, path)
            .await
            .map_err(|e| e.to_string())?;
        Ok(())
    }
    pub async fn stop(&self) -> Result<(), String> {
        self.stop_requested.send_replace(());
        let _lifecycle = self.lifecycle.lock().await;
        self.stop_inner().await
    }
    async fn stop_inner(&self) -> Result<(), String> {
        self.token_counter.lock().await.stop().await?;
        let mut p = self.process.lock().await;
        p.allocation_report = None;
        p.vllm_memory_binding = None;
        p.qualified_ack_constraint = None;
        p.vllm_backend_port = None;
        p.backend_budget = None;
        p.backend_budget_request = None;
        if let Some(id) = p.child.as_ref().and_then(|c| c.id()) {
            let captured = owned_process::capture(id)?;
            p.workers.retain(|worker| worker.alive());
            for worker in captured {
                if !p.workers.contains(&worker) {
                    p.workers.push(worker);
                }
            }
        }
        if let Some(mut c) = p.child.take() {
            if p.memory.is_some() {
                self.memory_usage
                    .lock()
                    .await
                    .refresh(self.memory_bytes, None);
            }
            let group = p.group;
            #[cfg(unix)]
            if let Some(id) = group {
                unsafe {
                    libc::kill(-(id as i32), libc::SIGTERM);
                }
            }
            if tokio::time::timeout(Duration::from_secs(8), c.wait())
                .await
                .is_err()
            {
                let _ = c.start_kill();
                let _ = c.wait().await;
            }
            #[cfg(unix)]
            if let Some(id) = group {
                // Native workers may survive their Python parent. Reap the owned group
                // before another engine is allowed to allocate model memory.
                unsafe {
                    libc::kill(-(id as i32), libc::SIGKILL);
                }
                for _ in 0..100 {
                    if unsafe { libc::kill(-(id as i32), 0) } == -1 {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
                if unsafe { libc::kill(-(id as i32), 0) } == 0 {
                    p.child = Some(c);
                    return Err(
                        "Engine workers have not exited; retry stop before switching".into(),
                    );
                }
            }
            for worker in &p.workers {
                worker.kill();
            }
            for _ in 0..100 {
                if !p.workers.iter().any(|worker| worker.alive()) {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            if p.workers.iter().any(|worker| worker.alive()) {
                p.child = Some(c);
                return Err(
                    "Native engine workers have not exited; retry stop before switching".into(),
                );
            }
            p.workers.clear();
            p.group = None;
            push_log(&self.logs, "[studio] Process stopped".into()).await;
        }
        p.omni_ssd = None;
        Ok(())
    }
    pub async fn switch_engine(&self, target: engine::Engine) -> Result<(), String> {
        self.select_engine(target, false).await.map_err(|err| match err {
            engine::SwitchError::Configuration(message) | engine::SwitchError::Qualification(message) => message,
        })
    }

    async fn select_engine(
        &self,
        target: engine::Engine,
        migrate_mlx_ssd: bool,
    ) -> Result<(), engine::SwitchError> {
        let _lifecycle = self.lifecycle.lock().await;
        if self.preparation.lock().await.busy()
            || self.document.read().await.generating
            || self.active_requests.load(Ordering::SeqCst) != 0
        {
            return Err(engine::SwitchError::Configuration("Wait for active requests and model preparation to finish".into()));
        }
        let current = self.settings.read().await.clone();
        if migrate_mlx_ssd && current.engine != engine::Engine::MlxPrefix {
            return Err(engine::SwitchError::Configuration("Select the 512-token MLX SSD engine before switching profiles".into()));
        }
        if current.engine == target {
            return Ok(());
        }
        let mut persistence = current.vllm.ssd_persistence;
        let mut previous_preference = current.mlx_ssd_previous_preference;
        if migrate_mlx_ssd {
            let mut candidate = current.vllm.clone();
            candidate.ssd_persistence = true;
            let inspection = vllm_inspect::inspect_profile(&candidate).await?;
            if inspection.status != "verified" {
                return Err(engine::SwitchError::Qualification(inspection.reason));
            }
            previous_preference = Some(persistence);
            persistence = true;
        } else if target == engine::Engine::MlxPrefix {
            if let Some(previous) = previous_preference.take() {
                persistence = previous;
            }
        }
        self.stop_inner().await?;
        {
            let mut settings = self.settings.write().await;
            settings.engine = target;
            settings.vllm.ssd_persistence = persistence;
            settings.mlx_ssd_previous_preference = previous_preference;
        }
        if let Err(error) = self.persist().await {
            let mut settings = self.settings.write().await;
            settings.engine = current.engine;
            settings.vllm.ssd_persistence = current.vllm.ssd_persistence;
            settings.mlx_ssd_previous_preference = current.mlx_ssd_previous_preference;
            return Err(error.into());
        }
        push_log(
            &self.logs,
            format!("[soliton] Selected {} (stopped)", target.label()),
        )
        .await;
        Ok(())
    }
    async fn check_omni(
        &self,
        port: u16,
        key: &str,
        body: &Value,
        context: u32,
    ) -> Result<u64, omni_runtime::AdmissionError> {
        self.omni_token_count(port, key, body, Some(context)).await
    }

    async fn omni_token_count(
        &self,
        port: u16,
        key: &str,
        body: &Value,
        context: Option<u32>,
    ) -> Result<u64, omni_runtime::AdmissionError> {
        if self.omni_counter_failed.load(Ordering::SeqCst) {
            return Err(omni_runtime::AdmissionError::Counter(
                "Omni processor counting failed; stop and restart the engine",
            ));
        }
        let result = match context {
            Some(context) => omni_runtime::check(&self.client, port, key, body, context).await,
            None => omni_runtime::count_chat(&self.client, port, key, body).await,
        };
        if matches!(result, Err(omni_runtime::AdmissionError::Counter(_))) {
            self.omni_counter_failed.store(true, Ordering::SeqCst);
        }
        result
    }
    async fn check_prefix(&self, port: u16, key: &str, body: &Value) -> Result<(), Response> {
        match self.count_prefix(port, key, body).await? {
            Some(_) => Ok(()),
            None => Err(context_length_error(
                "Prompt plus output exceeds the qualified 512-token context",
            )),
        }
    }

    async fn count_prefix(
        &self,
        port: u16,
        key: &str,
        body: &Value,
    ) -> Result<Option<u64>, Response> {
        if let Err(message) = prefix_engine::validate_body(body) {
            return Err(error(StatusCode::UNPROCESSABLE_ENTITY, message));
        }
        if self.prefix_counter_failed.load(Ordering::SeqCst) {
            return Err(tokenization_unavailable(
                "MLX SSD token admission failed; restart the engine",
            ));
        }
        let identity = self
            .process
            .lock()
            .await
            .memory
            .as_ref()
            .and_then(|m| m["prefixIdentity"].as_str())
            .map(str::to_string);
        let reply = self
            .client
            .post(format!("http://127.0.0.1:{port}/tokenize"))
            .bearer_auth(key)
            .timeout(Duration::from_secs(15))
            .json(body)
            .send()
            .await;
        if let Ok(response) = reply {
            if response.status() == StatusCode::UNPROCESSABLE_ENTITY {
                return Ok(None);
            }
            if response.status().is_success() {
                if let Ok((value, _)) = backend_budget::bounded_json(response, 64 * 1024).await {
                    if value["identity"].as_str() == identity.as_deref()
                        && identity.is_some()
                        && value["context"] == 512
                    {
                        if let Some(count) = value["count"].as_u64().filter(|&n| {
                            n >= 2
                                && n.checked_add(body["max_tokens"].as_u64().unwrap_or(129))
                                    .is_some_and(|total| total <= 512)
                        }) {
                            return Ok(Some(count));
                        }
                    }
                }
            }
        }
        self.prefix_counter_failed.store(true, Ordering::SeqCst);
        Err(tokenization_unavailable(
            "MLX SSD token admission failed; restart the engine",
        ))
    }
    pub async fn start(&self) -> Result<(), String> {
        self.start_selected(None).await
    }
    async fn start_selected(&self, selection: Option<LaunchSelection>) -> Result<(), String> {
        let stop_requested = self.stop_requested.subscribe();
        if self.knowledge_job.lock().await.is_some() {
            return Err(
                "Finish or cancel the knowledge experiment before starting inference".into(),
            );
        }
        let _lifecycle = self.lifecycle.lock().await;
        if let Some(selection) = selection {
            selection.validate(&*self.settings.read().await)?;
        }
        self.start_inner(stop_requested).await
    }
    async fn start_inner(&self, mut stop_requested: tokio::sync::watch::Receiver<()>) -> Result<(), String> {
        if self.knowledge_job.lock().await.is_some() {
            return Err("A knowledge experiment is running".into());
        }
        if self.preparation.lock().await.busy() {
            return Err("Wait for model preparation to finish".into());
        }
        {
            let mut p = self.process.lock().await;
            if let Some(c) = p.child.as_mut() {
                if c.try_wait().map_err(|e| e.to_string())?.is_none() {
                    return Err("Engine is already running".into());
                }
            }
        }
        let _launching = self.launching.lock().await;
        self.stop_inner().await?;
        check_launch_cancelled(&stop_requested)?;
        let preparation_started = std::time::Instant::now();
        let mut p = self.process.lock().await;
        let s = self.settings.read().await.clone();
        p.startup = None;
        // Public correlation ID; never expose the private worker authorization key.
        p.metrics_session = Some(uuid::Uuid::new_v4().to_string());
        if s.engine == engine::Engine::MlxPrefix {
            let reserve = std::net::TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
            let port = reserve.local_addr().map_err(|e| e.to_string())?.port();
            let key = uuid::Uuid::new_v4().to_string();
            drop(p);
            let (mut cmd, identity) = s.prefix_cache
                .command_cancellable(port, &key, Some(&mut stop_requested)).await?;
            let mut p = self.process.lock().await;
            check_launch_cancelled(&stop_requested)?;
            cmd.kill_on_drop(true)
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped());
            #[cfg(unix)]
            cmd.process_group(0);
            drop(reserve);
            let spawn_started = std::time::Instant::now();
            let mut child = cmd
                .spawn()
                .map_err(|e| format!("Cannot launch MLX SSD: {e}"))?;
            let spawn_completed = std::time::Instant::now();
            if let Some(out) = child.stdout.take() {
                pump(out, self.logs.clone());
            }
            if let Some(out) = child.stderr.take() {
                pump(out, self.logs.clone());
            }
            let mut startup = Startup::new();
            startup.record_launch(preparation_started, spawn_started, spawn_completed);
            p.startup = Some(startup);
            p.group = child.id();
            p.child = Some(child);
            p.port = port;
            p.key = key;
            p.memory = Some(json!({"engine":"mlxPrefix","prefixIdentity":identity,"context":512}));
            self.prefix_counter_failed.store(false, Ordering::SeqCst);
            push_log(
                &self.logs,
                "[soliton] Starting qualified exclusive MLX SSD runtime".into(),
            )
            .await;
            return Ok(());
        }
        if s.engine == engine::Engine::Lfm3Omni {
            let reserve = std::net::TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
            let port = reserve.local_addr().map_err(|e| e.to_string())?.port();
            let key = uuid::Uuid::new_v4().to_string();
            let config = s.omni.clone();
            let command_key = key.clone();
            drop(p);
            let stop = stop_requested.clone();
            let mut cmd = tokio::task::spawn_blocking(move || {
                config.command_cancellable(port, &command_key, || check_launch_cancelled(&stop))
            })
            .await
            .map_err(|e| e.to_string())??;
            let mut p = self.process.lock().await;
            check_launch_cancelled(&stop_requested)?;
            #[cfg(target_os = "macos")]
            let cache = std::env::var_os("SOLITON_OMNI_SSD_DIR")
                .map(|root| omni_ssd::Cache::configure(&mut cmd, std::path::Path::new(&root), &key))
                .transpose()?
                .map(Arc::new);
            #[cfg(not(target_os = "macos"))]
            let cache = None;
            cmd.kill_on_drop(true)
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped());
            #[cfg(unix)]
            cmd.process_group(0);
            drop(reserve);
            let spawn_started = std::time::Instant::now();
            let mut child = cmd
                .spawn()
                .map_err(|e| format!("Cannot launch Omni: {e}"))?;
            let spawn_completed = std::time::Instant::now();
            let report = allocation_report::Session::omni(
                &s.omni,
                child.id().ok_or("Missing Omni process ID")?,
            );
            if let Some(out) = child.stdout.take() {
                pump(out, self.logs.clone());
            }
            if let Some(out) = child.stderr.take() {
                pump_allocations(out, self.logs.clone(), report.collector.clone());
            }
            p.allocation_report = Some(report);
            let mut startup = Startup::new();
            startup.record_launch(preparation_started, spawn_started, spawn_completed);
            p.startup = Some(startup);
            p.group = child.id();
            p.omni_ssd = cache;
            p.child = Some(child);
            p.port = port;
            p.key = key;
            p.memory = Some(json!({"engine":"lfm3Omni"}));
            self.omni_counter_failed.store(false, Ordering::SeqCst);
            push_log(
                &self.logs,
                "[soliton] Starting exclusive LFM3-Omni runtime".into(),
            )
            .await;
            return Ok(());
        }
        if matches!(s.engine, engine::Engine::VllmApple | engine::Engine::Photon) {
            let reserve = std::net::TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
            let backend_reserve = (s.engine == engine::Engine::VllmApple)
                .then(|| std::net::TcpListener::bind("127.0.0.1:0")).transpose().map_err(|e| e.to_string())?;
            let port = reserve.local_addr().map_err(|e| e.to_string())?.port();
            let backend_port = backend_reserve.as_ref().map(|listener| listener.local_addr())
                .transpose().map_err(|e| e.to_string())?.map(|addr| addr.port());
            let key = uuid::Uuid::new_v4().to_string();
            let mut cmd = if let Some(backend_port) = backend_port {
                s.vllm.command(port, backend_port, &key)?
            } else {
                photon::command(&s, port, &key, &s.language)?
            };
            cmd.kill_on_drop(true)
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped());
            #[cfg(unix)]
            cmd.process_group(0);
            drop(reserve);
            drop(backend_reserve);
            let spawn_started = std::time::Instant::now();
            let mut child = cmd
                .spawn()
                .map_err(|e| format!("Cannot launch {}: {e}", s.engine.label()))?;
            let spawn_completed = std::time::Instant::now();
            if let Some(out) = child.stdout.take() {
                pump(out, self.logs.clone());
            }
            if let Some(out) = child.stderr.take() {
                pump(out, self.logs.clone());
            }
            if s.engine == engine::Engine::Photon {
                // Keep the unverified worker private while reporting startup to all windows.
                drop(p);
                let ready = tokio::select! {
                    biased;
                    _ = stop_requested.changed() => Err(ENGINE_START_CANCELLED.into()),
                    result = photon::wait_ready(&self.client, &mut child, port, &key, &s) => result,
                };
                if let Err(error) = ready {
                    #[cfg(unix)]
                    if let Some(group) = child.id() {
                        unsafe { libc::kill(-(group as i32), libc::SIGKILL) };
                    }
                    let _ = child.kill().await;
                    push_log(&self.logs, error.clone()).await;
                    return Err(error);
                }
                p = self.process.lock().await;
            }
            let mut startup = Startup::new();
            startup.record_launch(preparation_started, spawn_started, spawn_completed);
            p.startup = Some(startup);
            p.group = child.id();
            p.child = Some(child);
            p.port = port;
            p.key = key;
            p.memory = Some(json!({"engine":s.engine}));
            if let Some(backend_port) = backend_port {
                p.vllm_memory_binding = Some(s.vllm.clone());
                p.qualified_ack_constraint = qualified_ack_constraint(&s.vllm);
                p.vllm_backend_port = Some(backend_port);
            }
            push_log(
                &self.logs,
                format!(
                    "[soliton] Starting {} on private port {port}",
                    s.engine.label()
                ),
            )
            .await;
            return Ok(());
        }
        let root = PathBuf::from(&s.strata_root);
        let config_path = std::path::Path::new(&s.config);
        let configured = if s.mock {
            None
        } else {
            if !config_path.is_file() {
                return Err(
                    "Select an existing strata-*.json config produced by Strata setup".into(),
                );
            }
            Some(preparation::read_config(config_path)?)
        };
        let native = configured.as_ref().and_then(|(_, config)| {
            native_gguf::Profile::from_backend(config["backend"].as_str().unwrap_or_default())
        });
        let terminal_root = native.is_none().then(|| strata_terminal_root(&root));
        if terminal_root.as_ref().is_some_and(|root| !root.join("serve/server.py").is_file()) {
            return Err("Strata server entry point not found; set STRATA_ROOT".into());
        }
        if let Some((config_bytes, config)) = configured {
            let info = preparation::inspect_config_value(config_path, &root, &config);
            if !info.valid {
                return Err(info.error.unwrap_or("Invalid Strata engine config".into()));
            }
            if !info.engine_exists {
                return Err("Configured engine executable was not found".into());
            }
            if !info.tokenizer_exists {
                return Err(if native.is_some() {
                    "Configured GGUF model or projector was not found"
                } else {
                    "Configured tokenizer/vocab.json was not found"
                }.into());
            }
            if native.is_none() && cfg!(all(target_os = "macos", target_arch = "aarch64")) {
                if let Some(profile) = metal_policy::apply_with_settings(
                    config_path,
                    self.memory_bytes,
                    &s.metal_memory,
                )? {
                    push_log(
                        &self.logs,
                        format!(
                            "[studio] Metal memory settings: context {}, prompt chunk {}",
                            profile.context, profile.prompt_chunk
                        ),
                    )
                    .await;
                }
            }
            if native.is_some() || config["backend"] == native_gguf::GEMMA3_BACKEND {
                let executable = config["exe"]
                    .as_str()
                    .ok_or("Missing GGUF runtime executable")?;
                let model = config["model"].as_str().unwrap_or_default();
                let artifacts = native.map(|profile| profile.artifacts(&config)).transpose()?;
                let projector = artifacts.as_ref().and_then(|paths| paths.projector);
                let context = if native.is_some() { native_gguf::CONTEXT } else { native_gguf::GEMMA3_CONTEXT };
                let context_arg = context.to_string();
                let mut artifact_verification_ms = None;
                let mut runtime_release = None;
                let runtime_dir = if let Some((profile, artifacts)) = native.zip(artifacts.as_ref()) {
                    if self.memory_bytes.unwrap_or(0) < native_gguf::MIN_MEMORY_BYTES {
                        return Err(format!("{} experimental profile requires at least 32 GiB", profile.name()));
                    }
                    let verification_started = std::time::Instant::now();
                    drop(p);
                    let (directory, release) = native_gguf::verify(profile, artifacts, stop_requested.clone()).await?;
                    p = self.process.lock().await;
                    check_launch_cancelled(&stop_requested)?;
                    runtime_release = Some(release);
                    artifact_verification_ms =
                        Some(verification_started.elapsed().as_secs_f64() * 1000.0);
                    Some(directory)
                } else {
                    None
                };
                let reserve =
                    std::net::TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
                let port = reserve.local_addr().map_err(|e| e.to_string())?.port();
                let key = uuid::Uuid::new_v4().to_string();
                let mut args: Vec<&str> = if let Some(profile) = native {
                    vec![
                        "--model",
                        model,
                        "--ctx-size",
                        &context_arg,
                        "--parallel",
                        "1",
                        "--n-gpu-layers",
                        "99",
                        "--jinja",
                        "--no-context-shift",
                        "--alias",
                        profile.alias(),
                    ]
                } else {
                    config["args"]
                        .as_array()
                        .ok_or("Missing Gemma arguments")?
                        .iter()
                        .map(|v| v.as_str().ok_or("Invalid Gemma argument"))
                        .collect::<Result<_, _>>()?
                };
                if let Some(path) = projector {
                    args.extend(["--mmproj", path]);
                }
                let strata_text_context = if native.is_none() {
                    native_gguf::gemma3_text_context(&args, model)
                } else {
                    None
                };
                // Rebuild recurrent state from request-owned history until state reuse is qualified.
                if native == Some(native_gguf::Profile::Rwkv7) {
                    args.extend([
                        "--no-cache-prompt", "--cache-ram", "0", "--no-slots",
                        "--chat-template", include_str!("rwkv7-chat.jinja"),
                    ]);
                }
                let executable = runtime_dir.as_ref().map_or_else(
                    || PathBuf::from(executable),
                    |directory| directory.join("llama-server"),
                );
                let mut cmd = Command::new(executable);
                if native.is_some() {
                    for (name, _) in std::env::vars_os() {
                        if ["LLAMA_", "DYLD_", "GGML_"]
                            .iter()
                            .any(|prefix| name.to_string_lossy().starts_with(prefix))
                        {
                            cmd.env_remove(name);
                        }
                    }
                }
                cmd.current_dir(runtime_dir.as_deref().unwrap_or(&root))
                    .args(&args)
                    .args(["--host", "127.0.0.1", "--port", &port.to_string()])
                    .env("LLAMA_API_KEY", &key)
                    .kill_on_drop(true)
                    .stdout(std::process::Stdio::piped())
                    .stderr(std::process::Stdio::piped());
                // Level 4 exposes the native allocation summaries; keep explicit user logging choices.
                if std::env::var_os("LLAMA_ARG_LOG_VERBOSITY").is_none()
                    && !args.iter().any(|a| {
                        [
                            "-lv",
                            "--verbosity",
                            "--log-verbosity",
                            "--log-disable",
                            "--log-verbose",
                            "-v",
                        ]
                        .iter()
                        .any(|flag| *a == *flag || a.starts_with(&format!("{flag}=")))
                    })
                {
                    cmd.args(["--verbosity", "4"]);
                }
                #[cfg(unix)]
                cmd.process_group(0);
                drop(reserve);
                let spawn_started = std::time::Instant::now();
                let mut child = cmd
                    .spawn()
                    .map_err(|e| format!("Cannot launch GGUF Metal backend: {e}"))?;
                let spawn_completed = std::time::Instant::now();
                let mut startup = Startup::new();
                startup.record_launch(preparation_started, spawn_started, spawn_completed);
                startup.artifact_verification_ms = artifact_verification_ms;
                p.startup = Some(startup);
                let report = allocation_report::Session::new(
                    &s.config,
                    native.is_none().then_some(s.strata_root.as_str()),
                    &config_bytes,
                    child.id().ok_or("Missing GGUF process ID")?,
                );
                if let Some(out) = child.stdout.take() {
                    pump(out, self.logs.clone());
                }
                if let Some(out) = child.stderr.take() {
                    pump_allocations(out, self.logs.clone(), report.collector.clone());
                }
                p.allocation_report = Some(report);
                p.port = port;
                p.key = key;
                p.group = child.id();
                p.child = Some(child);
                p.memory = Some(
                    json!({"engine":config["backend"],"context":context,"inklingVision":projector.is_some(),"runtimeRelease":runtime_release,"strataTextContext":strata_text_context}),
                );
                push_log(
                    &self.logs,
                    format!(
                        "[soliton] Starting {} / llama.cpp Metal (text)",
                        config["backend"].as_str().unwrap_or_default()
                    ),
                )
                .await;
                return Ok(());
            }
        }
        let terminal_root = terminal_root.ok_or("Missing Strata terminal directory")?;
        drop(p);
        let mut python = Command::new(&s.python);
        python.args(["-c", "import sys; assert sys.version_info >= (3,10), 'Python 3.10+ required'; import jinja2, regex, numpy, PIL"]);
        let probe = launch::probe(
            python, Some(&mut stop_requested), Duration::from_secs(10), "Python check timed out",
        ).await?;
        let mut p = self.process.lock().await;
        check_launch_cancelled(&stop_requested)?;
        if !probe.status.success() {
            return Err(format!(
                "Python 3.10+ and Strata dependencies required: {}",
                String::from_utf8_lossy(&probe.stderr)
                    .chars()
                    .take(1000)
                    .collect::<String>()
            ));
        }
        // Reserve an ephemeral loopback port; do not attach to somebody else's engine.
        let reserve = std::net::TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
        p.port = reserve.local_addr().map_err(|e| e.to_string())?.port();
        p.key = uuid::Uuid::new_v4().to_string();
        let mut cmd = Command::new(&s.python);
        cmd.current_dir(&terminal_root)
            .args([
                "-u",
                "-m",
                "serve.server",
                "--host",
                "127.0.0.1",
                "--port",
                &p.port.to_string(),
                "--engine",
                if s.mock { "mock" } else { "strata" },
            ])
            .env("STRATA_API_KEY", &p.key)
            .kill_on_drop(true)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        if !s.mock {
            cmd.arg("--config").arg(root.join(&s.config));
        }
        #[cfg(unix)]
        cmd.process_group(0);
        drop(reserve);
        let spawn_started = std::time::Instant::now();
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Cannot launch {}: {e}", s.python))?;
        let spawn_completed = std::time::Instant::now();
        let mut startup = Startup::new();
        startup.record_launch(preparation_started, spawn_started, spawn_completed);
        p.startup = Some(startup);
        if let Some(out) = child.stdout.take() {
            pump(out, self.logs.clone());
        }
        if let Some(out) = child.stderr.take() {
            pump(out, self.logs.clone());
        }
        p.memory = if s.mock {
            None
        } else {
            metal_policy::preview(
                &PathBuf::from(&s.config),
                self.memory_bytes,
                &s.metal_memory,
            )
        };
        p.group = child.id();
        p.child = Some(child);
        if !s.mock {
            self.memory_usage
                .lock()
                .await
                .refresh(self.memory_bytes, p.child.as_ref().and_then(|c| c.id()));
        }
        push_log(
            &self.logs,
            format!(
                "[studio] Starting {} on private port {}",
                if s.mock {
                    "test engine (no model)"
                } else {
                    "Strata"
                },
                p.port
            ),
        )
        .await;
        Ok(())
    }
    async fn engine_pid(&self) -> Option<u32> {
        let mut p = self.process.lock().await;
        if p.memory.is_none() {
            return None;
        } // Mock engines are not Strata.
        let c = p.child.as_mut()?;
        if !matches!(c.try_wait(), Ok(None)) {
            return None;
        }
        let id = c.id();
        if let Some(id) = id {
            if let Ok(workers) = owned_process::capture(id) {
                p.workers = workers;
            }
        }
        id
    }
    async fn capture_memory(&self) {
        let pid = self.engine_pid().await;
        self.memory_usage
            .lock()
            .await
            .capture(self.memory_bytes, pid);
    }
    pub async fn apply_memory_restart(
        &self,
        memory: metal_policy::MemorySettings,
    ) -> Result<(), String> {
        let _lifecycle = self.lifecycle.lock().await;
        if self.settings.read().await.engine != engine::Engine::Strata {
            return Err("Metal memory controls apply to Strata only".into());
        }
        let selected = self.settings.read().await.clone();
        let info = preparation::inspect_config(
            std::path::Path::new(&selected.config),
            std::path::Path::new(&selected.strata_root),
        );
        if let Some(profile) = native_gguf::Profile::from_backend(&info.backend) {
            return Err(format!("{} uses its fixed 4096-token context", profile.name()));
        }
        if info.backend == "strata-gemma3-metal" {
            return Err(
                "Gemma 3 uses its prepared context (2048); Qwen memory controls do not apply"
                    .into(),
            );
        }
        if self.active_requests.load(Ordering::SeqCst) != 0 {
            return Err("Wait for active API requests to finish".into());
        }
        if !memory.valid(self.memory_bytes) {
            return Err("Invalid Metal memory settings".into());
        }
        if self.preparation.lock().await.busy() {
            return Err("Wait for model preparation to finish".into());
        }
        if self.document.read().await.generating {
            return Err("Wait for the current reply to finish".into());
        }
        let previous = self.settings.read().await.metal_memory.clone();
        self.capture_memory().await;
        self.memory_usage.lock().await.event(
            "settings",
            Some(if memory.automatic {
                metal_policy::automatic(self.memory_bytes)["context"]
                    .as_u64()
                    .unwrap_or(memory.context as u64) as u32
            } else {
                memory.context
            }),
        );
        self.stop_inner().await?;
        self.settings.write().await.metal_memory = memory;
        if let Err(error) = self.persist().await {
            self.settings.write().await.metal_memory = previous;
            let recovery = self.start_inner(self.stop_requested.subscribe()).await;
            return Err(format!(
                "Cannot save memory settings: {error}; previous engine recovery: {}",
                recovery.err().unwrap_or_else(|| "ok".into())
            ));
        }
        self.start_inner(self.stop_requested.subscribe())
            .await
            .map_err(|e| format!("Memory settings saved, but engine restart failed: {e}"))
    }
    async fn record_request(&self, metrics: inference::Metrics) {
        let mut records = self.requests.lock().await;
        if records.len() >= 100 {
            records.pop_front();
        }
        records.push_back(metrics);
    }
    /// Startup observations may race a stop/restart; only the owned session can prepare.
    async fn observe_startup_health(
        &self,
        settings: &Settings,
        port: u16,
        key: &str,
        health: Option<&Value>,
        prepare_counter: bool,
    ) {
        // A health response is observed outside the lifecycle lock. Recheck the
        // exact owned session before preparing anything; never act on stale health.
        if settings.engine == engine::Engine::VllmApple
            && health.as_ref().is_some_and(|h| h["control_ready"] == true)
        {
            if let Ok(_lifecycle) = self.lifecycle.try_lock() {
                let current = self.settings.read().await.clone();
                let mut process = self.process.lock().await;
                if current.engine == settings.engine
                    && current.vllm == settings.vllm
                    && process.port == port
                    && process.key == key
                    && process.is_running()
                {
                    if let Some(startup) = process.startup.as_mut() {
                        let elapsed = startup.started.elapsed().as_millis() as u64;
                        startup.control_ms.get_or_insert(elapsed);
                        if health
                            .as_ref()
                            .is_some_and(|h| h["inference_ready"] == true)
                        {
                            startup.inference_ms.get_or_insert(elapsed);
                        }
                        if prepare_counter && startup.counter_preparation.is_none() {
                            if settings.vllm.launch_evidence().is_empty()
                                || settings.vllm.backend != "mlx_lm"
                            {
                                startup.counter_preparation = Some("notRequired");
                            } else if let Ok(mut counter) = self.token_counter.try_lock() {
                                startup.counter_preparation =
                                    Some(match counter.prepare(settings) {
                                        Ok(true) => {
                                            startup.counter_ms = Some(elapsed);
                                            "spawned"
                                        }
                                        Ok(false) => "existing",
                                        Err(_) => "failed",
                                    });
                            }
                        }
                    }
                }
            }
        }
    }
    /// Independent of WebView/HTTP state polling. No prompts or protocol frames are sent.
    async fn poll_startup(&self) {
        let settings = self.settings.read().await.clone();
        if settings.engine != engine::Engine::VllmApple {
            return;
        }
        let (port, key) = {
            let mut p = self.process.lock().await;
            let pending = p
                .startup
                .as_ref()
                .is_some_and(|s| s.inference_ms.is_none() || s.counter_preparation.is_none());
            if !pending || !p.is_running() {
                return;
            }
            (p.port, p.key.clone())
        };
        let health = match self
            .client
            .get(format!("http://127.0.0.1:{port}/health"))
            .bearer_auth(&key)
            .timeout(Duration::from_secs(1))
            .send()
            .await
        {
            Ok(response) if response.status().is_success() => response.json::<Value>().await.ok(),
            _ => None,
        };
        self.observe_startup_health(&settings, port, &key, health.as_ref(), true)
            .await;
    }
    pub async fn snapshot(&self) -> Value {
        self.snapshot_since(None).await
    }

    async fn snapshot_since(&self, messages_revision: Option<uuid::Uuid>) -> Value {
        self.snapshot_for_poll(messages_revision, None).await
    }

    async fn snapshot_for_poll(
        &self,
        messages_revision: Option<uuid::Uuid>,
        memory_cursor: Option<&str>,
    ) -> Value {
        let (settings, running, launching, engine_exit, upstream, key, engine_session, active_memory) = {
            let mut p = self.process.lock().await;
            let (running, exit) = match p.child.as_mut().map(|child| child.try_wait()) {
                Some(Ok(None)) => (true, None),
                Some(Ok(Some(status))) => (false, Some(status.to_string())),
                Some(Err(error)) => (false, Some(error.to_string())),
                None => (false, None),
            };
            (
                self.settings.read().await.clone(),
                running,
                self.launching.try_lock().is_err(),
                exit,
                p.port,
                p.key.clone(),
                if running {
                    p.metrics_session.clone()
                } else {
                    None
                },
                if running { p.memory.clone() } else { None },
            )
        };
        if !running {
            if let Ok(_lifecycle) = self.lifecycle.try_lock() {
                let live = self.process.lock().await.is_running();
                if !live {
                    let _ = self.token_counter.lock().await.stop().await;
                }
            }
        }
        let health = if running {
            self.client
                .get(format!("http://127.0.0.1:{upstream}/health"))
                .bearer_auth(&key)
                .timeout(Duration::from_secs(1))
                .send()
                .await
                .ok()
                .filter(|h| h.status().is_success())
        } else {
            None
        };
        let health = match health {
            Some(h) => h.json::<Value>().await.ok(),
            None => None,
        };
        self.observe_startup_health(&settings, upstream, &key, health.as_ref(), false)
            .await;
        let startup = if running {
            let mut process = self.process.lock().await;
            // A late health reply from a previous process cannot update the new launch.
            if process.port == upstream && process.key == key {
                process.startup.as_mut().map(|startup| {
                    if health
                        .as_ref()
                        .is_some_and(|health| health["status"] == "ok")
                    {
                        startup.observe_inkling_ready();
                    }
                    startup.snapshot()
                })
            } else {
                None
            }
        } else {
            None
        };
        let memory_tuning = json!({"automatic":metal_policy::automatic(self.memory_bytes),"next":metal_policy::preview(&PathBuf::from(&settings.config),self.memory_bytes,&settings.metal_memory),"active":active_memory});
        let status = if launching && !running {
            "starting"
        } else if !running {
            "offline"
        } else if health.as_ref().is_some_and(|h| {
            settings.engine == engine::Engine::Strata
                || h["inference_ready"] == true
                || (matches!(
                    settings.engine,
                    engine::Engine::Lfm3Omni | engine::Engine::MlxPrefix
                ) && h["status"] == "ok")
        }) {
            "ready"
        } else {
            "starting"
        };
        let pid = self.engine_pid().await;
        let memory_usage =
            self.memory_usage
                .lock()
                .await
                .snapshot_since(self.memory_bytes, pid, memory_cursor);
        let document = {
            let d = self.document.read().await;
            let mut document = json!({"workspaceMode":d.workspace_mode,"messagesRevision":d.messages_revision.to_string(),"detached":d.detached,"generating":d.generating,"layout":d.layout,"workspaceGroups":d.layout.groups(),"workspaceHosts":d.workspace_hosts,"conversations":d.conversations.summaries(&d.messages),"photonRevisions":d.photon_revisions.metadata()});
            if messages_revision != Some(d.messages_revision) {
                document["messages"] = json!(d.messages);
            }
            document
        };
        let requests = self
            .requests
            .lock()
            .await
            .iter()
            .rev()
            .cloned()
            .collect::<Vec<_>>();
        let vllm_inspection = self.inspection_snapshot(&settings.vllm).await;
        let mut model_plan = model_plan::inspect(&settings, self.memory_bytes, &vllm_inspection);
        if settings.engine == engine::Engine::VllmApple {
            let current = self.settings.read().await.clone();
            let mut p = self.process.lock().await;
            let bound = p.vllm_memory_binding.as_ref() == Some(&settings.vllm)
                && p.port == upstream
                && p.key == key;
            let live = p.is_running();
            if bound && live && current.engine == settings.engine && current.vllm == settings.vllm {
                model_plan.backend_budget = p
                    .backend_budget
                    .as_ref()
                    .and_then(backend_budget::Sample::snapshot);
            }
        }
        let allocation_session = if running {
            self.process.lock().await.allocation_report.clone()
        } else {
            None
        };
        if let Some(session) = allocation_session {
            if let Some(report) = session.snapshot(&settings).await {
                let mut p = self.process.lock().await;
                let same = p
                    .allocation_report
                    .as_ref()
                    .is_some_and(|s| s.same_report(&report));
                let live = p.is_running();
                if same && live {
                    model_plan.runtime_buffers = Some(report);
                }
            }
        }
        let config = preparation::inspect_config(
            std::path::Path::new(&settings.config),
            std::path::Path::new(&settings.strata_root),
        );
        let strata_config = (settings.engine == engine::Engine::Strata).then_some(&config);
        let native_running = if status == "ready" {
            native_gguf::Profile::active(memory_tuning.get("active"))
                .map(|profile| (profile, memory_tuning["active"]["runtimeRelease"].as_str()))
        } else {
            None
        };
        let profiles = capabilities::inventory(
            &settings, &config, self.memory_bytes, native_running, status == "ready",
        );
        let omni_busy = running && settings.engine == engine::Engine::Lfm3Omni
            && self.active_requests.load(Ordering::SeqCst) != 0;
        json!({"omniBusy":omni_busy,"engineExit":engine_exit,"engineCapabilities":profiles,"engineSession":engine_session,"modelPlan":model_plan,"omniCounterFailed":self.omni_counter_failed.load(Ordering::SeqCst),"startup":startup,"vllmInspection":vllm_inspection,"dockingDiagnostics":*self.docking_diagnostics.lock().await,"requests":requests,"memoryUsage":memory_usage,"inklingVision":memory_tuning["active"]["inklingVision"]==true,"strataTextContext":memory_tuning["active"]["strataTextContext"],"memoryTuning":memory_tuning,"preparation":self.preparation.lock().await.snapshot(),"status":status,"health":health,"settings":settings,"document":document,"logs":*self.logs.lock().await,"architecture":std::env::consts::ARCH,"memoryBytes":self.memory_bytes,"selectedEngine":settings.engine,"strataModel":strata_config.map(|config| &config.model),"backend":if settings.engine == engine::Engine::Photon {"Photon-apple"}else if settings.engine == engine::Engine::MlxPrefix {"MLX SSD"}else if settings.engine == engine::Engine::Lfm3Omni {"LFM3-Omni"}else if settings.engine == engine::Engine::VllmApple {"vLLM-Apple"} else if strata_config.is_some_and(|config| config.backend == native_gguf::INKLING_BACKEND) {"Inkling Metal (experimental)"}else if strata_config.is_some_and(|config| config.backend == native_gguf::RWKV_BACKEND) {"RWKV-7 Metal (experimental)"}else if strata_config.is_some_and(|config| config.backend == "strata-gemma3-metal") {"Gemma 3 Metal"} else if cfg!(all(target_os="macos",target_arch="aarch64")){"Metal"}else{"Strata"},"endpoint":format!("http://127.0.0.1:{}/v1",self.port),"root":self.root})
    }
}
fn pump<T: tokio::io::AsyncRead + Unpin + Send + 'static>(
    stream: T,
    logs: Arc<Mutex<VecDeque<String>>>,
) {
    tokio::spawn(async move {
        let mut lines = BufReader::new(stream).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            push_log(&logs, line.chars().take(4096).collect()).await;
        }
    });
}
fn pump_allocations<T: tokio::io::AsyncRead + Unpin + Send + 'static>(
    stream: T,
    logs: Arc<Mutex<VecDeque<String>>>,
    collector: Arc<Mutex<allocation_report::Collector>>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut reader = BufReader::new(stream);
        let mut bytes = Vec::new();
        loop {
            bytes.clear();
            match reader.read_until(b'\n', &mut bytes).await {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }
            // GGUF metadata can contain non-UTF-8 bytes. Keep reading later allocation lines.
            let line = String::from_utf8_lossy(&bytes);
            let line = line.trim_end_matches(['\r', '\n']);
            collector.lock().await.observe(line);
            push_log(&logs, line.chars().take(4096).collect()).await;
        }
    })
}
async fn push_log(logs: &Mutex<VecDeque<String>>, line: String) {
    let mut l = logs.lock().await;
    if l.len() >= 300 {
        l.pop_front();
    }
    l.push_back(line);
}
fn error(status: StatusCode, msg: impl ToString) -> Response {
    (
        status,
        Json(json!({"error":{"message":msg.to_string(),"type":"studio_error"}})),
    )
        .into_response()
}
fn context_length_error(message: impl ToString) -> Response {
    coded_error(
        StatusCode::UNPROCESSABLE_ENTITY,
        "context_length_exceeded",
        message,
    )
}

fn tokenization_unavailable(message: impl ToString) -> Response {
    coded_error(
        StatusCode::SERVICE_UNAVAILABLE,
        "tokenization_unavailable",
        message,
    )
}

fn coded_error(status: StatusCode, code: &str, message: impl ToString) -> Response {
    (
        status,
        Json(json!({"error":{
            "code":code,
            "type":"studio_error",
            "message":message.to_string()
        }})),
    )
        .into_response()
}

fn authorized(h: &HeaderMap, s: &Studio) -> bool {
    h.get("x-studio-token").and_then(|x| x.to_str().ok()) == Some(&s.token)
}
async fn session(State(s): State<Arc<Studio>>, h: HeaderMap) -> Response {
    let origin = h.get("origin").and_then(|x| x.to_str().ok()).unwrap_or("");
    if origin != format!("http://127.0.0.1:{}", s.port) && origin != "http://127.0.0.1:5180" {
        return error(StatusCode::FORBIDDEN, "Untrusted origin");
    }
    Json(json!({"token":s.token,"url":format!("http://127.0.0.1:{}",s.port)})).into_response()
}
async fn inspect(State(s): State<Arc<Studio>>, h: HeaderMap) -> Response {
    if !authorized(&h, &s) {
        return error(StatusCode::UNAUTHORIZED, "Studio token required");
    }
    Json(s.inspect().await).into_response()
}
async fn prefix_stats(State(s): State<Arc<Studio>>, h: HeaderMap) -> Response {
    if !authorized(&h, &s) {
        return error(StatusCode::UNAUTHORIZED, "Studio token required");
    }
    let _lifecycle = s.lifecycle.lock().await;
    if s.settings.read().await.engine != engine::Engine::MlxPrefix {
        return error(StatusCode::CONFLICT, "Select MLX SSD");
    }
    let (port, key, identity) = {
        let mut p = s.process.lock().await;
        if !p.is_running() {
            return error(StatusCode::SERVICE_UNAVAILABLE, "Engine is offline");
        }
        (
            p.port,
            p.key.clone(),
            p.memory
                .as_ref()
                .and_then(|m| m["prefixIdentity"].as_str())
                .map(str::to_string),
        )
    };
    match s
        .client
        .get(format!("http://127.0.0.1:{port}/studio/ssd-cache"))
        .bearer_auth(key)
        .timeout(Duration::from_secs(2))
        .send()
        .await
    {
        Ok(reply) if reply.status().is_success() => {
            match backend_budget::bounded_json(reply, 64 * 1024).await {
                Ok((value, _))
                    if identity.is_some() && value["identity"].as_str() == identity.as_deref() =>
                {
                    Json(value).into_response()
                }
                Ok(_) => error(StatusCode::BAD_GATEWAY, "MLX SSD metrics identity mismatch"),
                Err(message) => error(StatusCode::BAD_GATEWAY, message),
            }
        }
        _ => error(
            StatusCode::SERVICE_UNAVAILABLE,
            "MLX SSD metrics unavailable",
        ),
    }
}
async fn snapshot(State(s): State<Arc<Studio>>, h: HeaderMap) -> Response {
    if !authorized(&h, &s) {
        return error(StatusCode::UNAUTHORIZED, "Studio token required");
    }
    let memory_cursor = h
        .get("x-studio-memory-cursor")
        .and_then(|value| value.to_str().ok());
    Json(
        s.snapshot_for_poll(message_revision(&h), memory_cursor)
            .await,
    )
    .into_response()
}

fn message_revision(headers: &HeaderMap) -> Option<uuid::Uuid> {
    headers
        .get("x-studio-messages-revision")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| uuid::Uuid::parse_str(value).ok())
}

struct StateFrame {
    fields: Value,
    revision: Option<uuid::Uuid>,
    messages: Arc<Value>,
}

async fn sample_state_frames(studio: &Studio) {
    let mut tick = tokio::time::interval(Duration::from_millis(1200));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut previous: Option<Arc<StateFrame>> = None;
    loop {
        tick.tick().await;
        if studio.state_frames.receiver_count() == 0 {
            if previous.take().is_some() {
                studio.state_frames.send_replace(None);
            }
            continue;
        }
        let mut fields = studio
            .snapshot_since(previous.as_ref().and_then(|frame| frame.revision))
            .await;
        let document = fields["document"]
            .as_object_mut()
            .expect("snapshot document");
        let revision = document
            .get("messagesRevision")
            .and_then(Value::as_str)
            .and_then(|value| uuid::Uuid::parse_str(value).ok());
        let messages = match document.remove("messages") {
            Some(messages) => Arc::new(messages),
            None => previous
                .as_ref()
                .expect("unchanged snapshot")
                .messages
                .clone(),
        };
        let frame = Arc::new(StateFrame {
            fields,
            revision,
            messages,
        });
        previous = Some(frame.clone());
        studio.state_frames.send_replace(Some(frame));
    }
}

async fn state_events(State(studio): State<Arc<Studio>>, headers: HeaderMap) -> Response {
    use axum::response::sse::{Event, Sse};
    if !authorized(&headers, &studio) {
        return error(StatusCode::UNAUTHORIZED, "Studio token required");
    }

    let mut frames = studio.state_frames.subscribe();
    // Wait for a sample newer than the subscription, even if a frame is cached.
    frames.borrow_and_update();
    let shutdown = studio.state_stream_shutdown.subscribe();
    let stream = futures_util::stream::unfold(
        (
            frames,
            shutdown,
            message_revision(&headers),
            None::<Arc<StateFrame>>,
        ),
        |(mut frames, mut shutdown, revision, previous)| async move {
            let current = loop {
                if *shutdown.borrow() {
                    return None;
                }
                tokio::select! {
                    _ = shutdown.changed() => return None,
                    result = frames.changed() => result.ok()?,
                }
                let frame = frames.borrow_and_update().clone();
                if let Some(frame) = frame {
                    break frame;
                }
            };
            let mut changes = serde_json::Map::new();
            if let Some(fields) = current.fields.as_object() {
                for (key, value) in fields {
                    if previous.as_ref().and_then(|frame| frame.fields.get(key)) != Some(value) {
                        changes.insert(key.clone(), value.clone());
                    }
                }
            }
            if revision.is_none() || revision != current.revision {
                changes
                    .entry("document")
                    .or_insert_with(|| current.fields["document"].clone())["messages"] =
                    current.messages.as_ref().clone();
            }
            let event = Event::default().data(Value::Object(changes).to_string());
            let revision = current.revision;
            Some((
                Ok::<_, std::convert::Infallible>(event),
                (frames, shutdown, revision, Some(current)),
            ))
        },
    );
    Sse::new(stream).into_response()
}
async fn maintain_prefix(s: &Arc<Studio>, trim: bool) -> Response {
    maintain_prefix_operation(s, trim, false).await
}
async fn maintain_prefix_operation(s: &Arc<Studio>, trim: bool, cleanup: bool) -> Response {
    let _lifecycle = s.lifecycle.lock().await;
    let settings = s.settings.read().await.clone();
    if settings.engine != engine::Engine::MlxPrefix {
        return error(StatusCode::CONFLICT, "Select MLX SSD");
    }
    if trim || cleanup {
        let process = s.process.lock().await;
        if process.child.is_some()
            || process.group.is_some()
            || process.workers.iter().any(|w| w.alive())
            || s.active_requests.load(Ordering::SeqCst) > 0
            || s.document.read().await.generating
        {
            return error(
                StatusCode::CONFLICT,
                "Stop the engine before SSD cache maintenance",
            );
        }
    }
    match tokio::task::spawn_blocking(move || {
        if cleanup {
            settings.prefix_cache.cleanup_staging()
        } else {
            settings.prefix_cache.storage(trim)
        }
    })
    .await
    {
        Ok(Ok(value)) => Json(value).into_response(),
        Ok(Err(e)) if e.kind() == std::io::ErrorKind::WouldBlock => error(
            StatusCode::CONFLICT,
            "SSD cache is busy; retry after the current operation",
        ),
        Ok(Err(e)) => error(StatusCode::BAD_REQUEST, e.to_string()),
        Err(_) => error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "SSD capacity inspection failed",
        ),
    }
}
async fn prefix_capacity(State(s): State<Arc<Studio>>, h: HeaderMap) -> Response {
    if !authorized(&h, &s) {
        return error(StatusCode::UNAUTHORIZED, "Studio token required");
    }
    maintain_prefix(&s, false).await
}
// The guard closes intervals on success, request failure and client disconnect.
struct InferenceGuard(Arc<Studio>);
impl InferenceGuard {
    async fn new(s: Arc<Studio>) -> Self {
        {
            // Acquire telemetry before taking ownership, so cancelling the wait cannot leak a busy request.
            let mut memory = s.memory_usage.lock().await;
            s.active_requests.fetch_add(1, Ordering::SeqCst);
            memory.inference(true);
        }
        Self(s)
    }
}
impl Drop for InferenceGuard {
    fn drop(&mut self) {
        let s = self.0.clone();
        s.active_requests.fetch_sub(1, Ordering::SeqCst);
        tokio::spawn(async move {
            s.memory_usage.lock().await.inference(false);
        });
    }
}
pub fn router(s: Arc<Studio>) -> Router {
    Router::new()
        .route("/studio/session", post(session))
        .route("/studio/state", get(snapshot))
        .route("/studio/state/events", get(state_events))
        .route("/studio/prefix-cache", get(prefix_stats))
        .route("/studio/prefix-capacity", get(prefix_capacity))
        .route(
            "/studio/knowledge",
            get(knowledge::snapshot).post(knowledge::action),
        )
        .route(
            "/studio/roundtable",
            get(roundtable::snapshot).post(roundtable::action),
        )
        .route("/studio/inspect", get(inspect))
        .route("/studio/models", get(catalog::scan_handler))
        .route("/studio/omni/capabilities", get(omni_capabilities))
        .route("/studio/omni/assets/import", post(omni_import))
        .route("/studio/chat/budget", post(chat_budget))
        .route("/studio/omni/count", post(omni_count))
        .route("/studio/action", post(action))
        .route("/studio/chat", post(chat))
        .route(
            "/health",
            get(|| async { Json(json!({"service":"soliton","status":"ok"})) }),
        )
        .route("/v1/realtime", get(omni_realtime_route))
        .route("/v1/realtime/audio/{id}", get(omni_realtime_audio))
        .route("/v1/{*path}", axum::routing::any(proxy))
        .route("/status", get(proxy))
        .fallback_service(ServeDir::new("dist").append_index_html_on_directories(true))
        .layer(
            CorsLayer::new()
                .allow_origin([
                    "http://tauri.localhost".parse().unwrap(),
                    "https://tauri.localhost".parse().unwrap(),
                    "tauri://localhost".parse().unwrap(),
                    "http://127.0.0.1:5180".parse().unwrap(),
                ])
                .allow_methods([axum::http::Method::GET, axum::http::Method::POST])
                .allow_headers([
                    axum::http::header::CONTENT_TYPE,
                    axum::http::HeaderName::from_static("x-studio-token"),
                    axum::http::HeaderName::from_static("x-studio-messages-revision"),
                    axum::http::HeaderName::from_static("x-studio-memory-cursor"),
                ]),
        )
        .with_state(s)
}
pub async fn serve(
    listener: tokio::net::TcpListener,
    s: Arc<Studio>,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    let monitor = async {
        let mut tick = tokio::time::interval(Duration::from_secs(1));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tick.tick().await;
            let pid = s.engine_pid().await;
            s.memory_usage.lock().await.refresh(s.memory_bytes, pid);
        }
    };
    let startup_monitor = async {
        let mut tick = tokio::time::interval(Duration::from_millis(100));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tick.tick().await;
            s.poll_startup().await;
        }
    };
    let close_streams = s.state_stream_shutdown.clone();
    let shutdown = async move {
        shutdown.await;
        close_streams.send_replace(true);
    };
    tokio::select! {
        result = axum::serve(listener, router(s.clone())).with_graceful_shutdown(shutdown) => result,
        _ = monitor => unreachable!(),
        _ = startup_monitor => unreachable!(),
        _ = sample_state_frames(&s) => unreachable!(),
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod engine_tests;
