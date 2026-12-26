use super::*;
use std::{io::Read, path::Path};
use std::time::Instant;

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelOption {
    pub id: &'static str,
    pub download_gb: f64,
    pub working_gb: f64,
}
/// Additional free space required by preparation, not final model size.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DiskPlan {
    pub target: String,
    pub required_bytes: u64,
    pub free_bytes: Option<u64>,
    pub shortfall_bytes: Option<u64>,
    pub status: &'static str,
}
impl ModelOption {
    pub fn required_bytes(&self, local: bool) -> u64 {
        let total = (self.working_gb * 1e9).round() as u64;
        if local {
            total.saturating_sub((self.download_gb * 1e9).round() as u64)
        } else {
            total
        }
    }
}
pub fn capacity_path(root: &Path, local: bool) -> PathBuf {
    let root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    if local {
        crate::strata_data_root(&root)
    } else {
        root
    }
}
pub fn disk_plan(option: &ModelOption, root: &Path, local: bool, free: Option<u64>) -> DiskPlan {
    let required = option.required_bytes(local);
    DiskPlan {
        target: capacity_path(root, local).to_string_lossy().into(),
        required_bytes: required,
        free_bytes: free,
        shortfall_bytes: free.map(|n| required.saturating_sub(n)),
        status: match free {
            None => "unknown",
            Some(n) if n < required => "insufficient",
            _ => "sufficient",
        },
    }
}
// Published download estimates: Strata-apple/terminal/setup.py MODELS. Workspace includes the Metal repack for Unsloth,
// preparation files and 10 GB headroom. Q2_0 includes the mandatory 34 GB SSD expert copy
// observed in the bundled Metal setup, plus its dense pack and tokenizer.
pub const MODELS: &[ModelOption] = &[
    ModelOption {
        id: "GEMMA3-1B",
        download_gb: 2.0,
        working_gb: 4.5,
    },
    ModelOption {
        id: "Q2_0",
        download_gb: 66.4,
        working_gb: 112.0,
    },
    ModelOption {
        id: "IQ3_XXS",
        download_gb: 75.8,
        working_gb: 92.8,
    },
    ModelOption {
        id: "IQ3_S",
        download_gb: 83.6,
        working_gb: 100.6,
    },
    ModelOption {
        id: "UD-Q4_K_XL",
        download_gb: 111.3,
        working_gb: 210.9,
    },
    ModelOption {
        id: "UD-Q5_K_XL",
        download_gb: 158.3,
        working_gb: 279.2,
    },
    ModelOption {
        id: "UD-Q6_K_XL",
        download_gb: 169.2,
        working_gb: 301.0,
    },
];
#[derive(Default)]
pub(crate) struct Preparation {
    pub child: Option<Child>,
    pub status: String,
    pub model: String,
    pub error: Option<String>,
    pub cancel_at: Option<Instant>,
    pub local_reuse: bool,
}
impl Preparation {
    pub fn busy(&self) -> bool {
        self.child.is_some()
    }
    pub fn snapshot(&self) -> Value {
        json!({"status":if self.status.is_empty(){"idle"}else{&self.status},"model":self.model,"error":self.error,"localReuse":self.local_reuse})
    }
}
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ConfigInfo {
    pub path: String,
    pub model: String,
    pub backend: String,
    pub engine_exists: bool,
    pub tokenizer_exists: bool,
    pub valid: bool,
    pub selectable: bool,
    pub error: Option<String>,
}
impl ConfigInfo {
    pub(crate) fn usable(&self) -> bool {
        self.valid && self.engine_exists && self.tokenizer_exists
    }
}
fn resolve(base: &Path, value: &str) -> PathBuf {
    let p = PathBuf::from(value);
    if p.is_absolute() {
        p
    } else {
        base.join(p)
    }
}
pub fn inspect_config(path: &Path, root: &Path) -> ConfigInfo {
    match read_config(path) {
        Ok((_, value)) => inspect_config_value(path, root, &value),
        Err(error) => ConfigInfo {
            error: Some(error),
            ..config_info(path)
        },
    }
}

pub(crate) fn read_config(path: &Path) -> Result<(Vec<u8>, Value), String> {
    const LIMIT: u64 = 1024 * 1024;
    let metadata = std::fs::metadata(path).map_err(|e| e.to_string())?;
    if !metadata.is_file() {
        return Err("Select a regular engine config file".into());
    }
    if metadata.len() > LIMIT {
        return Err("Config exceeds 1 MiB".into());
    }
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut bytes = Vec::new();
    file.take(LIMIT + 1).read_to_end(&mut bytes).map_err(|e| e.to_string())?;
    if bytes.len() as u64 > LIMIT {
        return Err("Config exceeds 1 MiB".into());
    }
    let value = serde_json::from_slice(bytes.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(&bytes))
        .map_err(|e| e.to_string())?;
    Ok((bytes, value))
}

fn config_info(path: &Path) -> ConfigInfo {
    ConfigInfo {
        path: path.to_string_lossy().into(),
        model: String::new(),
        backend: String::new(),
        engine_exists: false,
        tokenizer_exists: false,
        valid: false,
        selectable: false,
        error: None,
    }
}

pub(crate) fn inspect_config_value(path: &Path, root: &Path, value: &Value) -> ConfigInfo {
    let mut info = config_info(path);
    info.model = value["model_name"].as_str().unwrap_or("").into();
    info.backend = value["backend"].as_str().unwrap_or("").into();
    info.valid = value.is_object()
        && value["exe"].as_str().is_some_and(|path| !path.is_empty())
        && value["args"].is_array();
    if !info.valid {
        info.error = Some("Expected an engine config with exe and args".into());
    }
    if let Some(profile) = native_gguf::Profile::from_backend(&info.backend) {
        match profile.artifacts(value) {
            Ok(artifacts) => {
                info.engine_exists = Path::new(artifacts.executable).is_file();
                let has_size = |path: &str, bytes| std::fs::metadata(path)
                    .is_ok_and(|m| m.is_file() && m.len() == bytes);
                info.tokenizer_exists = Path::new(artifacts.model).is_file()
                    && artifacts.projector.is_none_or(|path| Path::new(path).is_file());
                info.selectable = info.usable() && has_size(artifacts.model, profile.weights().1)
                    && artifacts.projector.is_none_or(|path| has_size(path, native_gguf::INKLING_PROJECTOR_BYTES));
            }
            Err(error) => {
                info.valid = false;
                info.error = Some(error);
            }
        }
        return info;
    }
    let cwd = value["cwd"]
        .as_str()
        .map(|path| resolve(root, path))
        .unwrap_or_else(|| root.to_path_buf());
    info.engine_exists = value["exe"]
        .as_str()
        .is_some_and(|path| !path.is_empty() && resolve(&cwd, path).is_file());
    info.tokenizer_exists = if value["backend"] == "strata-gemma3-metal" {
        value["model"].as_str().is_some_and(|path| resolve(&cwd, path).is_file())
    } else {
        value["tokenizer"].as_str().is_some_and(|path| resolve(&cwd, path).join("vocab.json").is_file())
    };
    if value["args"].as_array().is_some_and(|args| args.iter().enumerate().any(|(i, arg)| {
        let flag = arg.as_str().unwrap_or("");
        if !matches!(flag, "--native" | "--native-dense-gguf" | "--ple-gguf" | "--pack" | "--model") {
            return false;
        }
        args.get(i + 1).and_then(Value::as_str).is_none_or(|value| {
            let path = resolve(&cwd, value);
            if flag == "--pack" { !path.is_dir() } else { !path.is_file() }
        })
    })) {
        info.valid = false;
        info.error = Some("Configured model weights or pack were not found".into());
    }
    info.selectable = info.usable();
    info
}
pub(crate) fn python_exists(python: &Path) -> bool {
    python.is_file() || (python.components().count() == 1 && std::env::var_os("PATH").is_some_and(|paths|
        std::env::split_paths(&paths).any(|dir| dir.join(python).is_file())))
}

pub(crate) fn configs(root: &Path) -> Vec<ConfigInfo> {
    let mut paths: Vec<_> = [root.to_path_buf(), root.join("engine")]
        .into_iter()
        .filter(|dir| dir == root || crate::strata_terminal_root(root) != root)
        .filter_map(|dir| std::fs::read_dir(dir).ok())
        .flatten()
        .flatten()
        .map(|f| f.path())
        .filter(|p| {
            p.file_name()
                .is_some_and(|n| n.to_string_lossy().starts_with("strata-"))
                && p.extension().is_some_and(|x| x == "json")
        })
        .collect();
    paths.sort();
    paths.iter().map(|p| inspect_config(p, root)).collect()
}
/// Bytes available to the process on the volume of the nearest existing path.
pub fn free_bytes(path: &Path) -> Option<u64> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let mut p = path;
        while !p.exists() {
            p = p.parent()?;
        }
        let name = std::ffi::CString::new(p.as_os_str().as_bytes()).ok()?;
        let mut stat = std::mem::MaybeUninit::<libc::statvfs>::uninit();
        if unsafe { libc::statvfs(name.as_ptr(), stat.as_mut_ptr()) } != 0 {
            return None;
        }
        let stat = unsafe { stat.assume_init() };
        Some((stat.f_bavail as u64).saturating_mul(stat.f_frsize as u64))
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        None
    }
}
fn config_for(root: &Path, model: &str) -> PathBuf {
    let directory = if model != "GEMMA3-1B" && crate::strata_terminal_root(root) != root {
        root.join("engine")
    } else {
        root.to_path_buf()
    };
    directory.join(format!(
        "strata-{}{}.json",
        if model.starts_with("UD-") {
            "unsloth-"
        } else {
            ""
        },
        model.to_lowercase()
    ))
}
impl Studio {
    pub(crate) async fn strata_configs(&self, settings: &Settings) -> Vec<ConfigInfo> {
        let root = Path::new(&settings.strata_root);
        let mut found = configs(root);
        let storage = self.storage.lock().await.clone();
        if let Some(data) = storage.as_deref().and_then(Path::parent) {
            for directory in ["strata-profiles", "strata-q2-recovery"] {
                for entry in std::fs::read_dir(data.join(directory))
                    .into_iter()
                    .flatten()
                    .flatten()
                {
                    let path = entry.path();
                    if path.extension().is_some_and(|ext| ext == "json") {
                        found.push(inspect_config(&path, root));
                    }
                }
            }
        }
        for path in std::iter::once(&settings.config).chain(settings.recent_strata_configs.iter().take(8)) {
            if !path.is_empty() && !found.iter().any(|info| &info.path == path) {
                found.push(inspect_config(Path::new(path), root));
            }
        }
        found.sort_by(|a, b| a.model.cmp(&b.model).then_with(|| a.path.cmp(&b.path)));
        let native_supported = cfg!(all(target_os = "macos", target_arch = "aarch64"))
            && self.memory_bytes.is_some_and(|bytes| bytes >= native_gguf::MIN_MEMORY_BYTES);
        let server = crate::strata_terminal_root(Path::new(&settings.strata_root)).join("serve/server.py");
        let python = Path::new(&settings.python);
        let runtime = server.is_file() && python_exists(python);
        for c in &mut found {
            c.selectable &= if native_gguf::Profile::from_backend(&c.backend).is_some() {
                native_supported
            } else { runtime };
        }
        found
    }

    pub(crate) async fn selectable_strata_configs(&self, settings: &Settings) -> Vec<ConfigInfo> {
        let mut configs = self.strata_configs(settings).await;
        configs.retain(|config| config.selectable);
        configs
    }

    pub(crate) async fn select_strata_config(&self, path: &str) -> Result<(), String> {
        let _lifecycle = self.lifecycle.lock().await;
        if self.preparation.lock().await.busy() || self.process.lock().await.is_running() {
            return Err("Stop the engine or wait for preparation before switching models".into());
        }
        let selected = self.settings.read().await.clone();
        if selected.engine != crate::engine::Engine::Strata {
            return Err("Select Strata before using a Strata model".into());
        }
        if !self.selectable_strata_configs(&selected).await.iter().any(|info| info.path == path) {
            return Err("The selected model configuration is no longer available".into());
        }
        let mut settings = self.settings.write().await;
        settings.remember_strata_config(&selected.config);
        settings.config = path.into();
        settings.mock = false;
        Ok(())
    }

    pub async fn inspect(&self) -> Value {
        let s = self.settings.read().await.clone();
        let root = PathBuf::from(&s.strata_root);
        let probe=tokio::time::timeout(Duration::from_secs(5),Command::new(&s.python).args(["-c","import sys, importlib.util, json; print(json.dumps({'version': sys.version.split()[0], 'supported':sys.version_info >= (3,10), 'dependencies':all(importlib.util.find_spec(m) is not None for m in ['jinja2','regex','numpy','PIL'])}))"]).kill_on_drop(true).output()).await;
        let python = match probe {
            Ok(Ok(o)) if o.status.success() => {
                serde_json::from_slice::<Value>(&o.stdout).unwrap_or(json!({"supported":false}))
            }
            _ => json!({"supported":false,"dependencies":false}),
        };
        let download_free = free_bytes(&root);
        let local_free = free_bytes(&capacity_path(&root, true));
        let disk_plans:Vec<_> = MODELS.iter().map(|m|json!({"id":m.id,"download":disk_plan(m,&root,false,download_free),"local":disk_plan(m,&root,true,local_free)})).collect();
        json!({"diskPlans":disk_plans,"rootExists":crate::strata_terminal_root(&root).join("serve/server.py").is_file(),"setupAvailable":crate::strata_setup_path(&root).is_file(),"supportedHost":cfg!(all(target_os="macos",target_arch="aarch64")),"metalProfile":crate::metal_policy::profile(self.memory_bytes),"python":python,"configs":self.strata_configs(&s).await,"selected":if s.config.is_empty(){None}else{Some(inspect_config(&resolve(&root,&s.config),&root))},"models":MODELS.iter().filter(|m| m.id != "GEMMA3-1B").collect::<Vec<_>>(),"freeBytes":download_free,"recommended":if self.memory_bytes.unwrap_or(0)>=96*1024*1024*1024{"IQ3_S"}else{"Q2_0"}})
    }
    pub async fn prepare(self: &Arc<Self>, model: &str, confirmed: bool) -> Result<(), String> {
        self.prepare_with_capacity(model, confirmed, free_bytes)
            .await
    }
    async fn prepare_with_capacity(
        self: &Arc<Self>,
        model: &str,
        confirmed: bool,
        capacity: impl FnOnce(&Path) -> Option<u64>,
    ) -> Result<(), String> {
        self.prepare_input(model, confirmed, capacity, None).await
    }
    pub(crate) async fn prepare_input(
        self: &Arc<Self>,
        model: &str,
        confirmed: bool,
        capacity: impl FnOnce(&Path) -> Option<u64>,
        local: Option<crate::local_model::LocalInput>,
    ) -> Result<(), String> {
        if !confirmed {
            return Err("Confirm model preparation before starting".into());
        }
        let option = MODELS
            .iter()
            .find(|m| m.id == model)
            .ok_or("Unsupported Metal model")?;
        if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            return Err("Model preparation currently requires Apple Silicon macOS".into());
        }
        let _lifecycle = self.lifecycle.lock().await;
        if self.knowledge_job.lock().await.is_some() {
            return Err("Finish or cancel the knowledge experiment before preparing a model".into());
        }
        {
            let mut p = self.process.lock().await;
            if p.is_running() {
                return Err("Stop the engine before preparing a model".into());
            }
        }
        let mut job = self.preparation.lock().await;
        if job.busy() {
            return Err("Model preparation is already running".into());
        }
        let s = self.settings.read().await.clone();
        if s.engine != crate::engine::Engine::Strata {
            return Err("Select Strata before preparing a Strata model".into());
        }
        if local
            .as_ref()
            .is_some_and(|input| input.settings_key != (s.strata_root.clone(), s.python.clone()))
        {
            return Err("Settings changed; select the model again".into());
        }
        let root = PathBuf::from(&s.strata_root)
            .canonicalize()
            .map_err(|e| e.to_string())?;
        if !crate::strata_setup_path(&root).is_file()
            || !crate::strata_terminal_root(&root)
                .join("serve/server.py")
                .is_file()
        {
            return Err("Select a Strata source directory with Metal setup".into());
        }
        if model == "GEMMA3-1B" && local.is_none() {
            return Err("Select a downloaded Gemma 3 1B model in the model library".into());
        }
        let local_reuse = local.is_some();
        let target = capacity_path(&root, local_reuse);
        let plan = disk_plan(option, &root, local_reuse, capacity(&target));
        if plan.status == "insufficient" {
            return Err(format!(
                "At least {:.1} GB of working space is required",
                plan.required_bytes as f64 / 1e9
            ));
        }
        // Never install into the selected system/shared interpreter. Bootstrap an isolated Strata .venv,
        // then exec the official setup in the same process group; no shell interpolation.
        let default_bootstrap = r#"
import os, sys, venv, subprocess
from pathlib import Path
assert sys.version_info >= (3, 10), 'Python 3.10+ required'
root = Path.cwd()
env = root / '.venv'
py = env / 'bin/python'
assert not env.is_symlink(), 'Strata .venv must be a dedicated directory'
if not py.is_file() or (root / '.bundled-metal.json').is_file():
    venv.EnvBuilder(with_pip=True, symlinks=(os.name != "nt"), system_site_packages=(root / '.bundled-metal.json').is_file()).create(env)
prefix = subprocess.check_output([str(py), '-c', "import sys; print(sys.prefix if sys.prefix != sys.base_prefix else '')"], text=True).strip()
assert prefix and Path(prefix).resolve() == env.resolve(), 'Strata .venv is not isolated'
setup = root / ('engine/metal/setup_mac.py' if (root / 'terminal/serve/server.py').is_file() else 'metal/setup_mac.py')
os.execv(str(py), [str(py), '-u', str(setup), '--yes', '--setup', '--no-start', '--no-browser', '--vision', 'no', '--model', sys.argv[1], '--context', sys.argv[2], '--data-dir', sys.argv[3]])
"#;
        let mut local_args = Vec::new();
        let bootstrap = if let Some(input) = local {
            let (stage, data) = crate::local_model::stage(&root, &input)?;
            local_args = vec![
                root.to_string_lossy().into_owned(),
                stage.to_string_lossy().into_owned(),
                data.to_string_lossy().into_owned(),
                if model == "GEMMA3-1B" {
                    include_str!("../../../scripts/strata-gemma3-prepare.py")
                } else {
                    include_str!("local_setup.py")
                }
                .to_string(),
            ];
            crate::local_model::LOCAL_BOOTSTRAP
        } else {
            local_args.push(crate::strata_data_root(&root).to_string_lossy().into());
            default_bootstrap
        };
        let mut cmd = Command::new(&s.python);
        let context = s.metal_memory.context_for(self.memory_bytes).to_string();
        cmd.current_dir(&root)
            .args(["-u", "-c", bootstrap, model, &context])
            .args(local_args)
            .env("PYTHONUNBUFFERED", "1")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true);
        #[cfg(unix)]
        cmd.process_group(0);
        let mut child = cmd.spawn().map_err(|e| e.to_string())?;
        if let Some(out) = child.stdout.take() {
            pump(out, self.logs.clone());
        }
        if let Some(out) = child.stderr.take() {
            pump(out, self.logs.clone());
        }
        job.child = Some(child);
        job.local_reuse = local_reuse;
        job.status = "running".into();
        job.model = model.into();
        job.error = None;
        job.cancel_at = None;
        drop(job);
        push_log(
            &self.logs,
            format!(
                "[setup] Preparing {model}; local reuse: {local_reuse}; engine remains stopped"
            ),
        )
        .await;
        let studio = self.clone();
        let model = model.to_string();
        tokio::spawn(async move {
            studio.watch_preparation(root, model).await;
        });
        Ok(())
    }
    async fn watch_preparation(self: Arc<Self>, root: PathBuf, model: String) {
        loop {
            tokio::time::sleep(Duration::from_millis(300)).await;
            let mut job = self.preparation.lock().await;
            let cancelling = job.cancel_at.is_some();
            if job
                .cancel_at
                .is_some_and(|t| t.elapsed() > Duration::from_secs(8))
            {
                if let Some(c) = job.child.as_mut() {
                    kill_group(c, Signal::Kill);
                    let _ = c.start_kill();
                }
            }
            let exit = match job.child.as_mut() {
                Some(c) => c.try_wait(),
                None => return,
            };
            match exit {
                Ok(None) => continue,
                result => {
                    job.child.take();
                    job.cancel_at = None;
                    let success = matches!(result,Ok(Some(status)) if status.success());
                    if cancelling {
                        job.status = "cancelled".into();
                    } else if success {
                        let config = config_for(&root, &model);
                        let memory_settings = self.settings.read().await.metal_memory.clone();
                        let tuning = crate::metal_policy::apply_with_settings(
                            &config,
                            self.memory_bytes,
                            &memory_settings,
                        );
                        let info = inspect_config(&config, &root);
                        if let Err(e) = tuning {
                            job.status = "failed".into();
                            job.error = Some(e);
                        } else if info.usable() {
                            let mut s = self.settings.write().await;
                            let previous = std::mem::replace(&mut s.config, info.path);
                            s.remember_strata_config(&previous);
                            s.python = root.join(".venv/bin/python").to_string_lossy().into();
                            s.mock = false;
                            job.status = "completed".into();
                        } else {
                            job.status = "failed".into();
                            job.error = Some(
                                "Setup exited without a usable engine config; see logs".into(),
                            );
                        }
                    } else {
                        job.status = "failed".into();
                        job.error = Some(match result {
                            Ok(Some(status)) => format!("Setup exited: {status}"),
                            Err(e) => e.to_string(),
                            _ => "Setup failed".into(),
                        });
                    }
                    let status = job.status.clone();
                    drop(job);
                    push_log(&self.logs, format!("[setup] {status}")).await;
                    if let Err(e) = self.persist().await {
                        push_log(&self.logs, format!("[setup] Save failed: {e}")).await;
                    }
                    return;
                }
            }
        }
    }
    pub async fn cancel_preparation(&self) -> Result<(), String> {
        let mut job = self.preparation.lock().await;
        if job.cancel_at.is_none() {
            if let Some(c) = job.child.as_mut() {
                kill_group(c, Signal::Interrupt);
                job.cancel_at = Some(Instant::now());
                job.status = "cancelling".into();
            }
        }
        Ok(())
    }
    pub async fn shutdown(&self) -> Result<(), String> {
        self.shutdown_knowledge().await;
        self.stop().await?;
        let mut job = self.preparation.lock().await;
        if let Some(mut c) = job.child.take() {
            kill_group(&mut c, Signal::Terminate);
            if tokio::time::timeout(Duration::from_secs(8), c.wait())
                .await
                .is_err()
            {
                kill_group(&mut c, Signal::Kill);
                let _ = c.kill().await;
            }
        }
        Ok(())
    }
}
enum Signal {
    Interrupt,
    Terminate,
    Kill,
}
fn kill_group(child: &mut Child, signal: Signal) {
    #[cfg(unix)]
    if let Some(id) = child.id() {
        let code = match signal {
            Signal::Interrupt => libc::SIGINT,
            Signal::Terminate => libc::SIGTERM,
            Signal::Kill => libc::SIGKILL,
        };
        unsafe {
            libc::kill(-(id as i32), code);
        }
    }
    #[cfg(not(unix))]
    {
        let _ = signal;
        let _ = child.start_kill();
    }
}

#[cfg(test)]
mod tests {
    #[cfg(unix)]
    #[test]
    fn disk_destination_follows_canonical_runtime_parent() {
        let dir = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        std::fs::create_dir_all(dir.join("real/Strata")).unwrap();
        std::fs::create_dir_all(dir.join("links")).unwrap();
        std::os::unix::fs::symlink(dir.join("real/Strata"), dir.join("links/Strata")).unwrap();
        assert_eq!(
            super::capacity_path(&dir.join("links/Strata"), true),
            dir.join("real/Strata-data")
                .canonicalize()
                .unwrap_or_else(|_| dir.join("real").canonicalize().unwrap().join("Strata-data"))
        );
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn disk_budgets_distinguish_targets_boundaries_and_missing_samples() {
        let root = std::path::Path::new("/vol/runtime/Strata");
        let q = super::MODELS.iter().find(|m| m.id == "Q2_0").unwrap();
        assert_eq!(q.required_bytes(false), 112_000_000_000);
        assert_eq!(q.required_bytes(true), 45_600_000_000);
        let a = super::disk_plan(q, root, false, Some(112_000_000_000));
        assert_eq!(a.status, "sufficient");
        assert_eq!(a.shortfall_bytes, Some(0));
        assert_eq!(a.target, "/vol/runtime/Strata");
        let b = super::disk_plan(q, root, true, Some(45_599_999_999));
        assert_eq!(b.status, "insufficient");
        assert_eq!(b.shortfall_bytes, Some(1));
        assert_eq!(b.target, "/vol/runtime/Strata-data");
        let c = super::disk_plan(q, root, true, None);
        assert_eq!(c.status, "unknown");
        assert!(c.shortfall_bytes.is_none());
        let g = &super::MODELS[0];
        assert_eq!(g.required_bytes(true), 2_500_000_000);
        assert_eq!(
            super::disk_plan(g, root, true, Some(0)).shortfall_bytes,
            Some(2_500_000_000)
        );
    }

    use super::*;
    fn temp_root() -> PathBuf {
        let p = std::env::temp_dir().join(format!("strata-prepare-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&p).unwrap();
        p
    }
    #[test]
    fn split_layout_keeps_terminal_engine_and_gemma_paths_distinct() {
        let root = temp_root();
        let terminal = root.join("terminal");
        let engine = root.join("engine");
        std::fs::create_dir_all(terminal.join("serve")).unwrap();
        std::fs::create_dir_all(engine.join("metal")).unwrap();
        std::fs::write(terminal.join("serve/server.py"), "").unwrap();
        std::fs::write(engine.join("metal/setup_mac.py"), "").unwrap();
        assert_eq!(crate::strata_terminal_root(&root), terminal);
        assert_eq!(crate::strata_setup_path(&root), engine.join("metal/setup_mac.py"));
        let qwen = config_for(&root, "Q2_0");
        let gemma = config_for(&root, "GEMMA3-1B");
        assert_eq!(qwen, engine.join("strata-q2_0.json"));
        assert_eq!(gemma, root.join("strata-gemma3-1b.json"));
        for path in [qwen, gemma] {
            std::fs::write(path, r#"{"exe":"engine","args":[]}"#).unwrap();
        }
        assert_eq!(configs(&root).len(), 2);
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn configuration_inspection_distinguishes_invalid_and_missing_assets() {
        let root = temp_root();
        let path = root.join("strata-test.json");
        std::fs::write(&path, "{oops").unwrap();
        assert!(!inspect_config(&path, &root).valid);
        std::fs::write(
            &path,
            r#"{"exe":"build-metal/strata","args":[],"tokenizer":"pack/tokenizer"}"#,
        )
        .unwrap();
        let info = inspect_config(&path, &root);
        assert!(info.valid);
        assert!(!info.engine_exists);
        assert!(!info.tokenizer_exists);
        std::fs::create_dir_all(root.join("build-metal")).unwrap();
        std::fs::write(root.join("build-metal/strata"), "").unwrap();
        std::fs::create_dir_all(root.join("pack/tokenizer")).unwrap();
        std::fs::write(root.join("pack/tokenizer/vocab.json"), "{}").unwrap();
        let info = inspect_config(&path, &root);
        assert!(info.engine_exists && info.tokenizer_exists);
        std::fs::remove_dir_all(root).unwrap();
    }
    #[tokio::test]
    async fn download_requires_explicit_consent() {
        let s = Arc::new(Studio::new(PathBuf::new(), 8080));
        assert!(s
            .prepare("Q2_0", false)
            .await
            .unwrap_err()
            .contains("Confirm"));
        assert!(s
            .prepare("shell injection", true)
            .await
            .unwrap_err()
            .contains("Unsupported"));
        assert!(!s.preparation.lock().await.busy());
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn fixture(script: &str) -> (PathBuf, Arc<Studio>) {
        let root = temp_root();
        std::fs::create_dir_all(root.join("metal")).unwrap();
        std::fs::create_dir_all(root.join("serve")).unwrap();
        std::fs::create_dir_all(root.join(".venv/bin")).unwrap();
        std::fs::write(root.join("serve/server.py"), "").unwrap();
        std::fs::write(root.join("metal/setup_mac.py"), script).unwrap();
        let interpreter = std::env::var("STUDIO_TEST_PYTHON").unwrap_or("python3".into());
        let output = std::process::Command::new(interpreter)
            .args(["-c", "import sys; print(sys.executable)"])
            .output()
            .unwrap();
        let python = String::from_utf8(output.stdout).unwrap().trim().to_string();
        assert!(std::process::Command::new(&python)
            .args(["-m", "venv", "--without-pip"])
            .arg(root.join(".venv"))
            .status()
            .unwrap()
            .success());
        let s = Arc::new(Studio::new(root.clone(), 8080));
        (root, s)
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    async fn finished(s: &Studio) {
        tokio::time::timeout(Duration::from_secs(15), async {
            while s.preparation.lock().await.busy() {
                tokio::time::sleep(Duration::from_millis(40)).await;
            }
        })
        .await
        .unwrap();
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[tokio::test]
    async fn successful_setup_applies_config_without_starting_engine() {
        let (root,s)=fixture("import sys,json\nfrom pathlib import Path\nr=Path.cwd()\nassert '--no-start' in sys.argv and '--no-browser' in sys.argv and '--yes' in sys.argv\n(r/'tokenizer').mkdir()\n(r/'tokenizer/vocab.json').write_text('{}')\n(r/'engine').write_text('fixture')\n(r/'strata-q2_0.json').write_text(json.dumps({'exe':str(r/'engine'),'args':[],'tokenizer':str(r/'tokenizer'),'backend':'metal','model_name':'fixture'}))\nprint('fixture setup complete',flush=True)");
        assert!(s
            .prepare_with_capacity("Q2_0", true, |_| Some(0))
            .await
            .unwrap_err()
            .contains("space"));
        s.prepare_with_capacity("Q2_0", true, |_| Some(u64::MAX))
            .await
            .unwrap();
        finished(&s).await;
        assert_eq!(s.preparation.lock().await.status, "completed");
        assert!(s.settings.read().await.config.ends_with("strata-q2_0.json"));
        assert!(s.process.lock().await.child.is_none());
        std::fs::remove_dir_all(root).unwrap();
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[tokio::test]
    async fn preparation_and_repreparation_apply_memory_policy() {
        let (root, s) = fixture("import sys,json\nfrom pathlib import Path\nr=Path.cwd()\n(r/'context-argument').write_text(sys.argv[sys.argv.index('--context')+1])\n(r/'tokenizer').mkdir(exist_ok=True)\n(r/'tokenizer/vocab.json').write_text('{}')\n(r/'engine').write_text('fixture')\n(r/'strata-q2_0.json').write_text(json.dumps({'exe':str(r/'engine'),'args':['--max-context','65536'],'tokenizer':str(r/'tokenizer'),'backend':'metal','env':{'STRATA_METAL_STREAM':'1'}}))\n");
        for memory_settings in [
            crate::metal_policy::MemorySettings::default(),
            crate::metal_policy::MemorySettings {
                automatic: false,
                context: 4096,
                prompt_chunk: 128,
                keep_free_gb: 8,
            },
        ] {
            s.settings.write().await.metal_memory = memory_settings.clone();
            let context = memory_settings.context_for(s.memory_bytes);
            let chunk = if memory_settings.automatic {
                crate::metal_policy::profile(s.memory_bytes).prompt_chunk
            } else {
                memory_settings.prompt_chunk
            };
            for _ in 0..2 {
                s.prepare_with_capacity("Q2_0", true, |_| Some(u64::MAX))
                    .await
                    .unwrap();
                finished(&s).await;
                assert_eq!(s.preparation.lock().await.status, "completed");
                assert_eq!(
                    std::fs::read_to_string(root.join("context-argument")).unwrap(),
                    context.to_string()
                );
                let config: Value =
                    serde_json::from_slice(&std::fs::read(root.join("strata-q2_0.json")).unwrap())
                        .unwrap();
                assert_eq!(
                    config["args"],
                    json!(["--max-context", context.to_string()])
                );
                assert_eq!(
                    config["env"]["STRATA_METAL_PROMPT_CHUNK"],
                    chunk.to_string()
                );
                assert_eq!(config["env"]["STRATA_METAL_STREAM"], "1");
            }
        }
        std::fs::remove_dir_all(root).unwrap();
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[tokio::test]
    async fn cancellation_and_failure_preserve_existing_engine_config() {
        let (root, s) = fixture("import time\ntime.sleep(60)");
        s.settings.write().await.config = "existing-config.json".into();
        s.prepare_with_capacity("Q2_0", true, |_| Some(u64::MAX))
            .await
            .unwrap();
        assert!(s.start().await.unwrap_err().contains("preparation"));
        assert!(s
            .prepare_with_capacity("Q2_0", true, |_| Some(u64::MAX))
            .await
            .is_err());
        s.cancel_preparation().await.unwrap();
        finished(&s).await;
        assert_eq!(s.preparation.lock().await.status, "cancelled");
        assert_eq!(s.settings.read().await.config, "existing-config.json");
        std::fs::write(root.join("metal/setup_mac.py"), "raise SystemExit(7)").unwrap();
        s.prepare_with_capacity("Q2_0", true, |_| Some(u64::MAX))
            .await
            .unwrap();
        finished(&s).await;
        assert_eq!(s.preparation.lock().await.status, "failed");
        assert!(s.preparation.lock().await.error.is_some());
        assert_eq!(s.settings.read().await.config, "existing-config.json");
        std::fs::remove_dir_all(root).unwrap();
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[tokio::test]
    async fn shared_environment_is_never_used_for_setup_installation() {
        let (root, s) = fixture("from pathlib import Path; Path('must-not-run').touch()");
        let shared = root.join("shared-env");
        std::fs::rename(root.join(".venv"), &shared).unwrap();
        // Pointing the source tree at another environment must not let setup install into it.
        std::os::unix::fs::symlink(&shared, root.join(".venv")).unwrap();
        s.prepare_with_capacity("Q2_0", true, |_| Some(u64::MAX))
            .await
            .unwrap();
        finished(&s).await;
        assert_eq!(s.preparation.lock().await.status, "failed");
        assert!(!root.join("must-not-run").exists());
        std::fs::remove_file(root.join(".venv")).unwrap();
        std::fs::remove_dir_all(root).unwrap();
    }
}
