//! On-demand diagnostics for the selected engine. Never return paths or worker output.
use crate::{engine::Engine, native_gguf, photon, preparation, Settings};
use serde::Serialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::path::Path;

#[derive(Debug, Serialize)]
pub(crate) struct Issue {
    pub code: &'static str,
    pub field: &'static str,
    pub blocking: bool,
}

impl Issue {
    pub fn new(code: &'static str, field: &'static str) -> Self {
        Self {
            code,
            field,
            blocking: true,
        }
    }

    pub fn advisory(code: &'static str, field: &'static str) -> Self {
        Self {
            code,
            field,
            blocking: false,
        }
    }
}

// Bind the view to its inspected settings, including edits that keep the model name.
// This is a concurrency token. Backend verification is still mandatory at launch.
pub(crate) fn key(s: &Settings) -> String {
    let config = match s.engine {
        Engine::Strata => json!([s.strata_root, s.python, s.config, s.mock, s.metal_memory]),
        Engine::Photon => json!([
            s.photon_model,
            s.photon_chat_directory,
            s.photon_cpu,
            s.photon_python,
            s.photon_cpu_python,
            s.vllm.backend,
            s.vllm.executable,
            s.vllm.model
        ]),
        Engine::VllmApple => json!(s.vllm),
        Engine::MlxPrefix => json!(s.prefix_cache),
        Engine::Lfm3Omni => json!(s.omni),
    };
    crate::omni_runtime::digest_hex(&Sha256::digest(json!([s.engine, config]).to_string()))
}

fn file(value: &str) -> bool {
    let path = Path::new(value);
    path.is_absolute() && path.is_file()
}

fn directory(value: &str) -> bool {
    let path = Path::new(value);
    path.is_absolute() && path.is_dir()
}

fn private_folder(value: &str) -> bool {
    let path = Path::new(value);
    if !path.is_absolute() {
        return false;
    }
    match path.symlink_metadata() {
        Ok(meta) if meta.is_dir() => {
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                return meta.mode() & 0o077 == 0 && meta.uid() == unsafe { libc::geteuid() };
            }
            #[cfg(not(unix))]
            true
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => true,
        _ => false,
    }
}

/// Cheap, read-only prerequisite checks. No probing a Python environment, hashing
/// weights, creating directories, or writing configuration from here.
pub(crate) fn prerequisite(s: &Settings) -> Option<Issue> {
    let problem = match s.engine {
        Engine::Strata => {
            let root = Path::new(&s.strata_root);
            if !s.mock {
                let info = preparation::inspect_config(Path::new(&s.config), root);
                if !info.selectable {
                    return Some(Issue::new("config", "config"));
                }
                if native_gguf::Profile::from_backend(&info.backend).is_some() {
                    return None;
                }
            }
            if !crate::strata_terminal_root(root)
                .join("serve/server.py")
                .is_file()
            {
                Issue::new("server", "strataRoot")
            } else if !preparation::python_exists(Path::new(&s.python)) {
                Issue::new("python", "python")
            } else {
                return None;
            }
        }
        Engine::VllmApple => {
            let v = &s.vllm;
            let (root, source, evidence) = if v.ssd_persistence {
                (&v.ssd_root, "ssdRoot", "ssdEvidence")
            } else {
                (&v.root, "root", "evidence")
            };
            if !Path::new(root).join("vllm_apple/cli.py").is_file() {
                Issue::new("controller", source)
            } else if !directory(&v.model) {
                Issue::new("modelDir", "model")
            } else if !file(&v.python) {
                Issue::new("python", "python")
            } else if !file(&v.executable) {
                Issue::new("executable", "executable")
            } else if (v.ssd_persistence || !v.launch_evidence().is_empty())
                && !file(v.launch_evidence())
            {
                Issue::new("evidence", evidence)
            } else if v.validate_paths().is_err() {
                Issue::new("profile", source)
            } else {
                return None;
            }
        }
        Engine::MlxPrefix => {
            let p = &s.prefix_cache;
            if !directory(&p.model) {
                Issue::new("modelDir", "model")
            } else if !file(&p.python) {
                Issue::new("python", "python")
            } else if !directory(&p.runtime_dir)
                || !crate::prefix_engine::RUNTIME_FILES
                    .iter()
                    .all(|name| Path::new(&p.runtime_dir).join(name).is_file())
            {
                Issue::new("scripts", "runtimeDir")
            } else if !file(&p.store_executable) {
                Issue::new("store", "storeExecutable")
            } else if !private_folder(&p.cache_root) {
                Issue::new("cache", "cacheRoot")
            } else if !file(&p.evidence) {
                Issue::new("evidence", "evidence")
            } else {
                return None;
            }
        }
        Engine::Lfm3Omni => {
            let o = &s.omni;
            if !directory(&o.runtime_dir)
                || !["llama", "llama-server"]
                    .iter()
                    .any(|name| Path::new(&o.runtime_dir).join(name).is_file())
            {
                Issue::new("omniRuntime", "runtimeDir")
            } else if !file(&o.model) {
                Issue::new("gguf", "model")
            } else if !file(&o.projector) {
                Issue::new("projector", "projector")
            } else if !private_folder(&o.media_root) {
                Issue::new("media", "mediaRoot")
            } else if !file(&o.evidence) {
                Issue::new("evidence", "evidence")
            } else if !file("/opt/homebrew/bin/ffmpeg") || !file("/opt/homebrew/bin/ffprobe") {
                Issue::new("ffmpeg", "")
            } else {
                return None;
            }
        }
        Engine::Photon => {
            if photon::interpreter(s).is_none() {
                Issue::new("python", "python")
            } else if photon::selected(s) == photon::CONTEXT_MODEL && s.photon_cpu {
                Issue::new("mlxOnly", "photonRuntime")
            } else if matches!(photon::selected(s), photon::MODEL | photon::CONTEXT_MODEL)
                && !photon::reader_files_present(&photon::resources())
            {
                Issue::new("reader", "")
            } else {
                return None;
            }
        }
    };
    Some(problem)
}

/// Run a preflight in its own process group and reap it on stop or timeout.
pub(crate) async fn probe(
    mut command: tokio::process::Command,
    stop: Option<&mut tokio::sync::watch::Receiver<()>>,
    limit: std::time::Duration,
    timeout_message: &'static str,
) -> Result<std::process::Output, String> {
    use std::process::Stdio;
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(unix)]
    command.process_group(0);
    let child = command.spawn().map_err(|e| e.to_string())?;
    #[cfg(unix)]
    let group = child.id();
    let mut output = std::pin::pin!(child.wait_with_output());
    let cancelled = async {
        match stop {
            Some(stop) => {
                let _ = stop.changed().await;
            }
            None => std::future::pending::<()>().await,
        }
    };
    let failure = tokio::select! {
        biased;
        _ = cancelled => crate::ENGINE_START_CANCELLED,
        result = tokio::time::timeout(limit, &mut output) => {
            match result {
                Ok(output) => return output.map_err(|e| e.to_string()),
                Err(_) => timeout_message,
            }
        }
    };
    #[cfg(unix)]
    if let Some(group) = group {
        // Only signal the process group created by this probe.
        unsafe {
            libc::kill(-(group as i32), libc::SIGKILL);
        }
        let _ = tokio::time::timeout(std::time::Duration::from_secs(2), &mut output).await;
    }
    Err(failure.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LaunchSelection, Studio, MODEL_SELECTION_CHANGED};

    #[tokio::test]
    async fn missing_paths_are_actionable_and_do_not_expose_settings() {
        let studio = Studio::new(std::env::temp_dir(), 0);
        for (engine, field) in [
            (Engine::Strata, "config"),
            (Engine::VllmApple, "root"),
            (Engine::MlxPrefix, "model"),
            (Engine::Lfm3Omni, "runtimeDir"),
            (Engine::Photon, "python"),
        ] {
            let mut settings = Settings::default();
            settings.engine = engine;
            settings.mock = false;
            let missing = "/missing-private-workspace/secret";
            settings.config = missing.into();
            settings.vllm.root = missing.into();
            settings.prefix_cache.model = missing.into();
            settings.omni.runtime_dir = missing.into();
            settings.photon_python = missing.into();
            *studio.settings.write().await = settings;
            let result = studio.engine_choices().await;
            assert_eq!(result["issue"]["field"], field, "{engine:?}");
            assert_eq!(result["issue"]["blocking"], true);
            assert!(!result["issue"].to_string().contains(missing));
            assert!(studio.process.lock().await.child.is_none());
        }
    }

    #[test]
    fn launch_rechecks_files_and_same_model_setting_changes() {
        let dir = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        std::fs::create_dir(&dir).unwrap();
        let python = dir.join("python");
        std::fs::write(&python, "").unwrap();
        let mut s = Settings::default();
        s.engine = Engine::Photon;
        s.photon_cpu = true;
        s.photon_cpu_python = python.to_string_lossy().into();
        let launch = LaunchSelection {
            engine: s.engine,
            model: photon::MODEL.into(),
            mock: None,
            launch_key: Some(key(&s)),
        };
        s.language = "ja".into();
        launch.validate(&s).unwrap();
        s.photon_chat_directory = "changed".into();
        assert_eq!(launch.validate(&s).unwrap_err(), MODEL_SELECTION_CHANGED);
        s.photon_chat_directory.clear();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(launch.validate(&s).unwrap_err(), MODEL_SELECTION_CHANGED);
    }

    #[test]
    fn fixing_one_path_reveals_the_next_without_creating_directories() {
        let dir = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        std::fs::create_dir(&dir).unwrap();
        let file = dir.join("llama");
        std::fs::write(&file, "").unwrap();
        let mut s = Settings::default();
        s.engine = Engine::Lfm3Omni;
        s.omni.runtime_dir = dir.to_string_lossy().into();
        assert!(s.omni.valid_draft());
        assert!(!s.omni.valid());
        assert_eq!(prerequisite(&s).unwrap().code, "gguf");
        s.omni.model = file.to_string_lossy().into();
        assert_eq!(prerequisite(&s).unwrap().code, "projector");
        s.omni.projector = s.omni.model.clone();
        s.omni.media_root = dir.join("unused").to_string_lossy().into();
        assert_eq!(prerequisite(&s).unwrap().code, "evidence");
        assert!(!dir.join("unused").exists());
        s.engine = Engine::MlxPrefix;
        s.prefix_cache.model = s.omni.runtime_dir.clone();
        s.prefix_cache.python = s.omni.model.clone();
        assert_eq!(prerequisite(&s).unwrap().code, "scripts");
        s.prefix_cache.runtime_dir = s.omni.runtime_dir.clone();
        for name in crate::prefix_engine::RUNTIME_FILES {
            std::fs::write(dir.join(name), "").unwrap();
        }
        s.prefix_cache.store_executable = s.prefix_cache.python.clone();
        s.prefix_cache.cache_root = dir.join("cache").to_string_lossy().into();
        assert_eq!(prerequisite(&s).unwrap().code, "evidence");
        assert!(!dir.join("cache").exists());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
