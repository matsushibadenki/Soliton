//! Reviewed execution profiles for discovery. Launch-time qualification remains authoritative.
use super::{native_gguf, preparation::ConfigInfo, Settings};
use crate::engine::Engine;
use serde_json::{json, Value};
use std::{fs, io::Read, path::Path};

const INKLING_MODEL: &str = "Inkling 2 Mini AD-IQ3_S";
const RWKV_MODEL: &str = "RWKV7-G1m 1.5B Q6_K";
const QWEN_MODEL: &str = "Qwen3.8-Flash-Next";

fn strata_model(config: &ConfigInfo) -> Option<&'static str> {
    match config.backend.as_str() {
        native_gguf::INKLING_BACKEND => Some(INKLING_MODEL),
        native_gguf::RWKV_BACKEND => Some(RWKV_MODEL),
        "strata-gemma3-metal" => Some("Gemma 3 1B IT"),
        _ if config.model.to_ascii_lowercase().starts_with("qwen3.8-flash-next") => Some(QWEN_MODEL),
        _ => None,
    }
}

pub(crate) fn inventory(
    s: &Settings,
    config: &ConfigInfo,
    memory_bytes: Option<u64>,
    native_running: Option<(native_gguf::Profile, Option<&str>)>,
    ready: bool,
) -> Value {
    let strata = crate::strata_terminal_root(Path::new(&s.strata_root))
        .join("serve/server.py")
        .is_file()
        && Path::new(&s.python).is_file();
    let mlx = s.vllm.backend == "mlx_lm" && s.vllm.validate_paths().is_ok();
    let omni = Path::new(&s.omni.runtime_dir)
        .join("llama-server")
        .is_file();
    let prefix = Path::new(&s.prefix_cache.store_executable).is_file()
        && Path::new(&s.prefix_cache.python).is_file()
        && Path::new(&s.prefix_cache.runtime_dir).is_dir();
    let media_evidence = Path::new(&s.omni.evidence).is_file();
    let profile = |model: &str,
                   task,
                   engine,
                   setup,
                   context: Option<u32>,
                   output: Option<u32>,
                   runtime| {
        // File presence is inexpensive to inspect. Identity and expiry are checked on launch.
        let evidence = match setup {
            "mlx" => Some(Path::new(s.vllm.launch_evidence()).is_file()),
            "ssd" => Some(Path::new(&s.prefix_cache.evidence).is_file()),
            "media" => Some(media_evidence),
            "voice" => Some(media_evidence && Path::new(&s.omni.realtime_evidence).is_file()),
            _ => None,
        };
        let version = match (setup, model) {
            ("mlx", "Gemma 3 1B IT") => Some("MLX-LM 0.32.0"),
            ("mlx", "Gemma 2 2B") => Some("MLX-LM 0.32.2"),
            _ => None,
        };
        json!({ "model": model, "task": task, "engine": engine, "setup": setup, "context": context,
            "output": output, "runtime": runtime, "evidence": evidence, "version": version })
    };
    let native_supported = cfg!(all(target_os = "macos", target_arch = "aarch64"))
        && memory_bytes.is_some_and(|bytes| bytes >= native_gguf::MIN_MEMORY_BYTES);
    let native_profile = |model, engine, setup, backend| {
        let kind = native_gguf::Profile::from_backend(backend);
        let paths = native_supported
            && config.backend == backend
            && config.valid
            && config.engine_exists
            && config.tokenizer_exists;
        let mut row = profile(
            model,
            "text",
            engine,
            setup,
            Some(native_gguf::CONTEXT as u32),
            None,
            paths,
        );
        row["experimental"] = json!(true);
        let running = native_running.filter(|(profile, _)| Some(*profile) == kind);
        row["running"] = json!(running.is_some());
        if let Some((_, Some(release))) = running {
            row["version"] = json!(format!("llama.cpp {release}"));
        }
        row["supported"] = json!(native_supported);
        row
    };
    let mut profiles = [
        profile(
            "Gemma 3 1B IT",
            "text",
            "Strata",
            "strata",
            Some(2048),
            None,
            strata
        ),
        profile(
            "Gemma 3 1B IT",
            "text",
            "vLLM-Apple / MLX LM",
            "mlx",
            Some(512),
            None,
            mlx
        ),
        profile(
            "Gemma 2 2B",
            "text",
            "vLLM-Apple / MLX LM",
            "mlx",
            Some(4096),
            None,
            mlx
        ),
        profile(
            "Gemma 2 2B",
            "text",
            "MLX SSD",
            "ssd",
            Some(512),
            Some(128),
            prefix
        ),
        profile(
            "LFM3-Omni-2B",
            "text",
            "LFM3-Omni",
            "media",
            Some(4096),
            None,
            omni
        ),
        profile(
            "LFM3-Omni-2B",
            "media",
            "LFM3-Omni",
            "media",
            Some(4096),
            None,
            omni
        ),
        profile(
            "LFM3-Omni-2B",
            "voice",
            "LFM3-Omni",
            "voice",
            Some(4096),
            None,
            omni
        ),
        {
            let mut row = profile(crate::photon::MODEL, "dispatch", if s.photon_cpu { "Photon / CPU" } else { "Photon-apple" }, "photon", None, None,
                crate::photon::interpreter(s).is_some() && crate::photon::resources().join("studio_worker.py").is_file());
            row["experimental"] = json!(true);
            row["selected"] = json!(s.engine == Engine::Photon && crate::photon::selected(s) == crate::photon::MODEL);
            row["running"] = json!(row["selected"] == true && ready);
            row
        },
        native_profile(
            INKLING_MODEL,
            "Inkling Metal",
            "inkling",
            native_gguf::INKLING_BACKEND
        ),
        native_profile(
            RWKV_MODEL,
            "RWKV-7 Metal",
            "rwkv7",
            native_gguf::RWKV_BACKEND
        ),
        profile(
            QWEN_MODEL,
            "text",
            "Strata",
            "shards",
            None,
            None,
            strata
        )
    ];
    if s.engine == Engine::Strata && !s.mock {
        if let Some(model) = strata_model(config) {
            if let Some(row) = profiles.iter_mut().find(|row| {
                row["model"] == model
                    && matches!(row["setup"].as_str(), Some("strata" | "shards" | "inkling" | "rwkv7"))
            }) {
                row["selected"] = json!(true);
                if matches!(row["setup"].as_str(), Some("strata" | "shards")) {
                    row["running"] = json!(ready);
                }
            }
        }
    }
    json!(profiles)
}

/// Resolve selectable profiles on demand. The library catalogue also describes
/// models that could be installed, and must never be used as the launch list.
impl crate::Studio {
    pub(crate) async fn engine_choices(&self) -> Value {
        let settings = self.settings.read().await.clone();
        use crate::launch::Issue;
        let launch_key = crate::launch::key(&settings);
        let mut issue = crate::launch::prerequisite(&settings);
        let mut configs = Vec::new();
        let mut models = Vec::new();
        let mut custom = None;
        let mut configured = Vec::new();
        let mut include = |setup: &str, model: &str| {
            let entry = json!({"setup":setup,"model":model});
            if !models.contains(&entry) {
                models.push(entry);
            }
        };
        match settings.engine {
            Engine::Strata => {
                configs = self.selectable_strata_configs(&settings).await;
                if issue.is_none() && !settings.mock && !configs.iter().any(|c| c.path == settings.config) {
                    issue = Some(Issue::new("config", "config"));
                }
                for config in &configs {
                    if let Some(model) = strata_model(config) {
                        let setup = match model {
                            INKLING_MODEL => "inkling",
                            RWKV_MODEL => "rwkv7",
                            QWEN_MODEL => "shards",
                            _ => "strata",
                        };
                        include(setup, model);
                    } else {
                        let model = if config.model.trim().is_empty() {
                            Path::new(&config.path).file_stem().and_then(|s| s.to_str()).unwrap_or(&config.path)
                        } else { &config.model };
                        if !configured.iter().any(|row: &Value| row["model"] == model) {
                            configured.push(json!({"model":model, "task":"text", "engine":"Strata",
                                "setup":"strataConfig","context":null,"output":null,"runtime":true,
                                "evidence":null,"version":null}));
                        }
                        if config.path == settings.config && !settings.mock {
                            if let Some(row) = configured.iter_mut().find(|row| row["model"] == model) {
                                row["selected"] = json!(true);
                            }
                        }
                    }
                }
            }
            Engine::Photon => {
                let (reader, chats) = tokio::join!(crate::photon::reader_available(&settings), crate::photon::chat_profiles(&settings));
                if issue.is_none() {
                    use crate::photon::{selected, MODEL, CONTEXT_MODEL};
                    issue = match selected(&settings) {
                        MODEL | CONTEXT_MODEL if !reader => Some(Issue::new(
                            if settings.photon_cpu { "torch" } else { "mlx" }, "python")),
                        CONTEXT_MODEL if !crate::photon::context_available(&settings) =>
                            Some(Issue::new("reader", "")),
                        MODEL | CONTEXT_MODEL => None,
                        id if !chats.iter().any(|chat| chat.path == id) =>
                            Some(Issue::new("chat", "photonChatDirectory")),
                        _ => None,
                    };
                }
                for chat in chats {
                    configured.push(json!({"model":chat.path,"selected":chat.path == settings.photon_model,
                        "task":"text","engine":crate::photon::chat_backend(&settings),"setup":"photonChat","context":chat.context,
                        "output":null,"runtime":true,"version":null,"evidence":null}));
                }
                if reader {
                    include("photon", crate::photon::MODEL);
                    if crate::photon::context_available(&settings) {
                        configured.push(json!({"model":crate::photon::CONTEXT_MODEL,
                            "selected":settings.photon_model == crate::photon::CONTEXT_MODEL,
                            "task":"text","engine":"Soliton / PHOTON", "setup":"photonContext",
                            "experimental":true, "context":crate::photon::CONTEXT, "output":null,
                            "runtime":true,"version":null,"evidence":null}));
                    }
                }
            }
            Engine::VllmApple if issue.is_none() => {
                let path = Path::new(&settings.vllm.model);
                let inspection = crate::vllm_inspect::inspect_profile(&settings.vllm).await;
                if inspection.as_ref().is_ok_and(|i| i.runnable) {
                    match (settings.vllm.backend.as_str(), mlx_model(path)) {
                        ("mlx_lm", Some(model)) => include("mlx", model),
                        (backend, _) => {
                            if let Some(model) = path.file_name().and_then(|s| s.to_str()) {
                                let setup = if backend == "mlx_lm" { "mlx" } else { "vllmMetal" };
                                custom = Some(json!({"model":model,"setup":setup,"engine":"vLLM-Apple",
                                    "task":"text","runtime":true,"context":settings.vllm.context,
                                    "evidence":true,"output":null,"version":null}));
                            }
                        }
                    }
                } else {
                    // Unverified profiles can still be launched through the daemon's own checks.
                    let evidence = if settings.vllm.ssd_persistence { "ssdEvidence" } else { "evidence" };
                    issue = Some(match inspection.as_ref().map(|i| i.reason.as_str()) {
                        Ok("unverified") => Issue::advisory("unverified", evidence),
                        Ok("evidence_identity_mismatch") => Issue::new("evidence_identity_mismatch", evidence),
                        Ok("evidence_expired") => Issue::new("evidence_expired", evidence),
                        Ok("evidence_limit_exceeded") => Issue::new("evidence_limit_exceeded", "context"),
                        Ok("evidence_corrupt") => Issue::new("evidence_corrupt", evidence),
                        Ok("evidence_permissions") => Issue::new("evidence_permissions", evidence),
                        Ok("backend_fingerprint_failed") => Issue::advisory("backend_fingerprint_failed", "executable"),
                        Ok("architecture_unsupported") => Issue::new("architecture_unsupported", "model"),
                        Ok("model_memory_budget") => Issue::new("model_memory_budget", "model"),
                        _ => Issue::advisory("inspection_failed", "executable"),
                    });
                }
            }
            Engine::MlxPrefix if issue.is_none() => {
                if mlx_model(Path::new(&settings.prefix_cache.model)) != Some("Gemma 2 2B") {
                    issue = Some(Issue::new("gemma2", "model"));
                } else if settings.prefix_cache.command(18082, &uuid::Uuid::new_v4().to_string()).await.is_ok() {
                    include("ssd", "Gemma 2 2B");
                } else {
                    issue = Some(Issue::new("qualification", "evidence"));
                }
            }
            Engine::Lfm3Omni if issue.is_none() => {
                let omni = settings.omni;
                let verified = tokio::task::spawn_blocking(move || {
                    let identity = omni.verify().ok()?;
                    Some(omni.verify_realtime(&identity).is_ok())
                }).await.ok().flatten();
                if let Some(voice) = verified {
                    include("media", "LFM3-Omni-2B");
                    if voice { include("voice", "LFM3-Omni-2B"); }
                } else {
                    issue = Some(Issue::new("qualification", "evidence"));
                }
            }
            _ => {}
        }
        json!({"engine":settings.engine,"configs":configs,"models":models,"custom":custom,
            "configured":configured,"launchKey":launch_key,"issue":issue})
    }
}

pub(crate) fn library_model(inspection: &Value, compatibility: &Value) -> Option<&'static str> {
    if inspection["backend"] == native_gguf::INKLING_BACKEND {
        return Some(INKLING_MODEL);
    }
    if inspection["backend"] == native_gguf::RWKV_BACKEND {
        return Some(RWKV_MODEL);
    }
    if inspection["model"] == "GEMMA3-1B" || inspection["backend"] == "strata-gemma3-metal" {
        return Some("Gemma 3 1B IT");
    }
    if inspection["model"]
        .as_str()
        .is_some_and(|id| {
            id.to_ascii_lowercase().starts_with("qwen3.8-flash-next")
                || super::preparation::MODELS.iter().any(|m| m.id == id)
        })
    {
        return Some(QWEN_MODEL);
    }
    if let Some(rows) = compatibility["candidates"].as_array() {
        for (engine, model) in [
            (native_gguf::Profile::Rwkv7.name(), RWKV_MODEL),
            (native_gguf::Profile::Inkling.name(), INKLING_MODEL),
            ("LFM3-Omni", "LFM3-Omni-2B"),
            ("Photon-apple", crate::photon::MODEL),
        ] {
            if rows.iter().any(|r| r == engine) { return Some(model); }
        }
    }
    match compatibility["reviewedLayout"].as_str() {
        Some("Gemma 2 2B") => Some("Gemma 2 2B"),
        Some("Gemma 3 1B IT") => Some("Gemma 3 1B IT"),
        _ => None,
    }
}

fn mlx_model(directory: &Path) -> Option<&'static str> {
    let config = directory.join("config.json");
    if !fs::metadata(&config).ok()?.is_file() {
        return None;
    }
    let mut bytes = Vec::new();
    fs::File::open(config)
        .ok()?
        .take(65537)
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.len() > 65536 {
        return None;
    }
    let config: Value = serde_json::from_slice(&bytes).ok()?;
    mlx_layout(&config)
}

pub(crate) fn mlx_layout(config: &Value) -> Option<&'static str> {
    match (
        config["model_type"].as_str()?,
        config["hidden_size"].as_u64()?,
        config["num_hidden_layers"].as_u64()?,
    ) {
        ("gemma2", 2304, 26) => Some("Gemma 2 2B"),
        ("gemma3_text", 1152, 26) => Some("Gemma 3 1B IT"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn user_defined_strata_config_appears_only_while_runnable() {
        let root = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        fs::create_dir_all(root.join("serve")).unwrap();
        for path in ["serve/server.py", "runner", "vocab.json"] {
            fs::write(root.join(path), "").unwrap();
        }
        let config = root.join("strata-user.json");
        fs::write(&config, json!({"backend":"metal","model_name":"Future text model",
            "exe":"runner","args":[],"tokenizer":"."}).to_string()).unwrap();
        let studio = crate::Studio::new(root.clone(), 0);
        {
            let mut settings = studio.settings.write().await;
            settings.python = root.join("runner").to_str().unwrap().into();
            settings.config = config.to_str().unwrap().into();
            settings.mock = false;
        }
        let choices = studio.engine_choices().await;
        assert_eq!(choices["configured"][0]["model"], "Future text model");
        assert_eq!(choices["configured"][0]["selected"], true);
        fs::remove_file(root.join("runner")).unwrap();
        assert_eq!(studio.engine_choices().await["configured"], json!([]));
        fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn vllm_launch_diagnostic_preserves_evidence_identity_error() {
        use std::os::unix::fs::PermissionsExt;

        let root = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        fs::create_dir_all(root.join("vllm_apple")).unwrap();
        fs::write(root.join("vllm_apple/cli.py"), "").unwrap();
        let probe = root.join("python");
        fs::write(
            &probe,
            "#!/bin/sh\nexec /usr/bin/printf '%s' '{\"detail\":\"architecture evidence identity mismatch\"}'\n",
        ).unwrap();
        fs::set_permissions(&probe, fs::Permissions::from_mode(0o700)).unwrap();
        let evidence = root.join("qualification.json");
        fs::write(&evidence, "{}").unwrap();
        let studio = crate::Studio::new(root.clone(), 0);
        {
            let mut settings = studio.settings.write().await;
            settings.engine = Engine::VllmApple;
            settings.vllm.root = root.to_string_lossy().into();
            settings.vllm.model = settings.vllm.root.clone();
            settings.vllm.python = probe.to_string_lossy().into();
            settings.vllm.executable = settings.vllm.python.clone();
            settings.vllm.evidence = evidence.to_string_lossy().into();
        }
        let choices = studio.engine_choices().await;
        assert_eq!(choices["issue"], json!({
            "code": "evidence_identity_mismatch", "field": "evidence", "blocking": true
        }));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn inkling_is_discoverable_before_configuration_and_matches_library() {
        let settings = Settings::default();
        let config = super::super::preparation::inspect_config(Path::new(""), Path::new(""));
        let profiles = inventory(&settings, &config, None, None, false);
        let profile = profiles
            .as_array()
            .unwrap()
            .iter()
            .find(|profile| profile["model"] == INKLING_MODEL)
            .expect("Inkling profile must be discoverable");
        assert_eq!(profile["context"], native_gguf::CONTEXT);
        assert_eq!(profile["runtime"], false);
        assert_eq!(profile["running"], false);
        assert_eq!(profile["experimental"], true);
        assert_eq!(
            library_model(
                &json!({"backend": native_gguf::INKLING_BACKEND}), &Value::Null
            ),
            profile["model"].as_str()
        );
    }
}
