//! Engine-specific configuration. Documents, API streaming and telemetry stay in Studio.
use serde::{Deserialize, Serialize};
use std::path::Path;
use tokio::process::Command;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Engine {
    #[default]
    Strata,
    VllmApple,
    Lfm3Omni,
    MlxPrefix,
    Photon,
}
impl Engine {
    pub fn label(self) -> &'static str {
        match self {
            Self::Photon => "Photon-apple",
            Self::Strata => "Strata",
            Self::VllmApple => "vLLM-Apple",
            Self::Lfm3Omni => "LFM3-Omni",
            Self::MlxPrefix => "MLX SSD",
        }
    }
}
#[derive(Debug)]
pub(crate) enum SwitchError {
    Configuration(String),
    Qualification(String),
}

impl From<String> for SwitchError {
    fn from(message: String) -> Self {
        Self::Configuration(message)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct VllmSettings {
    pub root: String,
    pub python: String,
    pub model: String,
    pub backend: String,
    pub executable: String,
    pub evidence: String,
    pub context: u32,
    pub mps_fallback: Option<bool>,
    /// Zero preserves the backend default; nonzero requires qualified MLX evidence.
    #[serde(rename = "kvCacheMiB")]
    pub kv_cache_mib: u32,
    #[serde(rename = "allocatorCacheMiB")]
    pub allocator_cache_mib: u32,
    pub ssd_persistence: bool,
    pub ssd_root: String,
    pub ssd_evidence: String,
}
impl Default for VllmSettings {
    fn default() -> Self {
        Self {
            root: String::new(),
            python: "python3".into(),
            model: String::new(),
            backend: "mlx_lm".into(),
            executable: String::new(),
            evidence: String::new(),
            context: 1024,
            mps_fallback: None,
            kv_cache_mib: 0,
            allocator_cache_mib: 0,
            ssd_persistence: false,
            ssd_root: String::new(),
            ssd_evidence: String::new(),
        }
    }
}
impl VllmSettings {
    pub fn valid(&self) -> bool {
        matches!(self.backend.as_str(), "mlx_lm" | "vllm_metal")
            && (1..=131072).contains(&self.context)
            && (self.kv_cache_mib == 0
                || ((64..=4096).contains(&self.kv_cache_mib)
                    && self.backend == "mlx_lm"
                    && !self.evidence.is_empty()))
            && (self.allocator_cache_mib == 0
                || ((64..=4096).contains(&self.allocator_cache_mib)
                    && self.kv_cache_mib != 0
                    && self.backend == "mlx_lm"
                    && !self.evidence.is_empty()))
            && (!self.ssd_persistence
                || (self.backend == "mlx_lm"
                    && self.context == 4096
                    && self.kv_cache_mib == 1536
                    && self.allocator_cache_mib == 512
                    && !self.ssd_root.is_empty()
                    && !self.ssd_evidence.is_empty()))
            && [
                &self.root,
                &self.python,
                &self.model,
                &self.executable,
                &self.evidence,
                &self.ssd_root,
                &self.ssd_evidence,
            ]
            .iter()
            .all(|s| s.len() <= 4096 && !s.contains('\0'))
    }
    fn launch_root(&self) -> &str {
        if self.ssd_persistence {
            &self.ssd_root
        } else {
            &self.root
        }
    }

    pub(crate) fn launch_evidence(&self) -> &str {
        if self.ssd_persistence {
            &self.ssd_evidence
        } else {
            &self.evidence
        }
    }

    pub fn validate_paths(&self) -> Result<(), String> {
        let root = Path::new(self.launch_root());
        if self.ssd_persistence
            && (self.ssd_root.trim().is_empty() || self.ssd_evidence.trim().is_empty())
        {
            return Err("Set the SSD controller folder and SSD qualification JSON in engine settings".into());
        }
        if !self.valid() {
            return Err(if self.ssd_persistence {
                "Check the MLX LM profile: 4096 context, 1536 MiB KV, 512 MiB allocator cache and qualification evidence"
            } else {
                "Check the backend, context and cache budgets in vLLM-Apple settings"
            }.into());
        }
        if !root.join("vllm_apple/cli.py").is_file() {
            return Err(if self.ssd_persistence {
                "The SSD controller folder must contain vllm_apple/cli.py"
            } else {
                "Select a vLLM-Apple source directory containing vllm_apple/cli.py"
            }.into());
        }
        if self.ssd_persistence
            && (!root.is_absolute()
                || !root.join("vllm_apple/mlx_ssd_settings.py").is_file()
                || Path::new(&self.root)
                    .join("vllm_apple/mlx_ssd_settings.py")
                    .is_file())
        {
            return Err(
                "Select a staged SSD controller and a separate ordinary MLX controller".into(),
            );
        }
        // Local artifacts only: never implicitly download a model from a Hub ID.
        if !Path::new(&self.model).is_absolute() || !Path::new(&self.model).is_dir() {
            return Err("Select an existing absolute local model directory for vLLM-Apple".into());
        }
        if !Path::new(&self.python).is_absolute()
            || !Path::new(&self.python).is_file()
            || !Path::new(&self.executable).is_absolute()
            || !Path::new(&self.executable).is_file()
        {
            return Err(
                "Select absolute Python and backend executable paths for vLLM-Apple".into(),
            );
        }
        let evidence = Path::new(self.launch_evidence());
        if !self.launch_evidence().is_empty() && (!evidence.is_absolute() || !evidence.is_file()) {
            return Err("Select an existing absolute qualification evidence JSON path".into());
        }
        Ok(())
    }
    fn cache_environment(&self, command: &mut Command) {
        // Bind the certified environment to inspection and launch without changing global settings.
        if let Some(enabled) = self.mps_fallback {
            command.env(
                "PYTORCH_ENABLE_MPS_FALLBACK",
                if enabled { "1" } else { "0" },
            );
        }
        // Bind explicit policy to both inspection and launch; never inherit a hidden cap.
        command.env_remove("VLLM_APPLE_KV_CACHE_MIB");
        command.env_remove("VLLM_APPLE_ALLOCATOR_CACHE_MIB");
        if self.allocator_cache_mib != 0 {
            command.env(
                "VLLM_APPLE_ALLOCATOR_CACHE_MIB",
                self.allocator_cache_mib.to_string(),
            );
        }
        if self.kv_cache_mib != 0 {
            command.env("VLLM_APPLE_KV_CACHE_MIB", self.kv_cache_mib.to_string());
        }
    }
    pub fn inspection_command(&self) -> Result<Command, String> {
        self.validate_paths()?;
        let mut cmd = Command::new(&self.python);
        cmd.current_dir(self.launch_root()).args([
            "-u",
            "-m",
            "vllm_apple",
            "inspect-model",
            &self.model,
            "--backend",
            &self.backend,
            "--backend-executable",
            &self.executable,
            "--max-model-len",
            &self.context.to_string(),
            "--max-concurrent-requests",
            "1",
        ]);
        if !self.launch_evidence().is_empty() {
            cmd.args(["--architecture-evidence", self.launch_evidence()]);
        }
        self.cache_environment(&mut cmd);
        Ok(cmd)
    }
    pub fn command(&self, port: u16, backend_port: u16, key: &str) -> Result<Command, String> {
        self.validate_paths()?;
        let mut cmd = Command::new(&self.python);
        cmd.current_dir(self.launch_root())
            // Inject the private token in-process, never into OS command-line arguments.
            .args(["-u", "-c", "import os,sys; from vllm_apple.cli import main; sys.exit(main(sys.argv[1:]+['--session-token',os.environ.pop('SOLITON_ENGINE_TOKEN')]))", "serve", &self.model,
                "--host", "127.0.0.1", "--port", &port.to_string(),
                "--backend-port", &backend_port.to_string(), "--backend-kind", &self.backend,
                "--backend-executable", &self.executable, "--max-concurrent-requests", "1",
                "--shutdown-grace-period", "1"])
            .env("SOLITON_ENGINE_TOKEN", key);
        cmd.args(["--max-model-len", &self.context.to_string()]);
        if !self.launch_evidence().is_empty() {
            cmd.args([
                "--architecture-evidence",
                self.launch_evidence(),
                "--disable-metal-tuning",
            ]);
        }
        self.cache_environment(&mut cmd);
        Ok(cmd)
    }
}

#[cfg(test)]
mod environment_tests {
    use super::*;
    #[test]
    fn explicit_mps_environment_and_legacy_inheritance() {
        let mut settings = VllmSettings::default();
        for value in [None, Some(true), Some(false)] {
            settings.mps_fallback = value;
            let mut command = Command::new("python");
            settings.cache_environment(&mut command);
            let found = command
                .as_std()
                .get_envs()
                .find(|(k, _)| *k == "PYTORCH_ENABLE_MPS_FALLBACK")
                .map(|(_, v)| v.unwrap().to_str().unwrap().to_owned());
            assert_eq!(
                found,
                value.map(|v| if v { "1".to_string() } else { "0".to_string() })
            );
        }
        let old: VllmSettings = serde_json::from_str("{}").unwrap();
        assert_eq!(old.mps_fallback, None);
        assert!(!old.ssd_persistence);
    }

    #[test]
    fn ssd_opt_in_requires_the_qualified_profile_and_selects_its_own_evidence() {
        let mut settings = VllmSettings {
            context: 4096,
            kv_cache_mib: 1536,
            allocator_cache_mib: 512,
            root: "/ordinary".into(),
            evidence: "/ordinary/report.json".into(),
            ssd_root: "/ssd".into(),
            ssd_evidence: "/ssd/report.json".into(),
            ..Default::default()
        };
        assert!(settings.valid());
        assert_eq!(settings.launch_root(), "/ordinary");
        assert_eq!(settings.launch_evidence(), "/ordinary/report.json");
        settings.ssd_persistence = true;
        assert!(settings.valid());
        assert_eq!(settings.launch_root(), "/ssd");
        assert_eq!(settings.launch_evidence(), "/ssd/report.json");
        settings.context = 4095;
        assert!(!settings.valid());
        settings.ssd_persistence = false;
        assert!(settings.valid());
    }
}
