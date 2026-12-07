//! Soliton ships the reading checkpoint and adapter. The interpreter owns MLX.
use std::path::{Path, PathBuf};
use tokio::process::Command;

pub(crate) const MODEL: &str = "photon-long-reading-fp16";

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
    let path = if !settings.photon_python.trim().is_empty() {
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
    if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return Err("Photon requires Apple Silicon and MLX".into());
    }
    let root = resources();
    if !root.join("studio_worker.py").is_file()
        || !root
            .join("checkpoints/long-reading-fp16.safetensors")
            .is_file()
    {
        return Err("Missing Photon worker or reading checkpoint".into());
    }
    let python = interpreter(settings)
        .ok_or("Select an absolute path to a Python interpreter with Photon MLX dependencies")?;
    let mut cmd = Command::new(python);
    cmd.arg("-B")
        .arg("-u")
        .arg(root.join("studio_worker.py"))
        .arg(port.to_string())
        .arg(language)
        .env("SOLITON_PHOTON_KEY", key);
    Ok(cmd)
}
