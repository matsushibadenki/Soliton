//! Install reviewed native GGUF runtimes independently of the desktop bundle.
use std::ffi::OsString;

const USAGE: &str = "native-runtime install <store> <archive.tar.gz>\n\
                      native-runtime status <store>\n\
                      native-runtime activate <store> <installation-id>";

pub fn command(args: impl IntoIterator<Item = OsString>) -> Result<String, String> {
    let args: Vec<_> = args.into_iter().collect();
    if args.is_empty() || args == ["--help"] {
        return Ok(USAGE.into());
    }
    let valid = matches!(args.as_slice(), [verb, _, _] if verb == "install" || verb == "activate")
        || matches!(args.as_slice(), [verb, _] if verb == "status");
    if !valid {
        return Err(USAGE.into());
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        use std::path::Path;
        let root = Path::new(&args[1]);
        let result = match args[0].to_str() {
            Some("install") => mac::install(root, Path::new(&args[2])),
            Some("activate") => mac::activate(root, Path::new(&args[2])),
            _ => mac::status(root),
        }?;
        serde_json::to_string_pretty(&result).map_err(|e| e.to_string())
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    Err("Native GGUF runtime installation requires Apple Silicon".into())
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod mac {
    use crate::native_gguf::{
        runtime_manifest, verify_file, verify_runtime, INKLING_BACKEND, RWKV_BACKEND,
    };
    use serde_json::{json, Value};
    use sha2::{Digest, Sha256};
    use std::fs::{self, DirBuilder, File};
    use std::io::{ErrorKind, Read, Write};
    use std::os::unix::fs::{symlink, DirBuilderExt, PermissionsExt};
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use uuid::Uuid;

    const RELEASE: &str = "llama-b12600";
    const REVISION: &str = "29b52d398b294509746ec0a3f28948a3107c0213";
    const ARCHIVE_BYTES: u64 = 16_578_695;
    const ARCHIVE_HASH: &str = "9ced6f8cbce915968a865ded7718c2c4d14a69876bf9abf544533aec9b76e975";
    const LICENSE_HASH: &str = "94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d";
    const INSTALLATIONS: &str = "installations";
    const RECEIPT: &str = "runtime.json";

    struct Stage(PathBuf);

    impl Stage {
        fn new(root: &Path) -> Result<Self, String> {
            let path = root.join(format!(".staging-{}", Uuid::new_v4()));
            DirBuilder::new()
                .mode(0o700)
                .create(&path)
                .map_err(io_error)?;
            Ok(Self(path))
        }
    }

    impl Drop for Stage {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn io_error(error: std::io::Error) -> String {
        error.to_string()
    }

    fn verified_archive(path: &Path) -> Result<Vec<u8>, String> {
        if !fs::metadata(path).map_err(io_error)?.is_file() {
            return Err("Select a regular llama.cpp archive".into());
        }
        let mut bytes = Vec::new();
        File::open(path)
            .map_err(io_error)?
            .take(ARCHIVE_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(io_error)?;
        let digest: String = Sha256::digest(&bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        if bytes.len() as u64 != ARCHIVE_BYTES || digest != ARCHIVE_HASH {
            return Err(
                "Archive does not match the reviewed macOS arm64 llama.cpp b12600 SHA-256".into(),
            );
        }
        Ok(bytes)
    }

    fn extract(archive: &[u8], stage: &Path) -> Result<(), String> {
        // Pass the verified bytes themselves so replacing the input file cannot change extraction.
        let mut command = Command::new("/usr/bin/tar");
        command
            .env_clear()
            .args(["-xzf", "-", "--no-same-owner", "-C"])
            .arg(stage)
            .arg("--")
            .args(runtime_manifest().map(|(name, _)| format!("{RELEASE}/{name}")))
            .arg(format!("{RELEASE}/LICENSE"));
        let mut tar = command
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .spawn()
            .map_err(io_error)?;
        let write = tar
            .stdin
            .take()
            .ok_or("Missing archive input")?
            .write_all(archive);
        let status = tar.wait().map_err(io_error)?;
        if !status.success() {
            return Err(format!("Cannot extract the reviewed archive: {status}"));
        }
        write.map_err(io_error)
    }

    fn installations(root: &Path) -> Result<PathBuf, String> {
        let dir = root.join(INSTALLATIONS);
        if !fs::symlink_metadata(&dir).map_err(io_error)?.is_dir() {
            return Err("Select a native runtime store with a real installations directory".into());
        }
        Ok(dir)
    }

    fn installation_id(path: &Path) -> Option<&str> {
        let id = path.to_str()?;
        let value = id.strip_prefix("b12600-")?;
        Uuid::parse_str(value)
            .is_ok_and(|uuid| uuid.to_string() == value)
            .then_some(id)
    }

    fn current(root: &Path) -> Result<Option<String>, String> {
        let target = match fs::read_link(root.join("current")) {
            Ok(target) => target,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(format!("Cannot read the native runtime selection: {error}")),
        };
        let id = target
            .strip_prefix(INSTALLATIONS)
            .ok()
            .and_then(installation_id)
            .ok_or("Invalid native runtime selection")?;
        Ok(Some(id.to_owned()))
    }

    fn verify_installation(path: &Path) -> Result<(), String> {
        verify_runtime(path)?;
        verify_file(&path.join("LICENSE"), LICENSE_HASH, None)
            .map_err(|e| format!("llama.cpp license: {e}"))?;
        if fs::metadata(path.join("llama-server"))
            .map_err(io_error)?
            .permissions()
            .mode()
            & 0o100
            == 0
        {
            return Err("llama-server is missing its executable permission".into());
        }
        Ok(())
    }

    fn receipt(id: &str) -> Value {
        json!({
            "schemaVersion": 1,
            "runtimeId": "llama-cpp-metal-apple-arm64-b12600",
            "installationId": id,
            "revision": REVISION,
            "platform": "macos-arm64",
            "protocolVersion": 1,
            "profiles": [INKLING_BACKEND, RWKV_BACKEND],
            "archiveSha256": ARCHIVE_HASH,
            "runtimeFilesSha256": runtime_manifest().collect::<std::collections::BTreeMap<_, _>>(),
            "license": { "spdx": "MIT", "path": "LICENSE", "sha256": LICENSE_HASH },
            "release": "https://github.com/ggml-org/llama.cpp/releases/tag/b12600",
        })
    }

    pub(super) fn install(root: &Path, archive: &Path) -> Result<Value, String> {
        let bytes = verified_archive(archive)?;
        DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(root)
            .map_err(io_error)?;
        let root = root.canonicalize().map_err(io_error)?;
        match DirBuilder::new()
            .mode(0o700)
            .create(root.join(INSTALLATIONS))
        {
            Ok(()) => {}
            Err(err) if err.kind() == ErrorKind::AlreadyExists => {}
            Err(err) => return Err(io_error(err)),
        }
        let installations = installations(&root)?;
        let stage = Stage::new(&root)?;
        extract(&bytes, &stage.0)?;
        let runtime = stage.0.join(RELEASE);
        verify_installation(&runtime)?;

        let id = format!("b12600-{}", Uuid::new_v4());
        let dir = installations.join(&id);
        let mut file = File::create(runtime.join(RECEIPT)).map_err(io_error)?;
        serde_json::to_writer_pretty(&mut file, &receipt(&id)).map_err(|e| e.to_string())?;
        file.sync_all().map_err(io_error)?;
        fs::rename(&runtime, &dir).map_err(io_error)?;
        Ok(
            json!({"installationId": id, "exe": dir.join("llama-server"), "receipt": dir.join(RECEIPT)}),
        )
    }

    pub(super) fn activate(root: &Path, id: &Path) -> Result<Value, String> {
        let id = installation_id(id).ok_or("Invalid native runtime installation ID")?;
        let root = root.canonicalize().map_err(io_error)?;
        let slot = installations(&root)?.join(id);
        if !fs::symlink_metadata(&slot).map_err(io_error)?.is_dir() {
            return Err("Select a managed native runtime installation directory".into());
        }
        let receipt_path = slot.join(RECEIPT);
        let metadata = fs::symlink_metadata(&receipt_path).map_err(io_error)?;
        if !metadata.is_file() || metadata.len() > 8192 {
            return Err("Invalid native runtime installation receipt file".into());
        }
        let recorded: Value =
            serde_json::from_reader(File::open(receipt_path).map_err(io_error)?.take(8192))
                .map_err(|e| format!("Invalid native runtime installation receipt: {e}"))?;
        if recorded != receipt(id) {
            return Err("Native runtime installation receipt does not match this build".into());
        }
        verify_installation(&slot)?;
        let stage = Stage::new(&root)?;
        let link = stage.0.join("current");
        symlink(Path::new(INSTALLATIONS).join(id), &link).map_err(io_error)?;
        current(&root)?;
        fs::rename(&link, root.join("current")).map_err(io_error)?;
        Ok(json!({"active": id, "exe": root.join("current/llama-server")}))
    }

    pub(super) fn status(root: &Path) -> Result<Value, String> {
        let root = root.canonicalize().map_err(io_error)?;
        let mut installed = Vec::new();
        for entry in fs::read_dir(installations(&root)?).map_err(io_error)? {
            let entry = entry.map_err(io_error)?;
            let name = entry.file_name();
            if let Some(id) = installation_id(Path::new(&name)) {
                if entry.file_type().map_err(io_error)?.is_dir() {
                    installed.push(id.to_owned());
                }
            }
        }
        installed.sort();
        let active = current(&root)?;
        let exe = active.as_ref().map(|_| root.join("current/llama-server"));
        Ok(json!({"active": active, "installed": installed, "exe": exe}))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn rejects_wrong_archive_before_creating_a_store() {
            let scratch = Stage::new(&std::env::temp_dir()).unwrap();
            let archive = scratch.0.join("archive.tar.gz");
            let store = scratch.0.join("store");
            fs::write(&archive, b"not the reviewed archive").unwrap();
            assert!(install(&store, &archive).unwrap_err().contains("SHA-256"));
            assert!(!store.exists());
        }

        #[test]
        fn selection_requires_a_managed_relative_target() {
            let scratch = Stage::new(&std::env::temp_dir()).unwrap();
            let link = scratch.0.join("current");
            let id = format!("b12600-{}", Uuid::new_v4());
            assert_eq!(current(&scratch.0).unwrap(), None);
            fs::create_dir_all(scratch.0.join(INSTALLATIONS).join(&id)).unwrap();
            symlink(Path::new(INSTALLATIONS).join(&id), &link).unwrap();
            assert_eq!(current(&scratch.0).unwrap(), Some(id.clone()));
            assert_eq!(status(&scratch.0).unwrap()["installed"], json!([id]));
            fs::remove_file(&link).unwrap();
            symlink("../../elsewhere", &link).unwrap();
            assert!(current(&scratch.0).is_err());
        }
    }
}
