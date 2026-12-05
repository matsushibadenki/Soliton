//! Install reviewed native GGUF runtimes independently of the desktop bundle.
use std::ffi::OsString;

use crate::native_gguf::{file_sha256, verify_file};
use std::{
    collections::{BTreeMap, HashSet},
    path::Path,
};

const RELEASES: &[Release] = &[
    Release {
        tag: "b12600",
        revision: "29b52d398b294509746ec0a3f28948a3107c0213",
        archive_bytes: 16_578_695,
        archive_hash: "9ced6f8cbce915968a865ded7718c2c4d14a69876bf9abf544533aec9b76e975",
        manifest: include_str!("inkling-b12600.sha256"),
    },
    Release {
        tag: "b12602",
        revision: "418fe97b5f01b11eeb89f30d8a0459433edbf1d2",
        archive_bytes: 16_578_617,
        archive_hash: "bf9131abd5406665ec46348c6432b13adbd40f9ffad553af12116a82527965ae",
        manifest: include_str!("native-gguf-b12602.sha256"),
    },
];
const SERVER_IMPL: &str = "libllama-server-impl.dylib";

struct Release {
    tag: &'static str,
    revision: &'static str,
    archive_bytes: u64,
    archive_hash: &'static str,
    manifest: &'static str,
}

impl Release {
    fn files(&self) -> impl Iterator<Item = (&'static str, &'static str)> {
        self.manifest.lines().map(|line| {
            let (hash, name) = line
                .split_once("  ")
                .expect("valid built-in runtime manifest");
            (name, hash)
        })
    }

    fn verify(&self, root: &Path) -> Result<(), String> {
        let files: BTreeMap<_, _> = self.files().collect();
        for entry in root.read_dir().map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            let name = entry.file_name();
            if entry.path().extension().is_some_and(|ext| ext == "dylib")
                && !name.to_str().is_some_and(|name| files.contains_key(name))
            {
                return Err(format!(
                    "Unexpected llama.cpp library: {}",
                    name.to_string_lossy()
                ));
            }
        }
        let mut verified_targets = HashSet::new();
        for (name, expected) in files {
            let target = root
                .join(name)
                .canonicalize()
                .map_err(|e| format!("llama.cpp runtime {name}: {e}"))?;
            if target.parent() != Some(root) {
                return Err(format!(
                    "llama.cpp runtime file escapes its directory: {name}"
                ));
            }
            // Release aliases resolve to the same file, but each name and expected digest
            // still has to match the manifest.
            if !verified_targets.contains(&(target.clone(), expected)) {
                verify_file(&target, expected, None)
                    .map_err(|e| format!("llama.cpp runtime {name}: {e}"))?;
                verified_targets.insert((target, expected));
            }
        }
        Ok(())
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn archive_root(&self) -> String {
        format!("llama-{}", self.tag)
    }
}

pub(crate) fn verify_runtime(root: &Path) -> Result<&'static str, String> {
    // Several releases can share the small launcher binary. The server library
    // narrows the candidates, and a full single-release manifest binds the rest.
    let server = root
        .join(SERVER_IMPL)
        .canonicalize()
        .map_err(|e| format!("llama.cpp runtime {SERVER_IMPL}: {e}"))?;
    if server.parent() != Some(root) {
        return Err(format!(
            "llama.cpp runtime file escapes its directory: {SERVER_IMPL}"
        ));
    }
    let digest =
        file_sha256(&server, None).map_err(|e| format!("llama.cpp runtime {SERVER_IMPL}: {e}"))?;
    let mut failure = None;
    for release in RELEASES {
        if release
            .files()
            .any(|(name, hash)| name == SERVER_IMPL && hash == digest)
        {
            match release.verify(root) {
                Ok(()) => return Ok(release.tag),
                Err(error) => failure = Some(error),
            }
        }
    }
    Err(failure.unwrap_or_else(|| format!("llama.cpp runtime {SERVER_IMPL}: no reviewed SHA-256")))
}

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
    use super::{Release, RELEASES};
    use crate::native_gguf::{verify_file, INKLING_BACKEND, RWKV_BACKEND};
    use serde_json::{json, Value};
    use sha2::{Digest, Sha256};
    use std::fs::{self, DirBuilder, File};
    use std::io::{ErrorKind, Read, Write};
    use std::os::unix::fs::{symlink, DirBuilderExt, PermissionsExt};
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use uuid::Uuid;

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

    fn verified_archive(path: &Path) -> Result<(Vec<u8>, &'static Release), String> {
        if !fs::metadata(path).map_err(io_error)?.is_file() {
            return Err("Select a regular llama.cpp archive".into());
        }
        let max_bytes = RELEASES
            .iter()
            .map(|release| release.archive_bytes)
            .max()
            .unwrap_or(0);
        let mut bytes = Vec::new();
        File::open(path)
            .map_err(io_error)?
            .take(max_bytes + 1)
            .read_to_end(&mut bytes)
            .map_err(io_error)?;
        let digest: String = Sha256::digest(&bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        let release = RELEASES
            .iter()
            .find(|release| {
                bytes.len() as u64 == release.archive_bytes && digest == release.archive_hash
            })
            .ok_or("Archive SHA-256 does not match a reviewed macOS arm64 llama.cpp release")?;
        Ok((bytes, release))
    }

    fn extract(archive: &[u8], stage: &Path, release: &Release) -> Result<(), String> {
        // Pass the verified bytes themselves so replacing the input file cannot change extraction.
        let archive_root = release.archive_root();
        let mut command = Command::new("/usr/bin/tar");
        command
            .env_clear()
            .args(["-xzf", "-", "--no-same-owner", "-C"])
            .arg(stage)
            .arg("--")
            .args(
                release
                    .files()
                    .map(|(name, _)| format!("{archive_root}/{name}")),
            )
            .arg(format!("{archive_root}/LICENSE"));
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

    fn installation(path: &Path) -> Option<(&str, &'static Release)> {
        let id = path.to_str()?;
        let (tag, value) = id.split_once('-')?;
        let release = RELEASES.iter().find(|release| release.tag == tag)?;
        Uuid::parse_str(value)
            .is_ok_and(|uuid| uuid.to_string() == value)
            .then_some((id, release))
    }

    fn current(root: &Path) -> Result<Option<String>, String> {
        let target = match fs::read_link(root.join("current")) {
            Ok(target) => target,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(format!("Cannot read the native runtime selection: {error}")),
        };
        let (id, _) = target
            .strip_prefix(INSTALLATIONS)
            .ok()
            .and_then(installation)
            .ok_or("Invalid native runtime selection")?;
        Ok(Some(id.to_owned()))
    }

    fn verify_installation(path: &Path, release: &Release) -> Result<(), String> {
        release.verify(path)?;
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

    fn receipt(id: &str, release: &Release) -> Value {
        json!({
            "schemaVersion": 1,
            "runtimeId": format!("llama-cpp-metal-apple-arm64-{}", release.tag),
            "installationId": id,
            "revision": release.revision,
            "platform": "macos-arm64",
            "protocolVersion": 1,
            "profiles": [INKLING_BACKEND, RWKV_BACKEND],
            "archiveSha256": release.archive_hash,
            "runtimeFilesSha256": release.files().collect::<std::collections::BTreeMap<_, _>>(),
            "license": { "spdx": "MIT", "path": "LICENSE", "sha256": LICENSE_HASH },
            "release": format!("https://github.com/ggml-org/llama.cpp/releases/tag/{}", release.tag),
        })
    }

    pub(super) fn install(root: &Path, archive: &Path) -> Result<Value, String> {
        let (bytes, release) = verified_archive(archive)?;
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
        extract(&bytes, &stage.0, release)?;
        let runtime = stage.0.join(release.archive_root());
        verify_installation(&runtime, release)?;

        let id = format!("{}-{}", release.tag, Uuid::new_v4());
        let dir = installations.join(&id);
        let mut file = File::create(runtime.join(RECEIPT)).map_err(io_error)?;
        serde_json::to_writer_pretty(&mut file, &receipt(&id, release))
            .map_err(|e| e.to_string())?;
        file.sync_all().map_err(io_error)?;
        fs::rename(&runtime, &dir).map_err(io_error)?;
        Ok(
            json!({"installationId": id, "exe": dir.join("llama-server"), "receipt": dir.join(RECEIPT)}),
        )
    }

    pub(super) fn activate(root: &Path, id: &Path) -> Result<Value, String> {
        let (id, release) = installation(id).ok_or("Invalid native runtime installation ID")?;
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
        if recorded != receipt(id, release) {
            return Err("Native runtime installation receipt does not match this build".into());
        }
        verify_installation(&slot, release)?;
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
            if let Some((id, _)) = installation(Path::new(&name)) {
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
            let next = format!("b12602-{}", Uuid::new_v4());
            fs::create_dir_all(scratch.0.join(INSTALLATIONS).join(&next)).unwrap();
            symlink(Path::new(INSTALLATIONS).join(&id), &link).unwrap();
            assert_eq!(current(&scratch.0).unwrap(), Some(id.clone()));
            assert_eq!(status(&scratch.0).unwrap()["installed"], json!([id, next]));
            fs::remove_file(&link).unwrap();
            symlink("../../elsewhere", &link).unwrap();
            assert!(current(&scratch.0).is_err());
        }
    }
}
