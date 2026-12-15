//! Side-by-side installs for reviewed split Strata distribution archives.
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    ffi::OsString,
    fs::{self, DirBuilder, File, OpenOptions},
    io::{self, Read, Write},
    os::unix::{
        ffi::OsStrExt,
        fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt},
    },
    path::{Component, Path, PathBuf},
    process::{Command, Stdio},
};

const RECEIPT: &str = ".soliton-strata-runtime.json";
pub(super) const METAL: &str = "engine/build-metal/strata";
const GEMMA: &str = "build-metal/strata-gemma-server";
const MAX_ARCHIVE: u64 = 160 * 1024 * 1024;
const USAGE: &str = "strata-runtime install <store> <strata.tar.gz> <expected-sha256>\n\
                     strata-runtime status <store>\n\
                     strata-runtime bind-gemma <store> <installation-id> <old-config> <new-config>\n\
                     strata-runtime bind-q2 <store> <installation-id> <old-config> <new-config>";

pub(super) fn command(args: impl IntoIterator<Item = OsString>) -> Result<String, String> {
    let args: Vec<_> = args.into_iter().collect();
    let result = match args.as_slice() {
        [] => return Ok(USAGE.into()),
        [flag] if flag == "--help" => return Ok(USAGE.into()),
        [verb, store, archive, hash] if verb == "install" => install(
            Path::new(store),
            Path::new(archive),
            hash.to_str().unwrap_or_default(),
        ),
        [verb, store] if verb == "status" => status(Path::new(store)),
        [verb, store, id, source, target] if verb == "bind-gemma" => bind_gemma(
            Path::new(store),
            id.to_str().unwrap_or_default(),
            Path::new(source),
            Path::new(target),
        ),
        [verb, store, id, source, target] if verb == "bind-q2" => {
            let id = id.to_str().unwrap_or_default();
            let (root, _) = checked_installation(Path::new(store), id)?;
            let source = std::path::absolute(source).map_err(io_error)?;
            let target = std::path::absolute(target).map_err(io_error)?;
            super::strata_migration::bind(&root, &source, &target)?;
            Ok(json!({"strataRoot":root, "config":target, "installationId":id}))
        }
        _ => return Err(USAGE.into()),
    }?;
    serde_json::to_string_pretty(&result).map_err(|e| e.to_string())
}

fn io_error(error: io::Error) -> String {
    error.to_string()
}

fn hex(bytes: impl AsRef<[u8]>) -> String {
    bytes
        .as_ref()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn hash_file(file: &mut File, hash: &mut Sha256) -> Result<(), String> {
    let mut buffer = [0; 64 * 1024];
    loop {
        let count = file.read(&mut buffer).map_err(io_error)?;
        if count == 0 {
            return Ok(());
        }
        hash.update(&buffer[..count]);
    }
}

fn is_hex(value: &str, size: usize) -> bool {
    value.len() == size
        && value
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

fn read_file(path: &Path, limit: u64) -> Result<Vec<u8>, String> {
    if !fs::metadata(path).map_err(io_error)?.is_file() {
        return Err(format!("Expected a regular file at {}", path.display()));
    }
    let mut bytes = Vec::new();
    File::open(path)
        .map_err(io_error)?
        .take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(io_error)?;
    if bytes.len() as u64 > limit {
        return Err(format!("File exceeds size limit: {}", path.display()));
    }
    Ok(bytes)
}

fn metadata(path: &Path) -> Result<Value, String> {
    serde_json::from_slice(&read_file(path, 1024 * 1024)?).map_err(|e| e.to_string())
}

fn create_private_directory(path: &Path, recursive: bool) -> Result<(), String> {
    DirBuilder::new()
        .recursive(recursive)
        .mode(0o700)
        .create(path)
        .map_err(io_error)
}

fn extract(archive: &[u8], target: &Path) -> Result<(), String> {
    let mut tar = Command::new("/usr/bin/tar")
        .env_clear()
        .args(["-xzf", "-", "--no-same-owner", "-C"])
        .arg(target)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .spawn()
        .map_err(io_error)?;
    let write = tar
        .stdin
        .take()
        .ok_or("Missing archive input")?
        .write_all(archive);
    if !tar.wait().map_err(io_error)?.success() {
        return Err("Cannot extract the verified Strata archive".into());
    }
    write.map_err(io_error)
}

fn executable_matches(path: &Path, hash: &Value) -> Result<(), String> {
    let info = fs::symlink_metadata(path).map_err(io_error)?;
    if !info.is_file() || info.permissions().mode() & 0o100 == 0 {
        return Err(format!(
            "Missing executable runtime file: {}",
            path.display()
        ));
    }
    let mut digest = Sha256::new();
    hash_file(&mut File::open(path).map_err(io_error)?, &mut digest)?;
    if hash.as_str() != Some(hex(digest.finalize()).as_str()) {
        return Err(format!(
            "Runtime executable checksum mismatch: {}",
            path.display()
        ));
    }
    Ok(())
}

fn inventory(root: &Path, dir: &Path, paths: &mut Vec<String>) -> Result<(), String> {
    let mut entries = fs::read_dir(dir)
        .map_err(io_error)?
        .collect::<Result<Vec<_>, _>>()
        .map_err(io_error)?;
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        let name = entry.file_name();
        let kind = entry.file_type().map_err(io_error)?;
        if dir == root && name == RECEIPT {
            continue;
        }
        let path = entry.path();
        if kind.is_dir() {
            inventory(root, &path, paths)?;
        } else if kind.is_file() {
            let relative = path.strip_prefix(root).map_err(|e| e.to_string())?;
            paths.push(
                relative
                    .to_str()
                    .ok_or("Invalid runtime member name")?
                    .to_owned(),
            );
        } else {
            return Err(format!(
                "Unsupported runtime archive member: {}",
                path.display()
            ));
        }
    }
    Ok(())
}

fn tree_hash(root: &Path, paths: &[String]) -> Result<String, String> {
    let mut digest = Sha256::new();
    for name in paths {
        let relative = Path::new(name);
        if !relative
            .components()
            .all(|part| matches!(part, Component::Normal(_)))
        {
            return Err("Invalid runtime member path".into());
        }
        let path = root.join(relative);
        let info = fs::symlink_metadata(&path).map_err(io_error)?;
        if !info.is_file() {
            return Err(format!("Missing regular runtime file: {name}"));
        }
        let name = relative.as_os_str().as_bytes();
        digest.update((name.len() as u64).to_be_bytes());
        digest.update(name);
        digest.update((info.permissions().mode() & 0o111).to_be_bytes());
        digest.update(info.len().to_be_bytes());
        hash_file(&mut File::open(&path).map_err(io_error)?, &mut digest)?;
    }
    Ok(hex(digest.finalize()))
}

fn write_new(path: &Path, value: &Value) -> Result<(), String> {
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o600)
        .open(path)
        .map_err(io_error)?;
    let result = serde_json::to_writer_pretty(&mut file, value)
        .map_err(|e| e.to_string())
        .and_then(|()| file.sync_all().map_err(io_error));
    if result.is_err() {
        let _ = fs::remove_file(path);
    }
    result
}

fn install(store: &Path, archive: &Path, checksum: &str) -> Result<Value, String> {
    if !is_hex(checksum, 64) {
        return Err("Provide the expected lowercase SHA-256 from the distribution report".into());
    }
    let bytes = read_file(archive, MAX_ARCHIVE)?;
    if hex(Sha256::digest(&bytes)) != checksum {
        return Err("Strata archive SHA-256 mismatch".into());
    }
    let root = publish(store, &bytes, checksum, None)?;
    let id = root
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or("Missing Strata installation ID")?;
    Ok(json!({"installationId":id, "strataRoot":root, "receipt":root.join(RECEIPT)}))
}

/// The resource is covered by the application signature. Key the installed
/// payload to its bytes because signing also changes the packaged executables.
pub(super) fn install_bundled(archive: &Path, data: &Path) -> Result<PathBuf, String> {
    let revision = include_str!("../strata-revision.txt").trim();
    let bytes = read_file(archive, MAX_ARCHIVE)?;
    let checksum = hex(Sha256::digest(&bytes));
    let store = data.join("strata-runtimes");
    create_private_directory(&store, true)?;
    let store = store.canonicalize().map_err(io_error)?;
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .open(store.join(".provision.lock"))
        .map_err(io_error)?;
    lock.lock().map_err(io_error)?;
    for id in installed_ids(&store)? {
        let root = store.join(&id);
        if id.starts_with(revision)
            && metadata(&root.join(RECEIPT))
                .is_ok_and(|receipt| receipt["archiveSha256"] == checksum)
            && checked_installation(&store, &id).is_ok()
        {
            return Ok(root);
        }
    }
    publish(&store, &bytes, &checksum, Some(revision))
}

fn publish(
    store: &Path,
    bytes: &[u8],
    checksum: &str,
    bundled_revision: Option<&str>,
) -> Result<PathBuf, String> {
    create_private_directory(store, true)?;
    let store = store.canonicalize().map_err(io_error)?;
    let uuid = uuid::Uuid::new_v4();
    let staging = store.join(format!(".staging-{uuid}"));
    create_private_directory(&staging, false)?;
    let result = (|| {
        extract(bytes, &staging)?;
        if staging.join(RECEIPT).symlink_metadata().is_ok() {
            return Err("An archive cannot supply its own installation receipt".into());
        }
        let metal = metadata(&staging.join(".bundled-metal.json"))?;
        let gemma = metadata(&staging.join(".bundled-gemma3.json"))?;
        let revision = metal["revision"]
            .as_str()
            .filter(|rev| is_hex(rev, 40))
            .ok_or("Missing Strata revision")?;
        if bundled_revision.is_some_and(|expected| revision != expected) {
            return Err("Bundled Strata revision does not match the app".into());
        }
        for member in [
            "terminal/serve/server.py",
            "engine/metal/setup_mac.py",
            "engine/build-metal/metal/ggml-common.h",
            "third_party/gemma3-LICENSE",
            "third_party/gemma3-gguf/gguf/__init__.py",
        ] {
            if !staging.join(member).is_file() {
                return Err(format!("Missing split Strata runtime file: {member}"));
            }
        }
        executable_matches(&staging.join(METAL), &metal["sha256"])?;
        executable_matches(&staging.join(GEMMA), &gemma["sha256"])?;
        let id = format!("{revision}-{uuid}");
        let mut paths = Vec::new();
        inventory(&staging, &staging, &mut paths)?;
        // The archived files are version-specific. Generated configs, virtual
        // environments and Python caches are allowed to coexist with them.
        let receipt = json!({"schemaVersion":2, "installationId":id, "revision":revision,
            "archiveSha256":checksum, "runtimeTreeSha256":tree_hash(&staging, &paths)?,
            "files":paths, "gemmaCommit":gemma["llama_commit"]});
        write_new(&staging.join(RECEIPT), &receipt)?;
        let root = store.join(&id);
        fs::rename(&staging, &root).map_err(io_error)?;
        Ok(root)
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&staging);
    }
    result
}

fn valid_id(id: &str) -> bool {
    id.split_once('-').is_some_and(|(revision, uuid)| {
        is_hex(revision, 40)
            && uuid::Uuid::parse_str(uuid).is_ok_and(|value| value.to_string() == uuid)
    })
}

fn status(store: &Path) -> Result<Value, String> {
    Ok(json!({"installed":installed_ids(store)?}))
}

fn installed_ids(store: &Path) -> Result<Vec<String>, String> {
    let mut installed = Vec::new();
    for entry in fs::read_dir(&store).map_err(io_error)? {
        let entry = entry.map_err(io_error)?;
        if let Ok(id) = entry.file_name().into_string() {
            if valid_id(&id)
                && entry.file_type().map_err(io_error)?.is_dir()
                && entry.path().join(RECEIPT).is_file()
            {
                installed.push(id);
            }
        }
    }
    installed.sort_unstable();
    Ok(installed)
}

fn checked_installation(store: &Path, id: &str) -> Result<(PathBuf, Value), String> {
    if !valid_id(id) {
        return Err("Invalid Strata installation ID".into());
    }
    let root = store.canonicalize().map_err(io_error)?.join(id);
    if !fs::symlink_metadata(&root).map_err(io_error)?.is_dir() {
        return Err("Select a managed Strata directory".into());
    }
    let receipt = metadata(&root.join(RECEIPT))?;
    let paths = match receipt["schemaVersion"].as_u64() {
        Some(1) => {
            let mut paths = Vec::new();
            inventory(&root, &root, &mut paths)?;
            paths
        }
        Some(2) => serde_json::from_value(receipt["files"].clone()).map_err(|e| e.to_string())?,
        _ => return Err("Unsupported Strata installation receipt".into()),
    };
    if receipt["installationId"] != id || receipt["runtimeTreeSha256"] != tree_hash(&root, &paths)?
    {
        return Err("Strata installation receipt or runtime checksum mismatch".into());
    }
    Ok((root, receipt))
}

fn bind_gemma(store: &Path, id: &str, source: &Path, target: &Path) -> Result<Value, String> {
    let (root, receipt) = checked_installation(store, id)?;
    let mut config = metadata(source)?;
    let model = config["model"].as_str().filter(|path| {
        let path = Path::new(path);
        path.is_absolute() && path.is_file()
    });
    let gemma_commit = receipt["gemmaCommit"]
        .as_str()
        .filter(|value| is_hex(value, 40));
    // The generated profile keeps the GGUF absolute and uses no cwd-relative
    // inference assets. Custom flags can refer to files in the previous tree.
    let expected = json!([
        "--model",
        model,
        "--ctx-size",
        "2048",
        "--parallel",
        "1",
        "--n-gpu-layers",
        "99",
        "--jinja",
        "--alias",
        "strata-gemma3",
        "--no-webui",
        "--no-context-shift"
    ]);
    if config["backend"] != "strata-gemma3-metal"
        || gemma_commit.is_none()
        || config["llama_commit"].as_str() != gemma_commit
        || model.is_none()
        || config["args"] != expected
    {
        return Err(
            "Select a standard prepared Gemma 3 GGUF configuration with the matching backend"
                .into(),
        );
    }
    config["exe"] = json!(root.join(GEMMA));
    config["cwd"] = json!(root);
    let target = std::path::absolute(target).map_err(io_error)?;
    write_new(&target, &config)?;
    Ok(json!({"strataRoot":root, "config":target, "installationId":id}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn installed_id_is_reusable_and_generated_files_survive_verification() {
        let base = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let source = base.join("source");
        let store = base.join("store");
        for name in [
            METAL,
            GEMMA,
            "terminal/serve/server.py",
            "engine/metal/setup_mac.py",
            "engine/build-metal/metal/ggml-common.h",
            "third_party/gemma3-LICENSE",
            "third_party/gemma3-gguf/gguf/__init__.py",
        ] {
            let path = source.join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, b"fixture").unwrap();
            fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
        }
        let fingerprint = hex(Sha256::digest(b"fixture"));
        let revision = "1".repeat(40);
        write_new(
            &source.join(".bundled-metal.json"),
            &json!({"revision":revision, "sha256":fingerprint}),
        )
        .unwrap();
        write_new(
            &source.join(".bundled-gemma3.json"),
            &json!({"llama_commit":revision, "sha256":fingerprint}),
        )
        .unwrap();
        let archive = base.join("strata.tar.gz");
        assert!(Command::new("/usr/bin/tar")
            .arg("-czf")
            .arg(&archive)
            .arg("-C")
            .arg(source)
            .arg(".")
            .status()
            .unwrap()
            .success());
        let checksum = hex(Sha256::digest(fs::read(&archive).unwrap()));
        let installed = install(&store, &archive, &checksum).unwrap();
        let id = installed["installationId"].as_str().unwrap();
        let (root, _) = checked_installation(&store, id).unwrap();
        fs::write(root.join("strata-prepared.json"), b"generated").unwrap();
        assert!(checked_installation(&store, id).is_ok());
        fs::write(root.join(METAL), b"modified").unwrap();
        assert!(checked_installation(&store, id).is_err());
        fs::remove_dir_all(base).unwrap();
    }
}
