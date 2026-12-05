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
    path::Path,
    process::{Command, Stdio},
};

const RECEIPT: &str = ".soliton-strata-runtime.json";
const GEMMA: &str = "build-metal/strata-gemma-server";
const MAX_ARCHIVE: u64 = 160 * 1024 * 1024;
const USAGE: &str = "strata-runtime install <store> <strata.tar.gz> <expected-sha256>\n\
                     strata-runtime status <store>\n\
                     strata-runtime bind-gemma <store> <installation-id> <old-config> <new-config>";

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

fn inventory(root: &Path, dir: &Path, hash: &mut Sha256) -> Result<(), String> {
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
            inventory(root, &path, hash)?;
        } else if kind.is_file() {
            let relative = path.strip_prefix(root).map_err(|e| e.to_string())?;
            let name = relative.as_os_str().as_bytes();
            let mut file = File::open(&path).map_err(io_error)?;
            let info = file.metadata().map_err(io_error)?;
            hash.update((name.len() as u64).to_be_bytes());
            hash.update(name);
            hash.update((info.permissions().mode() & 0o111).to_be_bytes());
            hash.update(info.len().to_be_bytes());
            hash_file(&mut file, hash)?;
        } else {
            return Err(format!(
                "Unsupported runtime archive member: {}",
                path.display()
            ));
        }
    }
    Ok(())
}

fn tree_hash(root: &Path) -> Result<String, String> {
    let mut digest = Sha256::new();
    inventory(root, root, &mut digest)?;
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
    create_private_directory(store, true)?;
    let store = store.canonicalize().map_err(io_error)?;
    let uuid = uuid::Uuid::new_v4();
    let staging = store.join(format!(".staging-{uuid}"));
    create_private_directory(&staging, false)?;
    let result = (|| {
        extract(&bytes, &staging)?;
        let metal = metadata(&staging.join(".bundled-metal.json"))?;
        let gemma = metadata(&staging.join(".bundled-gemma3.json"))?;
        let revision = metal["revision"]
            .as_str()
            .filter(|rev| is_hex(rev, 40))
            .ok_or("Missing Strata revision")?;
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
        executable_matches(&staging.join("engine/build-metal/strata"), &metal["sha256"])?;
        executable_matches(&staging.join(GEMMA), &gemma["sha256"])?;
        let id = format!("{revision}-{uuid}");
        let receipt = json!({"schemaVersion":1, "installationId":id, "revision":revision,
            "archiveSha256":checksum, "runtimeTreeSha256":tree_hash(&staging)?,
            "gemmaCommit":gemma["llama_commit"]});
        write_new(&staging.join(RECEIPT), &receipt)?;
        let root = store.join(&id);
        fs::rename(&staging, &root).map_err(io_error)?;
        Ok(json!({"installationId":id, "strataRoot":root, "receipt":root.join(RECEIPT)}))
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
    let store = store.canonicalize().map_err(io_error)?;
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
    Ok(json!({"installed":installed}))
}

fn bind_gemma(store: &Path, id: &str, source: &Path, target: &Path) -> Result<Value, String> {
    if !valid_id(id) {
        return Err("Invalid Strata installation ID".into());
    }
    let root = store.canonicalize().map_err(io_error)?.join(id);
    if !fs::symlink_metadata(&root).map_err(io_error)?.is_dir() {
        return Err("Select a managed Strata directory".into());
    }
    let receipt = metadata(&root.join(RECEIPT))?;
    if receipt["schemaVersion"] != 1
        || receipt["installationId"] != id
        || receipt["runtimeTreeSha256"] != tree_hash(&root)?
    {
        return Err("Strata installation receipt or runtime checksum mismatch".into());
    }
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
