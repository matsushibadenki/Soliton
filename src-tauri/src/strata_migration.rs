use serde_json::{json, Value};
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
};
use studio_core::{engine::Engine, Settings};

const Q2: &str = "strata-q2_0.json";
const METAL: &str = "engine/build-metal/strata";

/// Stage a replacement only for a previously managed Q2_0 profile.
pub fn stage(
    settings: &Settings,
    data: &Path,
    new: &Path,
) -> Result<Option<(Settings, PathBuf)>, String> {
    let v1 = data.join("Strata-metal-v1");
    let v2 = data.join("Strata-metal-v2");
    let root = Path::new(&settings.strata_root);
    let source = Path::new(&settings.config);
    if settings.engine != Engine::Strata || settings.mock {
        return Ok(None);
    }
    let from_v1 = root == v1 && source == v1.join(Q2);
    let from_v2 = root == v2
        && (source == v2.join("engine").join(Q2)
            || source == v2.join(Q2)
            || source.parent() == Some(v2.as_path())
                && source
                    .file_name()
                    .and_then(|name| name.to_str())
                    .and_then(|name| name.strip_prefix("strata-q2_0-migrated-"))
                    .and_then(|name| name.strip_suffix(".json"))
                    .is_some_and(|id| uuid::Uuid::parse_str(id).is_ok()));
    if !from_v1 && !from_v2 {
        return Ok(None);
    }
    let python = data.join("python-3.12.16/bin/python3");
    if !python.is_file() {
        return Ok(None);
    }
    let (config, cwd) = q2_config(source)?;
    let expected_executable = root.join(if from_v1 { "build-metal/strata" } else { METAL });
    if config["exe"].as_str().map(Path::new) != Some(expected_executable.as_path())
        || (cwd != root && !(from_v2 && (cwd == v2.join("engine") || cwd == v1)))
    {
        return Ok(None);
    }
    let directory = data.join("strata-profiles");
    fs::create_dir_all(&directory).map_err(io_error)?;
    let path = directory.join(format!("strata-q2_0-{}.json", uuid::Uuid::new_v4()));
    write_binding(config, &cwd, new, &path)?;
    let mut next = settings.clone();
    next.strata_root = new.to_string_lossy().into_owned();
    next.config = path.to_string_lossy().into_owned();
    let old_python = Path::new(&settings.python);
    if [
        data.join("python-3.12.15/bin/python3"),
        v1.join(".venv/bin/python"),
        v2.join(".venv/bin/python"),
    ]
    .iter()
    .any(|path| path == old_python)
    {
        next.python = python.to_string_lossy().into_owned();
    }
    Ok(Some((next, path)))
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(super) fn bind(root: &Path, source: &Path, target: &Path) -> Result<(), String> {
    let (config, cwd) = q2_config(source)?;
    write_binding(config, &cwd, root, target)
}

fn io_error(error: std::io::Error) -> String {
    error.to_string()
}

fn q2_config(source: &Path) -> Result<(Value, PathBuf), String> {
    const LIMIT: u64 = 1024 * 1024;
    if !source.is_file() {
        return Err("The prepared Q2_0 configuration is missing".into());
    }
    let mut bytes = Vec::new();
    fs::File::open(source)
        .map_err(io_error)?
        .take(LIMIT + 1)
        .read_to_end(&mut bytes)
        .map_err(io_error)?;
    if bytes.len() as u64 > LIMIT {
        return Err("Q2_0 configuration exceeds 1 MiB".into());
    }
    let config: Value = serde_json::from_slice(&bytes).map_err(|error| error.to_string())?;
    if config["backend"] != "metal"
        || config["model_name"] != "qwen3.8-flash-next-q2_0"
        || !(config["lib_dirs"].is_null()
            || config["lib_dirs"].as_array().is_some_and(Vec::is_empty))
        || !config["vision"].is_null()
    {
        return Err("Select a standard prepared Metal Q2_0 text configuration".into());
    }
    let cwd = match config["cwd"].as_str() {
        Some(path) if Path::new(path).is_absolute() => PathBuf::from(path),
        None if config["cwd"].is_null() => source
            .parent()
            .filter(|path| path.is_absolute())
            .ok_or("Missing Q2_0 working directory")?
            .to_path_buf(),
        _ => return Err("The Q2_0 working directory must be absolute".into()),
    };
    if !config["tokenizer"]
        .as_str()
        .filter(|path| !path.is_empty())
        .is_some_and(|path| cwd.join(path).join("vocab.json").is_file())
    {
        return Err("The prepared Q2_0 tokenizer is missing".into());
    }
    let args = config["args"]
        .as_array()
        .ok_or("Missing Q2_0 engine arguments")?;
    for (flag, directory) in [
        ("--pack", true),
        ("--native", false),
        ("--ple-gguf", false),
        ("--expert-profile", false),
    ] {
        let path = args
            .windows(2)
            .find(|pair| pair[0] == flag)
            .and_then(|pair| pair[1].as_str())
            .filter(|path| !path.is_empty())
            .map(|path| cwd.join(path))
            .filter(|path| {
                if directory {
                    path.is_dir()
                } else {
                    path.is_file()
                }
            });
        if path.is_none() {
            return Err(format!("The prepared Q2_0 asset for {flag} is missing"));
        }
    }
    Ok((config, cwd))
}

fn write_binding(mut config: Value, cwd: &Path, root: &Path, target: &Path) -> Result<(), String> {
    let executable = root.join(METAL);
    if !executable.is_file() || !root.join("terminal/serve/server.py").is_file() {
        return Err("The split Strata runtime is incomplete".into());
    }
    // Preserve relative references to the prepared pack, shards and tokenizer.
    config["cwd"] = json!(cwd);
    config["exe"] = json!(executable);
    config["log"] = json!(target.with_extension("log"));
    let rendered = serde_json::to_vec_pretty(&config).map_err(|error| error.to_string())?;
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut output = options.open(target).map_err(io_error)?;
    if let Err(error) = output.write_all(&rendered).and_then(|()| output.sync_all()) {
        let _ = fs::remove_file(target);
        return Err(error.to_string());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn migrates_only_reviewed_managed_config_with_existing_assets() {
        let data = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let old = data.join("Strata-metal-v1");
        let new = data.join("strata-runtimes/test-install");
        for dir in [
            old.join("pack"),
            old.join("tokenizer"),
            new.join("terminal/serve"),
            new.join("engine/build-metal"),
            data.join("python-3.12.16/bin"),
        ] {
            fs::create_dir_all(dir).unwrap();
        }
        for path in [
            old.join("native.gguf"),
            old.join("ple.gguf"),
            old.join("profile.bin"),
            old.join("tokenizer/vocab.json"),
            new.join("terminal/serve/server.py"),
            new.join("engine/build-metal/strata"),
            data.join("python-3.12.16/bin/python3"),
        ] {
            fs::write(path, b"").unwrap();
        }
        let path = old.join("strata-q2_0.json");
        let legacy = json!({
            "backend": "metal", "model_name": "qwen3.8-flash-next-q2_0",
            "exe": old.join("build-metal/strata"),
            "tokenizer": "tokenizer",
            "args": ["--pack", "pack", "--native", "native.gguf", "--ple-gguf", "ple.gguf", "--expert-profile", "profile.bin"],
        });
        fs::write(&path, legacy.to_string()).unwrap();
        let settings = Settings {
            strata_root: old.to_string_lossy().into_owned(),
            config: path.to_string_lossy().into_owned(),
            python: data
                .join("python-3.12.15/bin/python3")
                .to_string_lossy()
                .into_owned(),
            ..Settings::default()
        };
        let (next, staged) = stage(&settings, &data, &new).unwrap().unwrap();
        let migrated: Value = serde_json::from_slice(&fs::read(staged).unwrap()).unwrap();
        assert_eq!(migrated["args"], legacy["args"]);
        assert_eq!(migrated["cwd"], json!(old));
        assert_eq!(
            migrated["exe"],
            json!(new.join("engine/build-metal/strata"))
        );
        assert_eq!(fs::read_to_string(path).unwrap(), legacy.to_string());
        assert!(next.python.ends_with("python-3.12.16/bin/python3"));
        assert!(stage(&next, &data, &new).unwrap().is_none());

        // Previous builds moved the executable into v2 while keeping the v1
        // working directory for already-prepared assets.
        let split = data.join("Strata-metal-v2");
        fs::create_dir_all(&split).unwrap();
        let split_config = split.join(format!(
            "strata-q2_0-migrated-{}.json",
            uuid::Uuid::new_v4()
        ));
        let mut prior_migration = legacy.clone();
        prior_migration["cwd"] = json!(old);
        prior_migration["exe"] = json!(split.join(METAL));
        fs::write(&split_config, prior_migration.to_string()).unwrap();
        let split_settings = Settings {
            strata_root: split.to_string_lossy().into_owned(),
            config: split_config.to_string_lossy().into_owned(),
            ..settings.clone()
        };
        let (_, staged) = stage(&split_settings, &data, &new).unwrap().unwrap();
        let migrated: Value = serde_json::from_slice(&fs::read(staged).unwrap()).unwrap();
        assert_eq!(migrated["cwd"], json!(old));
        assert_eq!(migrated["args"], legacy["args"]);
        assert_eq!(
            fs::read_to_string(split_config).unwrap(),
            prior_migration.to_string()
        );

        fs::remove_file(old.join("profile.bin")).unwrap();
        assert!(stage(&settings, &data, &new).is_err());
        fs::remove_dir_all(data).unwrap();
    }
}
