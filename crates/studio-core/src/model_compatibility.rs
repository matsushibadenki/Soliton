//! Read-only discovery. A loader or model layout match does not qualify a launch.
use crate::{capabilities::mlx_layout, native_gguf::Profile, Settings};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    process::Stdio,
    time::Duration,
};

const PACKED_MANIFEST: &str = "MANIFEST.json";
const PACKED_CODEBOOK: &str = "packed/experts/codebook.safetensors";

pub fn numbered_shard<'a>(name: &'a str, suffix: &str) -> Option<(&'a str, u32, u32)> {
    let (left, total) = name.strip_suffix(suffix)?.rsplit_once("-of-")?;
    let (prefix, index) = left.rsplit_once('-')?;
    let number = |s: &str| {
        if s.len() != 5 || !s.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        s.parse::<u32>().ok()
    };
    let (index, total) = (number(index)?, number(total)?);
    (!prefix.is_empty() && index > 0 && index <= total).then_some((prefix, index, total))
}

#[derive(Default)]
pub struct ModelArtifacts {
    pub config: Value,
    pub gguf_architecture: Option<String>,
    formats: BTreeSet<&'static str>,
    matches: BTreeSet<&'static str>,
    transformer_weights: BTreeSet<String>,
    gguf_shards: BTreeSet<String>,
    packed_manifest: bool,
    packed_codebook: bool,
}

impl ModelArtifacts {
    /// A config applies only to weights in its own directory.
    pub fn add_file(&mut self, name: &str, sha256: Option<&str>, beside_config: bool) {
        let basename = name.rsplit('/').next().unwrap_or(name);
        let file = basename.to_ascii_lowercase();
        if file.ends_with(".gguf") {
            self.formats.insert("GGUF");
            if file.contains("-of-") {
                self.gguf_shards.insert(name.to_owned());
            }
        } else if file.ends_with(".safetensors") {
            self.formats.insert("SafeTensors");
            if beside_config && basename.starts_with("model") && basename.ends_with(".safetensors")
            {
                self.transformer_weights.insert(basename.to_owned());
            }
        }
        self.packed_manifest |= name == PACKED_MANIFEST;
        self.packed_codebook |= name == PACKED_CODEBOOK;
        if let Some(hash) = sha256 {
            for profile in [Profile::Inkling, Profile::Rwkv7] {
                if hash == profile.weights().0 {
                    self.matches.insert(profile.name());
                }
            }
            if hash == crate::omni_runtime::MODEL_HASH {
                self.matches.insert("LFM3-Omni");
            }
            if hash == crate::photon::READER_HASH {
                self.matches.insert("Photon-apple");
            }
        }
    }

    fn complete_transformer_weights(&self) -> bool {
        if self.transformer_weights.is_empty() {
            return false;
        }
        let mut groups = BTreeMap::new();
        for file in &self.transformer_weights {
            if let Some((prefix, _, total)) = numbered_shard(file, ".safetensors") {
                *groups.entry((prefix, total)).or_insert(0) += 1;
            } else if file.contains("-of-") {
                return false;
            }
        }
        groups.into_iter().all(|((_, total), found)| total == found)
    }

    fn add_gguf_header(&mut self, arch: String, bytes: u64) {
        self.formats.insert("GGUF");
        // Size and layout are discovery hints; launch still hashes the payload.
        let engine = match arch.as_str() {
            "inkling2_loop" if bytes == Profile::Inkling.weights().1 => {
                Some(Profile::Inkling.name())
            }
            "rwkv7" if bytes == Profile::Rwkv7.weights().1 => Some(Profile::Rwkv7.name()),
            "lfm3" if bytes == 1_099_630_080 => Some("LFM3-Omni"),
            _ => None,
        };
        if let Some(engine) = engine {
            self.matches.insert(engine);
        }
        self.gguf_architecture = Some(arch);
    }

    pub async fn assess(self, settings: &Settings, strata_configured: bool) -> Value {
        let architecture = self.config["model_type"].as_str().filter(|s| identifier(s));
        let packed_inkling =
            architecture == Some("inkling2_loop") && self.packed_manifest && self.packed_codebook;
        let transformer_weights = self.complete_transformer_weights();
        let artifact_issue = if packed_inkling {
            Some("packedInkling")
        } else if !self.transformer_weights.is_empty() && !transformer_weights {
            Some("missingSafetensorShards")
        } else {
            None
        };
        let mut candidates = self.matches;
        for model in crate::preparation::MODELS {
            let names = crate::local_model::shard_names(model.id);
            let Some(first) = names.first() else { continue };
            if self
                .gguf_shards
                .iter()
                .map(Path::new)
                .filter(|path| path.file_name().and_then(|n| n.to_str()) == Some(first.as_str()))
                .filter_map(Path::parent)
                .any(|parent| {
                    names.iter().all(|n| {
                        self.gguf_shards
                            .contains(parent.join(n).to_string_lossy().as_ref())
                    })
                })
            {
                candidates.insert("Strata");
                break;
            }
        }
        if strata_configured {
            candidates.insert("Strata");
        }
        let mut registry = "notApplicable";
        let mut loader = "MLX LM";
        let dense = transformer_weights && !packed_inkling && self.config["model_file"].is_null();
        if dense {
            match mlx_layout(&self.config) {
                Some("Gemma 3 1B IT") if self.transformer_weights.contains("model.safetensors") => {
                    candidates.insert("Strata");
                }
                Some("Gemma 2 2B") => {
                    candidates.insert("MLX SSD");
                }
                _ => (),
            }
            if let Some(model_type) = architecture {
                let backend = Path::new(&settings.vllm.executable);
                let metal = settings.vllm.backend == "vllm_metal";
                if metal {
                    loader = "vLLM Metal";
                }
                let script = if metal { "vllm" } else { "mlx_lm.server" };
                let python = if backend.ends_with(script) && backend.is_absolute() {
                    backend
                        .canonicalize()
                        .unwrap_or_else(|_| backend.to_owned())
                        .with_file_name("python")
                } else {
                    Path::new(&settings.vllm.python).to_owned()
                };
                registry =
                    loader_registry(&python, model_type, &self.config["architectures"], metal)
                        .await;
                if registry == "matched" {
                    candidates.insert(if metal {
                        "vLLM-Apple / vLLM Metal"
                    } else {
                        "vLLM-Apple / MLX LM"
                    });
                }
            }
        }
        let architecture = if !self.transformer_weights.is_empty() || packed_inkling {
            architecture
        } else {
            self.gguf_architecture.as_deref().filter(|s| identifier(s))
        };
        let reviewed_layout = dense.then(|| mlx_layout(&self.config)).flatten();
        json!({"reviewedLayout":reviewed_layout,"formats":self.formats,"architecture":architecture,"candidates":candidates,"loader":loader,"registry":registry,"artifactIssue":artifact_issue})
    }
}

fn identifier(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s.as_bytes()[0].is_ascii_alphabetic()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
}

async fn loader_registry(
    python: &Path,
    model_type: &str,
    architectures: &Value,
    metal: bool,
) -> &'static str {
    let names: Vec<_> = architectures
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .chain(architectures.as_str())
        .take(16)
        .filter(|name| identifier(name))
        .collect();
    // Pass only identifiers to the installed loader. No repository code, auto_map, or weights.
    let config = json!({"model_type":model_type,"architectures":names});
    if metal && names.is_empty() {
        return "notApplicable";
    }
    let probe = r#"import json,sys
from mlx_lm.utils import _get_classes
config = json.loads(sys.argv[1])
if sys.argv[2] == "metal":
    import vllm_metal
    from vllm.model_executor.models import ModelRegistry
    if not set(config["architectures"]).intersection(ModelRegistry.get_supported_archs()):
        sys.exit(3)
try:
    _get_classes(config)
except ValueError as exc:
    missing = exc.__cause__
    if isinstance(missing, ModuleNotFoundError) and (missing.name or "").startswith("mlx_lm.models."):
        sys.exit(3)
    raise
"#;
    let mut cmd = tokio::process::Command::new(python);
    cmd.args([
        "-I",
        "-B",
        "-c",
        probe,
        &config.to_string(),
        if metal { "metal" } else { "mlx" },
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::null())
    .stderr(Stdio::null())
    .kill_on_drop(true);
    let timeout = Duration::from_secs(if metal { 30 } else { 12 });
    match tokio::time::timeout(timeout, cmd.status()).await {
        Ok(Ok(status)) if status.success() => "matched",
        Ok(Ok(status)) if status.code() == Some(3) => "noMatch",
        _ => "unavailable",
    }
}

pub(crate) async fn local(path: &Path, settings: &Settings, inspection: &Value) -> Value {
    let mut artifacts = ModelArtifacts::default();
    let dir = if path.is_dir() {
        Some(path)
    } else {
        path.parent()
    };
    if let Some(dir) = dir {
        if let Ok((_, config)) = crate::preparation::read_config(&dir.join("config.json")) {
            artifacts.config = config;
        }
        let is_dir = path.is_dir();
        let shard = path
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|name| numbered_shard(name, ".safetensors"));
        if is_dir || shard.is_some() {
            if let Ok(entries) = std::fs::read_dir(dir) {
                for entry in entries.flatten().take(4096) {
                    let name = entry.file_name();
                    let name = name.to_string_lossy();
                    let same_group = shard.is_some_and(|(prefix, _, total)| {
                        numbered_shard(&name, ".safetensors").is_some_and(
                            |(candidate, _, count)| candidate == prefix && count == total,
                        )
                    });
                    if (is_dir || same_group) && entry.path().is_file() {
                        artifacts.add_file(&name, None, true);
                    }
                }
            }
        }
        if is_dir || path.extension().is_some_and(|ext| ext == "safetensors") {
            for file in [PACKED_MANIFEST, PACKED_CODEBOOK] {
                if dir.join(file).is_file() {
                    artifacts.add_file(file, None, false);
                }
            }
        }
        let file = if is_dir {
            dir.join("model.safetensors")
        } else {
            path.to_owned()
        };
        if let Some(name) = file
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|_| file.is_file())
        {
            if let Some(arch) = crate::model_budget::gguf_architecture(&file) {
                if let Ok(meta) = file.metadata() {
                    artifacts.add_gguf_header(arch, meta.len());
                }
            }
            // Compare the small bundled reader by content, even when renamed.
            let hash =
                if std::fs::metadata(&file).is_ok_and(|m| m.len() == crate::photon::READER_BYTES) {
                    use sha2::{Digest, Sha256};
                    use std::io::Read;
                    std::fs::File::open(&file).ok().and_then(|f| {
                        let mut bytes = Vec::new();
                        f.take(crate::photon::READER_BYTES + 1)
                            .read_to_end(&mut bytes)
                            .ok()?;
                        Some(crate::omni_runtime::digest_hex(&Sha256::digest(bytes)))
                    })
                } else {
                    None
                };
            artifacts.add_file(name, hash.as_deref(), true);
        }
    }
    artifacts
        .assess(
            settings,
            matches!(inspection["kind"].as_str(), Some("configured" | "prepare")),
        )
        .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn renamed_pinned_gguf_and_unreviewed_file() {
        let settings = Settings::default();
        let mut artifacts = ModelArtifacts::default();
        artifacts.add_file("any-name.gguf", None, true);
        assert!(artifacts.assess(&settings, false).await["candidates"]
            .as_array()
            .unwrap()
            .is_empty());
        let mut artifacts = ModelArtifacts::default();
        artifacts.add_file("fork/renamed.gguf", Some(Profile::Rwkv7.weights().0), false);
        assert_eq!(
            artifacts.assess(&settings, false).await["candidates"],
            json!(["RWKV-7"])
        );
    }

    #[tokio::test]
    async fn repo_name_and_other_folders_do_not_grant_loader_support() {
        for (file, beside, expected) in [
            ("model.safetensors", true, json!(["MLX SSD"])),
            ("sub/model.safetensors", false, json!([])),
            ("adapter_model.safetensors", true, json!([])),
            ("model.gguf", true, json!([])),
        ] {
            let mut settings = Settings::default();
            settings.vllm.python = "/no/such/interpreter".into();
            let mut artifacts = ModelArtifacts::default();
            artifacts.config =
                json!({"model_type":"gemma2","hidden_size":2304,"num_hidden_layers":26});
            artifacts.add_file(file, None, beside);
            let result = artifacts.assess(&settings, false).await;
            assert_eq!(result["candidates"], expected);
            assert_eq!(
                result["registry"],
                if expected == json!([]) {
                    "notApplicable"
                } else {
                    "unavailable"
                }
            );
        }
    }

    #[tokio::test]
    async fn safetensors_requires_every_numbered_shard_beside_config() {
        let mut settings = Settings::default();
        settings.vllm.python = "/no/such/interpreter".into();
        for (files, complete) in [
            (vec!["model-00001-of-00001.safetensors"], true),
            (vec!["model-00001-of-00002.safetensors"], false),
            (
                vec![
                    "model-00001-of-00002.safetensors",
                    "sub/model-00002-of-00002.safetensors",
                ],
                false,
            ),
            (
                vec![
                    "model-00001-of-00002.safetensors",
                    "model-00002-of-00002.safetensors",
                ],
                true,
            ),
            (
                vec![
                    "model-00001-of-00002.safetensors",
                    "model-00002-of-00003.safetensors",
                ],
                false,
            ),
            (vec!["model-00000-of-00001.safetensors"], false),
        ] {
            let mut artifacts = ModelArtifacts {
                config: json!({"model_type":"gemma2","hidden_size":2304,"num_hidden_layers":26}),
                ..Default::default()
            };
            for file in &files {
                artifacts.add_file(file, None, !file.contains('/'));
            }
            let result = artifacts.assess(&settings, false).await;
            assert_eq!(result["architecture"], "gemma2", "{files:?}");
            if complete {
                assert_eq!(result["candidates"], json!(["MLX SSD"]), "{files:?}");
                assert_eq!(result["artifactIssue"], Value::Null);
            } else {
                assert_eq!(result["candidates"], json!([]), "{files:?}");
                assert_eq!(result["registry"], "notApplicable");
                assert_eq!(result["artifactIssue"], "missingSafetensorShards");
            }
        }
    }

    #[tokio::test]
    async fn local_selection_checks_shard_siblings_and_packed_layout_without_loading_weights() {
        let root =
            std::env::temp_dir().join(format!("soliton-model-layout-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(root.join("packed/experts")).unwrap();
        let config = root.join("config.json");
        std::fs::write(
            &config,
            br#"{"model_type":"gemma2","hidden_size":2304,"num_hidden_layers":26}"#,
        )
        .unwrap();
        let first = root.join("model-00001-of-00002.safetensors");
        std::fs::write(&first, []).unwrap();
        let mut settings = Settings::default();
        settings.vllm.python = "/no/such/interpreter".into();
        let incomplete = local(&first, &settings, &Value::Null).await;
        assert_eq!(incomplete["artifactIssue"], "missingSafetensorShards");
        std::fs::write(root.join("model-00002-of-00002.safetensors"), []).unwrap();
        let complete = local(&first, &settings, &Value::Null).await;
        assert_eq!(complete["candidates"], json!(["MLX SSD"]));
        std::fs::write(&config, br#"{"model_type":"inkling2_loop"}"#).unwrap();
        std::fs::write(
            root.join(PACKED_MANIFEST),
            br#"{"format":"inkling_packed_v1"}"#,
        )
        .unwrap();
        std::fs::write(root.join(PACKED_CODEBOOK), []).unwrap();
        let packed = local(&root, &settings, &Value::Null).await;
        assert_eq!(packed["artifactIssue"], "packedInkling");
        assert_eq!(packed["architecture"], "inkling2_loop");
        assert_eq!(packed["registry"], "notApplicable");
        assert_eq!(packed["candidates"], json!([]));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn strata_shards_must_form_one_complete_set() {
        let names = crate::local_model::shard_names("Q2_0");
        for (folder, expected) in [("a", json!(["Strata"])), ("b", json!([]))] {
            let mut artifacts = ModelArtifacts::default();
            artifacts.add_file(&format!("a/{}", names[0]), None, false);
            artifacts.add_file(&format!("{folder}/{}", names[1]), None, false);
            assert_eq!(
                artifacts.assess(&Settings::default(), false).await["candidates"],
                expected
            );
        }
    }

    #[tokio::test]
    async fn bundled_reader_matches_only_its_contents() {
        let root = crate::photon::resources().join("checkpoints");
        let settings = Settings::default();
        for (file, expected) in [
            ("long-reading-fp16.safetensors", json!(["Photon-apple"])),
            ("dispatch-fp16.safetensors", json!([])),
        ] {
            let result = local(&root.join(file), &settings, &Value::Null).await;
            assert_eq!(result["candidates"], expected);
        }
    }
}
