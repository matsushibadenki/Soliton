//! Read-only preflight. No Python execution, model loading, settings changes or writes.
//! Eligibility covers the existing offline adapter experiment, never production approval.
use super::{Draft, Studio};
use crate::{
    capabilities::mlx_layout, engine::Engine, memory_usage, model_compatibility::numbered_shard,
    preparation,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{collections::BTreeSet, fs, io::Read, path::Path};

const MIB: u64 = 1024 * 1024;
type Reason = &'static str;

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
#[serde(rename_all = "camelCase")]
pub(super) struct Budget {
    #[serde(skip)]
    pub(super) gemma_numeric_context: bool,
    weights_bytes: u64,
    adapter_bytes: u64,
    optimizer_and_gradient_bytes: u64,
    activation_bytes: u64,
    workspace_bytes: u64,
    required_bytes: u64,
    // Present only until the worker has supplied its exact template lengths.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    short_required_bytes: Option<u64>,
    available_bytes: Option<u64>,
    pub limit_bytes: Option<u64>,
    disk_required_bytes: u64,
    disk_free_bytes: Option<u64>,
    export_disk_bytes: u64,
    pub peak_bytes: Option<u64>,
}

struct Source {
    layout: Option<&'static str>,
    quantized: bool,
    short_profile: bool,
    width: u64,
    layers: u64,
    vocab: u64,
    weights: u64,
}

fn nonempty(path: &Path) -> Option<u64> {
    let m = path.metadata().ok()?;
    (m.is_file() && m.len() > 0).then_some(m.len())
}

fn config(path: &Path) -> Result<Value, Reason> {
    if nonempty(path).is_none_or(|n| n > MIB) {
        return Err("config");
    }
    let mut bytes = Vec::new();
    fs::File::open(path)
        .and_then(|f| f.take(MIB + 1).read_to_end(&mut bytes))
        .map_err(|_| "config")?;
    if bytes.len() as u64 > MIB {
        return Err("config");
    }
    serde_json::from_slice(&bytes).map_err(|_| "config")
}

// Check the advertised payload extent without reading tensor data. The loader
// remains responsible for dtype, shape and architecture compatibility.
fn weight_size(path: &Path) -> Option<u64> {
    nonempty(path)?;
    let mut file = fs::File::open(path).ok()?;
    let size = file.metadata().ok()?.len();
    let mut prefix = [0; 8];
    file.read_exact(&mut prefix).ok()?;
    let len = u64::from_le_bytes(prefix);
    if !(2..=8 * MIB).contains(&len) || size <= 8 + len {
        return None;
    }
    let mut header = vec![0; len as usize];
    file.read_exact(&mut header).ok()?;
    let fields: serde_json::Map<String, Value> = serde_json::from_slice(&header).ok()?;
    let mut ranges = Vec::new();
    for (name, tensor) in fields {
        if name == "__metadata__" {
            continue;
        }
        let [start, end] = tensor["data_offsets"].as_array()?.as_slice() else {
            return None;
        };
        ranges.push((start.as_u64()?, end.as_u64()?));
    }
    ranges.sort_unstable();
    let mut cursor = 0;
    for (start, end) in ranges {
        if start != cursor || end < start {
            return None;
        }
        cursor = end;
    }
    (cursor == size - 8 - len).then_some(size)
}

#[cfg(test)]
pub(super) fn fixture_weights() -> Vec<u8> {
    let header = br#"{"test":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}"#;
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header);
    file.extend_from_slice(&[1, 2]);
    file
}

fn source(d: &Draft) -> Result<Source, Reason> {
    let dir = Path::new(d.model.trim());
    if !dir.is_absolute() {
        return Err("model");
    }
    if dir
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        return Err("gguf");
    }
    if !dir.is_dir() {
        return Err("model");
    }
    let c = config(&dir.join("config.json"))?;
    let dimension = |key: &str, max| {
        c[key]
            .as_u64()
            .filter(|&n| n > 0 && n <= max)
            .ok_or("config")
    };
    let width = dimension("hidden_size", 131072)?;
    let layers = dimension("num_hidden_layers", 1024)?;
    let vocab = dimension("vocab_size", 4_194_304)?;
    if !d.auto_recipe && u64::from(d.layers) > layers {
        return Err("layers");
    }
    if !["tokenizer.json", "tokenizer.model"]
        .iter()
        .any(|n| nonempty(&dir.join(n)).is_some())
    {
        return Err("tokenizer");
    }
    let mut weights = 0u64;
    let mut parts = BTreeSet::new();
    let mut expected = None;
    for (i, entry) in fs::read_dir(dir).map_err(|_| "model")?.enumerate() {
        if i >= 4096 {
            return Err("weights");
        }
        let entry = entry.map_err(|_| "weights")?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if !name.ends_with(".safetensors") {
            continue;
        }
        let (index, total) = if name == "model.safetensors" {
            (1, 1)
        } else {
            let Some(("model", index, total)) = numbered_shard(name, ".safetensors") else {
                return Err("weights");
            };
            (index, total)
        };
        if *expected.get_or_insert(total) != total || !parts.insert(index) {
            return Err("weights");
        }
        weights = weights
            .checked_add(weight_size(&entry.path()).ok_or("weights")?)
            .ok_or("weights")?;
    }
    if expected != Some(parts.len() as u32) || weights > (1 << 50) {
        return Err("weights");
    }
    let python = Path::new(d.python.trim());
    if !python.is_absolute() || !python.is_file() {
        return Err("python");
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if python
            .metadata()
            .map_err(|_| "python")?
            .permissions()
            .mode()
            & 0o111
            == 0
        {
            return Err("python");
        }
    }
    Ok(Source {
        layout: mlx_layout(&c),
        short_profile: mlx_layout(&c) == Some("Gemma 2 2B")
            && vocab == 256000
            && c["intermediate_size"] == 9216
            && c["num_attention_heads"] == 8
            && c["num_key_value_heads"] == 4
            && c["head_dim"] == 256
            && c["quantization"]["bits"] == 4
            && c["quantization"]["group_size"] == 64,
        quantized: !c["quantization"].is_null() || !c["quantization_config"].is_null(),
        width,
        layers,
        vocab,
        weights,
    })
}

impl Budget {
    #[cfg(all(test, target_os = "macos"))]
    pub(super) fn test_limit(limit: u64) -> Self {
        Self {
            limit_bytes: Some(limit),
            ..Self::default()
        }
    }

    // Batch 1, 512 tokens, rank 8. Allow 7 projections with combined input and
    // output widths up to 24h per layer, FP32 params, gradients and Adam moments.
    // These are planning estimates. The physical footprint monitor is independent.
    fn estimate(s: &Source, d: &Draft, available: Option<u64>, disk: Option<u64>) -> Self {
        // Candidates run sequentially, but rejected artifacts remain on disk.
        let layers = if d.auto_recipe {
            super::evaluation::RECIPES
                .iter()
                .map(|r| r.layers)
                .max()
                .unwrap()
        } else {
            d.layers
        };
        let adapter = 24 * s.width * 8 * u64::from(layers) * 4;
        // The read-only planner cannot assume that labels are short or that
        // the selected MLX-LM supports answer-only projection. In the measured
        // Gemma profile a single vocabulary buffer undercounted long answers.
        // Reserve logits, loss workspace and backward output at the row limit.
        let vocab_buffers = if s.layout == Some("Gemma 2 2B") { 3 } else { 1 };
        let activation = 512 * 4 * (s.width * (s.layers + 32) + vocab_buffers * s.vocab);
        let workspace = 768 * MIB + s.weights / 8;
        let auto = available.map(|n| n.saturating_sub((n / 5).max(1024 * MIB)));
        let requested = u64::from(d.memory_limit_mib) * MIB;
        let limit_bytes = match (requested, auto) {
            (0, _) => auto,
            (cap, Some(safe)) => Some(cap.min(safe)),
            (cap, None) => Some(cap),
        };
        let required_bytes = s.weights + adapter * 4 + activation + workspace;
        // Keep all hidden-state and workspace headroom. Only the vocabulary
        // buffers shrink, and only for the calibrated answer-only projection.
        let short_required_bytes = (s.short_profile && layers <= 2 && d.max_tokens <= 128)
            .then(|| required_bytes - (512 - 32) * 4 * 3 * s.vocab);
        let disk_required_bytes = adapter * (if d.auto_recipe { 6 } else { 3 }) + 64 * MIB;
        Self {
            gemma_numeric_context: s.short_profile,
            weights_bytes: s.weights,
            adapter_bytes: adapter,
            optimizer_and_gradient_bytes: 3 * adapter,
            activation_bytes: activation,
            workspace_bytes: workspace,
            required_bytes,
            short_required_bytes,
            available_bytes: available,
            limit_bytes,
            disk_required_bytes,
            disk_free_bytes: disk,
            export_disk_bytes: disk_required_bytes + 2 * s.weights,
            peak_bytes: None,
        }
    }
    fn conditional(&self) -> bool {
        self.short_required_bytes.is_some()
            && self.limit_bytes.is_some_and(|n| self.required_bytes > n)
    }

    // Recheck the profile after Python startup, before relying on a smaller projection.
    pub(super) async fn recheck_source(&self, draft: &Draft) -> Result<(), Reason> {
        if !draft.auto_recipe && !self.gemma_numeric_context && self.short_required_bytes.is_none()
        {
            return Ok(());
        }
        let d = draft.clone();
        let current = tokio::task::spawn_blocking(move || source(&d))
            .await
            .map_err(|_| "model")??;
        if !current.short_profile || current.weights != self.weights_bytes {
            return Err("modelChanged");
        }
        Ok(())
    }

    // Never accept a worker-supplied byte estimate or raise the original cap.
    pub(super) fn resolve_tokens(&mut self, d: &Draft, event: &Value) -> Result<(), Reason> {
        #[derive(Deserialize)]
        struct Counts {
            training: Vec<u64>,
            supervised: Vec<u64>,
            evaluation: Vec<u64>,
        }
        let counts: Counts =
            serde_json::from_value(event["tokenCounts"].clone()).map_err(|_| "data")?;
        let qualified =
            event["versions"]["mlx-lm"] == "0.32.0" && event["versions"]["mlx"] == "0.32.2";
        let mixture = if qualified && self.gemma_numeric_context {
            super::prompts::mixture(d)
        } else {
            None
        };
        if &event["mixture"] != mixture.as_ref().unwrap_or(&Value::Null) {
            return Err("data");
        }
        let rows = d.training.len()
            + mixture
                .as_ref()
                .and_then(|plan| plan["training"].as_array())
                .map_or(0, Vec::len);
        if counts.training.len() != rows
            || counts.supervised.len() != rows
            || counts.evaluation.len() != d.evaluation.len()
            || counts
                .training
                .iter()
                .zip(&counts.supervised)
                .any(|(&len, &targets)| targets == 0 || targets >= len || len > 512)
            || counts.evaluation.iter().any(|n| !(1..=512).contains(n))
        {
            return Err("data");
        }
        if d.auto_recipe && !qualified {
            return Err("trialRuntime");
        }
        if let Some(short) = self.short_required_bytes.take() {
            if qualified
                && counts
                    .training
                    .iter()
                    .chain(&counts.evaluation)
                    .all(|&n| n <= 128)
                && counts.supervised.iter().all(|&n| n <= 32)
            {
                self.activation_bytes -= self.required_bytes - short;
                self.required_bytes = short;
            }
        }
        self.problem().map_or(Ok(()), Err)
    }

    fn problem(&self) -> Option<Reason> {
        let minimum = self.short_required_bytes.unwrap_or(self.required_bytes);
        if self.limit_bytes.is_some_and(|n| minimum > n) {
            Some("memory")
        } else if self
            .disk_free_bytes
            .is_some_and(|n| self.disk_required_bytes > n)
        {
            Some("disk")
        } else if self.available_bytes.is_none() || self.disk_free_bytes.is_none() {
            Some("capacity")
        } else {
            None
        }
    }
    // MLX reports decimal GB as a high-water mark. It overlaps the macOS
    // physical footprint. Check both independently, never add them.
    pub fn check_allocator(&self, peak_gb: Option<f64>) -> Result<(), Reason> {
        let gb = peak_gb
            .filter(|v| v.is_finite() && *v >= 0.0)
            .ok_or("Invalid MLX memory reading")?;
        if self
            .limit_bytes
            .is_some_and(|limit| (gb * 1e9).round() > limit as f64)
        {
            return Err("memoryExceeded");
        }
        Ok(())
    }

    pub fn observe(&mut self, bytes: u64) -> Result<(), Reason> {
        self.peak_bytes = Some(bytes.max(self.peak_bytes.unwrap_or(0)));
        if self.limit_bytes.is_some_and(|limit| bytes > limit) {
            Err("memoryExceeded")
        } else {
            Ok(())
        }
    }
}

#[derive(Serialize, Clone, Copy)]
#[serde(rename_all = "camelCase", tag = "state", content = "reason")]
enum Decision {
    Eligible(Reason),
    Review(Reason),
    Blocked(Reason),
}
#[derive(Serialize)]
struct Target {
    engine: Engine,
    train: Decision,
    convert: Decision,
    verify: Decision,
    apply: Decision,
}
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Plan {
    pub budget: Option<Budget>,
    pub blocker: Option<Reason>,
    #[serde(skip_serializing_if = "Option::is_none")]
    family_issue: Option<super::FamilyIssue>,
    targets: Vec<Target>,
}

fn target(
    engine: Engine,
    s: Option<&Source>,
    blocker: Option<Reason>,
    budget: Option<&Budget>,
    mlx_lm: bool,
) -> Target {
    use Decision::*;
    let blocked = |why| Target {
        engine,
        train: Blocked(why),
        convert: Blocked(why),
        verify: Blocked(why),
        apply: Blocked(why),
    };
    match engine {
        Engine::Lfm3Omni => {
            return Target {
                train: Review("omniSource"),
                ..blocked("pinnedPair")
            }
        }
        Engine::Photon => {
            return Target {
                train: Review("readout"),
                convert: Blocked("readout"),
                verify: Review("evidence"),
                apply: Blocked("activation"),
                engine,
            }
        }
        _ => {}
    }
    let Some(s) = s else {
        return blocked(blocker.unwrap_or("model"));
    };
    let (conversion, qualification) = match engine {
        Engine::Strata if s.layout == Some("Gemma 3 1B IT") && !s.quantized => {
            ("ggufExport", "metal")
        }
        Engine::MlxPrefix if s.layout == Some("Gemma 2 2B") => ("fusion", "cache"),
        Engine::VllmApple if mlx_lm => ("fusion", "runtime"),
        Engine::VllmApple => return blocked("backend"),
        _ => return blocked("layout"),
    };
    let train = if let Some(reason) = blocker {
        Blocked(reason)
    } else if budget.is_some_and(Budget::conditional) {
        Review("tokenCheck")
    } else if s.layout.is_none() {
        Review("loader")
    } else {
        Eligible(if s.quantized { "qlora" } else { "lora" })
    };
    let convert =
        if budget.is_some_and(|b| b.disk_free_bytes.is_some_and(|n| n < b.export_disk_bytes)) {
            Blocked("exportDisk")
        } else {
            Review(conversion)
        };
    Target {
        engine,
        train,
        convert,
        verify: Review(qualification),
        apply: Blocked("activation"),
    }
}

fn plan(d: &Draft, available: Option<u64>, disk: Option<u64>, mlx_lm: bool) -> Plan {
    let src = source(d);
    let budget = src
        .as_ref()
        .ok()
        .map(|s| Budget::estimate(s, d, available, disk));
    let family_issue = d.family_issue();
    let blocker = src
        .as_ref()
        .err()
        .copied()
        .or_else(|| (d.auto_recipe && !src.as_ref().ok()?.short_profile).then_some("trialModel"))
        .or_else(|| {
            (src.as_ref().ok()?.short_profile && super::prompts::copy_overlap(d))
                .then_some("leakage")
        })
        .or_else(|| budget.as_ref()?.problem())
        .or_else(|| family_issue.as_ref().map(|issue| issue.reason))
        .or_else(|| {
            d.validate(true).err().map(|e| match e.as_str() {
                super::HELD_OUT_ERROR => "leakage",
                "trialLanguages" => "trialLanguages",
                "developmentCoverage" => "developmentCoverage",
                "finalCoverage" => "finalCoverage",
                _ => "data",
            })
        });
    let targets = [
        Engine::VllmApple,
        Engine::MlxPrefix,
        Engine::Strata,
        Engine::Photon,
        Engine::Lfm3Omni,
    ]
    .into_iter()
    .map(|engine| target(engine, src.as_ref().ok(), blocker, budget.as_ref(), mlx_lm))
    .collect();
    Plan {
        budget,
        blocker,
        family_issue,
        targets,
    }
}

pub(super) async fn inspect(studio: &Studio, d: &Draft) -> Result<Plan, String> {
    let storage = studio.storage.lock().await.clone();
    let parent = storage
        .as_deref()
        .and_then(Path::parent)
        .unwrap_or(&studio.root)
        .join(".soliton-knowledge");
    let mlx_lm = studio.settings.read().await.vllm.backend == "mlx_lm";
    let total = studio.memory_bytes;
    let draft = d.clone();
    tokio::task::spawn_blocking(move || {
        let disk = preparation::free_bytes(&parent);
        plan(
            &draft,
            memory_usage::read(total).map(|m| m.available_bytes),
            disk,
            mlx_lm,
        )
    })
    .await
    .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::path::PathBuf;

    struct Fixture(PathBuf);
    impl Fixture {
        fn new() -> Self {
            let root = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
            fs::create_dir(&root).unwrap();
            fs::write(root.join("model.safetensors"), fixture_weights()).unwrap();
            fs::write(root.join("tokenizer.json"), "{}").unwrap();
            Self(root)
        }
        fn draft(&self, kind: &str, width: u64, quantized: bool) -> Draft {
            let mut config = json!({"model_type":kind,"hidden_size":width,"num_hidden_layers":26,"vocab_size":256000});
            if quantized {
                config["quantization"] = json!({"bits":4});
            }
            fs::write(self.0.join("config.json"), config.to_string()).unwrap();
            Draft {
                model: self.0.to_string_lossy().into(),
                python: std::env::current_exe().unwrap().to_string_lossy().into(),
                ..super::super::tests::draft()
            }
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }
    const ROOM: Option<u64> = Some(16 * 1024 * MIB);
    #[test]
    fn five_targets_distinguish_training_from_deployment() {
        let f = Fixture::new();
        let d = f.draft("gemma2", 2304, true);
        let result = json!(plan(&d, ROOM, ROOM, true));
        assert!(result["blocker"].is_null());
        let rows = result["targets"].as_array().unwrap();
        assert_eq!(rows.len(), 5);
        for (row, (name, reason)) in rows.iter().zip([
            ("vllmApple", "qlora"),
            ("mlxPrefix", "qlora"),
            ("strata", "layout"),
            ("photon", "readout"),
            ("lfm3Omni", "omniSource"),
        ]) {
            assert_eq!(row["engine"], name);
            assert_eq!(row["train"]["reason"], reason);
            assert_eq!(row["apply"]["state"], "blocked");
        }
        assert_eq!(rows[1]["verify"]["reason"], "cache");
        assert_eq!(rows[4]["convert"]["reason"], "pinnedPair");
        assert_eq!(
            json!(plan(&d, ROOM, ROOM, false))["targets"][0]["train"]["reason"],
            "backend"
        );
        let d = f.draft("gemma3_text", 1152, false);
        let result = json!(plan(&d, ROOM, ROOM, true));
        assert_eq!(result["targets"][2]["train"]["reason"], "lora");
        assert_eq!(result["targets"][2]["convert"]["reason"], "ggufExport");
        assert_eq!(result["targets"][1]["train"]["state"], "blocked");
        let d = f.draft("other", 1152, false);
        assert_eq!(
            json!(plan(&d, ROOM, ROOM, true))["targets"][0]["train"]["state"],
            "review"
        );
    }

    #[test]
    fn selection_budgets_both_artifacts_and_rejects_unqualified_runtimes() {
        let f = Fixture::new();
        let mut d = f.draft("gemma3_text", 1152, false);
        d.auto_recipe = true;
        assert_eq!(plan(&d, ROOM, ROOM, true).blocker, Some("trialModel"));
        let s = Source {
            layout: Some("Gemma 2 2B"),
            short_profile: true,
            quantized: true,
            width: 2304,
            layers: 26,
            vocab: 256000,
            weights: 1_470_988_882,
        };
        d.layers = 1;
        let mut b = Budget::estimate(&s, &d, ROOM, ROOM);
        assert!(b.short_required_bytes.is_none());
        assert_eq!(b.required_bytes, 4_363_334_300);
        assert_eq!(b.disk_required_bytes, b.adapter_bytes * 6 + 64 * MIB);
        let event = json!({"versions":{"mlx":"0.32.2","mlx-lm":"other"},
            "tokenCounts":{"training":[20],"supervised":[4],"evaluation":[10,10,10,10]}});
        assert_eq!(b.resolve_tokens(&d, &event), Err("trialRuntime"));
        d.memory_limit_mib = 3072;
        assert_eq!(
            Budget::estimate(&s, &d, ROOM, ROOM).problem(),
            Some("memory")
        );
    }

    #[test]
    fn malformed_sources_incomplete_shards_and_leakage() {
        let f = Fixture::new();
        let mut d = f.draft("gemma2", 2304, true);
        d.evaluation[0].prompt = " Training   QUESTION ".into();
        assert_eq!(plan(&d, ROOM, ROOM, true).blocker, Some("leakage"));
        d.layers = 27;
        assert_eq!(plan(&d, ROOM, ROOM, true).blocker, Some("layers"));
        d.layers = 4;
        fs::rename(
            f.0.join("model.safetensors"),
            f.0.join("model-00001-of-00002.safetensors"),
        )
        .unwrap();
        assert_eq!(plan(&d, ROOM, ROOM, true).blocker, Some("weights"));
        fs::write(f.0.join("model-00002-of-00002.safetensors"), "part").unwrap();
        assert_eq!(plan(&d, ROOM, ROOM, true).blocker, Some("weights"));
        let shard = f.0.join("model-00002-of-00002.safetensors");
        let bytes = fixture_weights();
        fs::write(&shard, &bytes[..bytes.len() - 1]).unwrap();
        assert_eq!(plan(&d, ROOM, ROOM, true).blocker, Some("weights"));
        fs::write(shard, &bytes).unwrap();
        assert_eq!(
            plan(&d, ROOM, ROOM, true).budget.unwrap().weights_bytes,
            (2 * bytes.len()) as u64
        );
        fs::write(
            f.0.join("config.json"),
            r#"{"hidden_size":18446744073709551615}"#,
        )
        .unwrap();
        assert_eq!(plan(&d, ROOM, ROOM, true).blocker, Some("config"));
        d.model = "/test.GGUF".into();
        assert_eq!(plan(&d, ROOM, ROOM, true).blocker, Some("gguf"));
    }

    #[test]
    fn preflight_locates_missing_and_cross_partition_family_ids() {
        let f = Fixture::new();
        let mut d = f.draft("gemma2", 2304, true);
        d.evaluation[2].family = "Group1".into();
        let preview = json!(plan(&d, ROOM, ROOM, true));
        assert_eq!(preview["blocker"], "familyMissing");
        assert_eq!(preview["familyIssue"]["section"], "training");
        assert_eq!(preview["familyIssue"]["row"], 1);
        d.training[0].family = "group1".into();
        for row in &mut d.evaluation[..2] {
            row.family = "Other".into();
        }
        let preview = json!(plan(&d, ROOM, ROOM, true));
        assert_eq!(preview["blocker"], "familyOverlap");
        assert_eq!(preview["familyIssue"]["row"], 3);
        assert_eq!(preview["familyIssue"]["training"], 1);
    }

    #[test]
    fn mixture_requires_the_declared_schedule_and_all_token_counts() {
        let mut d = Draft {
            layers: 2,
            steps: 30,
            ..Draft::default()
        };
        d.training[0].prompt = "Amount ZX2".into();
        d.training[0].response = "51".into();
        d.training.push(d.training[0].clone());
        d.training[1].prompt = "ZX2の値".into();
        let b = Budget {
            available_bytes: Some(1 << 33),
            disk_free_bytes: Some(1 << 33),
            limit_bytes: Some(1 << 32),
            gemma_numeric_context: true,
            ..Budget::default()
        };
        let mut event = json!({"versions":{"mlx":"0.32.2","mlx-lm":"0.32.0"},
          "tokenCounts":{"training":[20,19],"supervised":[4,4],"evaluation":[10,10,10,10]}});
        assert_eq!(b.clone().resolve_tokens(&d, &event), Err("data"));
        event["mixture"] = super::super::prompts::mixture(&d).unwrap();
        assert_eq!(b.clone().resolve_tokens(&d, &event), Err("data"));
        event["tokenCounts"]["training"] = json!(vec![20; 8]);
        event["tokenCounts"]["supervised"] = json!(vec![4; 8]);
        assert_eq!(b.clone().resolve_tokens(&d, &event), Ok(()));
        event["tokenCounts"]["training"][7] = json!(513);
        assert_eq!(b.clone().resolve_tokens(&d, &event), Err("data"));
        event["tokenCounts"]["training"][7] = json!(20);
        event["mixture"]["every"] = json!(1);
        assert_eq!(b.clone().resolve_tokens(&d, &event), Err("data"));
    }

    #[test]
    fn gemma_long_answer_and_short_allocator_spikes() {
        let mut source = Source {
            layout: Some("Gemma 2 2B"),
            quantized: true,
            short_profile: true,
            width: 2304,
            layers: 26,
            vocab: 256000,
            weights: 1_470_988_882,
        };
        let d = Draft {
            layers: 2,
            memory_limit_mib: 3200,
            ..Draft::default()
        };
        let b = Budget::estimate(&source, &d, ROOM, ROOM);
        assert!(b.conditional());
        assert_eq!(b.problem(), None);
        let counts = json!({"versions":{"mlx-lm":"0.32.0","mlx":"0.32.2"},
            "tokenCounts":{"training":[128],"supervised":[32],"evaluation":[128,1,2,3]}});
        let mut short = b.clone();
        short.resolve_tokens(&d, &counts).unwrap();
        assert_eq!(short.required_bytes, 2_846_306_972);
        assert_eq!(short.limit_bytes, b.limit_bytes);
        assert!(short.short_required_bytes.is_none());
        for (key, value) in [("training", 129), ("supervised", 33), ("evaluation", 129)] {
            let mut long = counts.clone();
            long["tokenCounts"][key][0] = json!(value);
            assert_eq!(b.clone().resolve_tokens(&d, &long), Err("memory"));
        }
        let mut invalid = counts.clone();
        invalid["versions"]["mlx-lm"] = json!("other");
        assert_eq!(b.clone().resolve_tokens(&d, &invalid), Err("memory"));
        for bad in [json!([]), json!([0]), json!([128]), json!([1, 2])] {
            invalid["tokenCounts"]["supervised"] = bad;
            assert_eq!(b.clone().resolve_tokens(&d, &invalid), Err("data"));
        }
        assert!(b.required_bytes > 3_502_426_200); // actual 450-token target
        assert!(b.check_allocator(Some(3.3554432)).is_ok());
        assert_eq!(b.check_allocator(Some(3.355443201)), Err("memoryExceeded"));
        for invalid in [None, Some(f64::NAN), Some(-1.0), Some(f64::INFINITY)] {
            assert!(b.check_allocator(invalid).is_err());
        }
        source.layout = None;
        source.short_profile = false;
        assert_eq!(
            Budget::estimate(&source, &d, ROOM, ROOM).required_bytes,
            3_272_290_972
        );
    }

    #[test]
    fn user_cap_never_increases_available_memory_and_failure_keeps_peak() {
        let f = Fixture::new();
        let mut d = f.draft("gemma2", 2304, true);
        assert_eq!(plan(&d, None, ROOM, true).blocker, Some("capacity"));
        assert_eq!(plan(&d, Some(0), ROOM, true).blocker, Some("memory"));
        assert_eq!(plan(&d, ROOM, Some(0), true).blocker, Some("disk"));
        d.memory_limit_mib = 1;
        assert_eq!(plan(&d, ROOM, ROOM, true).blocker, Some("memory"));
        d.memory_limit_mib = 32768;
        let mut b = plan(&d, ROOM, ROOM, true).budget.unwrap();
        let cap = b.limit_bytes.unwrap();
        assert_eq!(cap, ROOM.unwrap() - ROOM.unwrap() / 5);
        assert!(b.observe(cap).is_ok());
        assert!(b.observe(cap - 1).is_ok());
        assert_eq!(b.peak_bytes, Some(cap));
        assert_eq!(b.observe(cap + 1), Err("memoryExceeded"));
        assert_eq!(b.peak_bytes, Some(cap + 1));
        let p = plan(&d, ROOM, Some(b.disk_required_bytes), true);
        assert!(p.blocker.is_none());
        assert_eq!(json!(p)["targets"][0]["convert"]["reason"], "exportDisk");
    }

    #[tokio::test]
    async fn preview_does_not_persist_or_spawn_and_run_rechecks_files() {
        let f = Fixture::new();
        let d = f.draft("gemma2", 2304, true);
        let studio =
            std::sync::Arc::new(Studio::new(f.0.clone(), 0).with_storage(f.0.join("state.json")));
        let apply = super::super::apply;
        let preview = apply(
            studio.clone(),
            json!({"action":"preflight","draft":d,"revision":0}),
        )
        .await
        .unwrap();
        assert_eq!(preview["targets"].as_array().unwrap().len(), 5);
        assert_eq!(
            apply(
                studio.clone(),
                json!({"action":"preflight","draft":d,"revision":1})
            )
            .await
            .unwrap_err(),
            "staleDraft"
        );
        fs::remove_file(f.0.join("model.safetensors")).unwrap();
        assert_eq!(
            apply(
                studio.clone(),
                json!({"action":"run","draft":d,"revision":0,"budget":preview["budget"]})
            )
            .await
            .unwrap_err(),
            "weights"
        );
        assert!(studio.knowledge_job.lock().await.is_none());
        let doc = studio.document.read().await;
        assert_eq!(doc.knowledge.revision, 0);
        assert!(doc.knowledge.experiments.is_empty());
        assert!(!f.0.join(".soliton-knowledge").exists());
        assert!(!f.0.join("state.json").exists());
    }
}
