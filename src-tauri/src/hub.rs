use futures_util::StreamExt;
use std::{
    collections::BTreeMap,
    future::Future,
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const PAUSED: &str = "Download paused; submit the same URL to resume";
const NETWORK_IDLE: Duration = Duration::from_secs(30);

#[derive(Default)]
pub(crate) struct DownloadControl {
    paused: AtomicBool,
    notify: tokio::sync::Notify,
}

impl DownloadControl {
    pub fn pause(&self) {
        self.paused.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    pub fn reset(&self) {
        self.paused.store(false, Ordering::SeqCst);
    }

    fn check(&self) -> Result<(), String> {
        if self.paused.load(Ordering::SeqCst) {
            return Err(PAUSED.into());
        }
        Ok(())
    }

    async fn network<T>(
        &self,
        operation: impl Future<Output = T>,
        idle: Duration,
    ) -> Result<T, String> {
        // Subscribe before checking the flag to cover a pause racing the request.
        let paused = self.notify.notified();
        self.check()?;
        tokio::select! {
            biased;
            _ = paused => Err(PAUSED.into()),
            result = tokio::time::timeout(idle, operation) => {
                result.map_err(|_| "Download stalled; retry to resume".into())
            }
        }
    }
}

fn safe_path(path: &str) -> bool {
    !path.is_empty()
        && path.split('/').all(|p| {
            !p.is_empty()
                && p != "."
                && p != ".."
                && !p.ends_with(".soliton-part")
                && !p.contains(['\\', '%', ':'])
        })
}

struct Repository {
    client: reqwest::Client,
    repo: String,
    sha: String,
    selected: Option<String>,
    files: Vec<serde_json::Value>,
    gguf_architecture: Option<String>,
}

fn auth(request: reqwest::RequestBuilder, token: &str) -> reqwest::RequestBuilder {
    if token.is_empty() {
        request
    } else {
        request.bearer_auth(token)
    }
}

async fn read_json(
    request: reqwest::RequestBuilder,
    limit: usize,
) -> Result<serde_json::Value, String> {
    let mut response = request
        .timeout(std::time::Duration::from_secs(30))
        .send()
        .await
        .map_err(|_| "Repository request failed")?
        .error_for_status()
        .map_err(|e| {
            format!(
                "Repository access failed: {}",
                e.status().map(|s| s.as_u16()).unwrap_or(0)
            )
        })?;
    let mut bytes = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|_| "Repository response interrupted")?
    {
        if chunk.len() > limit - bytes.len() {
            return Err("Repository metadata exceeds the size limit".into());
        }
        bytes.extend_from_slice(&chunk);
    }
    serde_json::from_slice(&bytes).map_err(|_| "Invalid repository metadata".into())
}

fn client() -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(20))
        .redirect(reqwest::redirect::Policy::custom(|a| {
            let h = a.url().host_str().unwrap_or("");
            if a.previous().len() < 10
                && a.url().scheme() == "https"
                && (h == "huggingface.co"
                    || h.ends_with(".huggingface.co")
                    || h.ends_with(".hf.co"))
            {
                a.follow()
            } else {
                a.stop()
            }
        }))
        .build()
        .map_err(|_| "Cannot create download client".into())
}

pub async fn search(
    author: &str,
    model: &str,
    quantization: &str,
    token: &str,
) -> Result<Vec<String>, String> {
    if [author, model, quantization].iter().any(|v| v.len() > 200)
        || (author.is_empty() && model.is_empty() && quantization.is_empty())
    {
        return Err("Enter a Hub author, model or quantization".into());
    }
    let mut query = vec![("limit", "24"), ("sort", "downloads"), ("direction", "-1")];
    for (name, value) in [("author", author), ("search", model)] {
        if !value.is_empty() {
            query.push((name, value));
        }
    }
    if !quantization.is_empty() && author.is_empty() && model.is_empty() {
        query.push(("filter", "gguf"));
    }
    let mut url = reqwest::Url::parse("https://huggingface.co/api/models")
        .map_err(|_| "Invalid Hub API URL")?;
    url.query_pairs_mut().extend_pairs(query);
    let response = read_json(auth(client()?.get(url), token), 1 << 20).await?;
    let rows = response.as_array().ok_or("Invalid model search results")?;
    let repos = rows
        .iter()
        .filter_map(|row| row["id"].as_str())
        .filter(|id| id.split('/').count() == 2 && safe_path(id))
        .map(str::to_owned)
        .collect::<Vec<_>>();
    if quantization.is_empty() || !author.is_empty() || !model.is_empty() {
        return Ok(repos);
    }
    // The Hub model search indexes repository names and tags. Quantization
    // names usually appear on files, so check the candidate GGUF inventories.
    let results = futures_util::stream::iter(repos.into_iter().map(|repo| async move {
        let url = format!("https://huggingface.co/{repo}");
        choices(&url, quantization, token)
            .await
            .map(|files| (!files.is_empty()).then_some(repo))
    }))
    .buffered(6)
    .collect::<Vec<_>>()
    .await;
    if !results.is_empty() && results.iter().all(Result::is_err) {
        return Err("Cannot read Hugging Face model inventories".into());
    }
    Ok(results
        .into_iter()
        .filter_map(|result| result.ok().flatten())
        .collect())
}

fn artifact_url(repo: &str, sha: &str, name: &str) -> Result<reqwest::Url, String> {
    let mut url = reqwest::Url::parse(&format!("https://huggingface.co/{repo}/resolve/{sha}/"))
        .map_err(|_| "Invalid file URL")?;
    url.path_segments_mut()
        .map_err(|_| "Invalid file path")?
        .pop_if_empty()
        .extend(name.split('/'));
    Ok(url)
}

fn matches_quantization(name: &str, quantization: &str) -> bool {
    let normalize = |text: &str| text.to_ascii_lowercase().replace('_', "-");
    let normalized_name = normalize(name);
    let quantization = normalize(quantization.trim());
    quantization.is_empty()
        || normalized_name
            .match_indices(&quantization)
            .any(|(start, quant)| {
                let end = start + quant.len();
                (start == 0 || !name.as_bytes()[start - 1].is_ascii_alphanumeric())
                    && (end == name.len()
                        || (!name.as_bytes()[end].is_ascii_alphanumeric()
                            && name.as_bytes()[end] != b'_'))
            })
}

fn shard_group(name: &str) -> Option<(&str, u32, u32)> {
    studio_core::model_compatibility::numbered_shard(name, ".gguf")
        .filter(|&(_, _, total)| total > 1)
}

#[derive(Default)]
struct GgufShardSet {
    sizes: BTreeMap<u32, Option<u64>>,
    duplicate: bool,
}

impl GgufShardSet {
    fn complete(&self, total: u32) -> bool {
        // The shard parser admits only indices in 1..=total.
        !self.duplicate && self.sizes.len() == total as usize
    }

    fn size(&self) -> Option<u64> {
        self.sizes
            .values()
            .try_fold(0u64, |sum, size| sum.checked_add((*size)?))
    }
}

fn gguf_shard_sets(files: &[serde_json::Value]) -> BTreeMap<(&str, u32), GgufShardSet> {
    let mut sets = BTreeMap::<_, GgufShardSet>::new();
    for file in files {
        if let Some((prefix, index, total)) = file["rfilename"].as_str().and_then(shard_group) {
            let set = sets.entry((prefix, total)).or_default();
            set.duplicate |= set.sizes.insert(index, file["size"].as_u64()).is_some();
        }
    }
    sets
}

fn selected_file(name: &str, selected: Option<&str>) -> bool {
    selected.is_none_or(|selected| {
        name == selected
            || shard_group(selected).is_some_and(|(prefix, _, total)| {
                shard_group(name).is_some_and(|(p, _, n)| p == prefix && n == total)
            })
    })
}

pub async fn choices(
    input: &str,
    quantization: &str,
    token: &str,
) -> Result<Vec<serde_json::Value>, String> {
    let repo = repository(input, token, true).await?;
    download_choices(&repo, quantization)
}

fn download_choices(repo: &Repository, quantization: &str) -> Result<Vec<serde_json::Value>, String> {
    let sets = gguf_shard_sets(&repo.files);
    let download_size = |name, size| match shard_group(name) {
        Some((prefix, _, total)) => sets
            .get(&(prefix, total))
            .filter(|set| set.complete(total))
            .map(GgufShardSet::size),
        None => Some(size),
    };
    if let Some(name) = &repo.selected {
        let bytes = repo
            .files
            .iter()
            .find(|file| file["rfilename"] == *name)
            .and_then(|file| file["size"].as_u64());
        let Some(bytes) = download_size(name, bytes) else {
            return Ok(vec![]);
        };
        let url = artifact_url(&repo.repo, &repo.sha, name)?;
        return Ok(vec![
            serde_json::json!({"name": name, "url": url.as_str(), "bytes": bytes}),
        ]);
    }
    let gguf = repo
        .files
        .iter()
        .filter_map(|file| {
            let name = file["rfilename"].as_str()?;
            name.to_ascii_lowercase()
                .ends_with(".gguf")
                .then_some((name, file["size"].as_u64()))
        })
        .collect::<Vec<_>>();
    if gguf.is_empty() {
        if !matches_quantization(&repo.repo, quantization) {
            return Ok(vec![]);
        }
        let bytes = repo
            .files
            .iter()
            .map(|file| file["size"].as_u64())
            .sum::<Option<u64>>();
        let url = format!("https://huggingface.co/{}/tree/{}", repo.repo, repo.sha);
        return Ok(vec![
            serde_json::json!({"name": repo.repo, "url": url, "bytes": bytes}),
        ]);
    }
    gguf.iter()
        .filter(|(name, _)| matches_quantization(name, quantization))
        .filter(|(name, _)| shard_group(name).is_none_or(|(_, index, _)| index == 1))
        .filter_map(|&(name, bytes)| download_size(name, bytes).map(|size| (name, size)))
        .map(|(name, bytes)| {
            let url = artifact_url(&repo.repo, &repo.sha, name)?;
            Ok(serde_json::json!({"name": name, "url": url.as_str(), "bytes": bytes}))
        })
        .collect()
}

#[derive(Clone, serde::Deserialize, serde::Serialize)]
pub struct VerifiedModel {
    pub id: String,
    name: String,
    repository: String,
    revision: String,
    quantization: String,
    scope: String,
    files: Vec<VerifiedFile>,
}

#[derive(Clone, serde::Deserialize, serde::Serialize)]
struct VerifiedFile {
    name: String,
    bytes: u64,
    sha256: String,
}

pub fn verified_models() -> Vec<VerifiedModel> {
    serde_json::from_str(include_str!("hub-models.json")).expect("valid bundled Hub model manifest")
}

pub fn inventory(base: &Path) -> Vec<serde_json::Value> {
    verified_models()
        .into_iter()
        .map(|model| {
            let dir = base.join(&model.repository).join(&model.revision);
            let ready = model.files.iter().all(|file| {
                dir.join(&file.name)
                    .metadata()
                    .is_ok_and(|m| m.is_file() && m.len() == file.bytes)
            });
            serde_json::json!({"id": model.id, "name": model.name, "repository": model.repository,
            "quantization": model.quantization, "scope": model.scope,
            "bytes": model.files.iter().map(|f| f.bytes).sum::<u64>(), "ready": ready})
        })
        .collect()
}

#[derive(Clone, Copy)]
struct FileIntegrity<'a> {
    bytes: Option<u64>,
    sha256: Option<&'a str>,
}

async fn file_mismatch(
    path: &Path,
    expected: FileIntegrity<'_>,
    control: &DownloadControl,
) -> Result<Option<&'static str>, String> {
    use sha2::{Digest, Sha256};
    let mut source = tokio::fs::File::open(path)
        .await
        .map_err(|e| e.to_string())?;
    let metadata = source.metadata().await.map_err(|e| e.to_string())?;
    if !metadata.is_file() || expected.bytes.is_some_and(|bytes| bytes != metadata.len()) {
        return Ok(Some("File size does not match Hub metadata"));
    }
    let Some(sha256) = expected.sha256 else {
        return Ok(None);
    };
    let mut buffer = vec![0; 1 << 20];
    let mut hash = Sha256::new();
    loop {
        control.check()?;
        let count = source.read(&mut buffer).await.map_err(|e| e.to_string())?;
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
    }
    let digest: String = hash
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    Ok((!digest.eq_ignore_ascii_case(sha256)).then_some("SHA-256 does not match Hub metadata"))
}

async fn publish_file(
    partial: &Path,
    destination: &Path,
    expected: FileIntegrity<'_>,
    control: &DownloadControl,
) -> Result<(), String> {
    let mismatch = file_mismatch(partial, expected, control).await?;
    control.check()?;
    if let Some(error) = mismatch {
        tokio::fs::remove_file(partial)
            .await
            .map_err(|e| e.to_string())?;
        return Err(format!("{error}: {}", destination.display()));
    }
    tokio::fs::hard_link(partial, destination)
        .await
        .map_err(|e| e.to_string())?;
    tokio::fs::remove_file(partial)
        .await
        .map_err(|e| e.to_string())
}

#[derive(Debug, PartialEq, Eq)]
struct TransferSpan {
    start: u64,
    end: Option<u64>,
    total: Option<u64>,
}

fn transfer_span(
    status: reqwest::StatusCode,
    content_range: Option<&str>,
    content_length: Option<u64>,
    offset: u64,
    expected_bytes: Option<u64>,
) -> Result<TransferSpan, String> {
    if status == reqwest::StatusCode::OK {
        if expected_bytes
            .zip(content_length)
            .is_some_and(|(a, b)| a != b)
        {
            return Err("Response size does not match Hub metadata".into());
        }
        let total = expected_bytes.or(content_length);
        return Ok(TransferSpan {
            start: 0,
            end: total,
            total,
        });
    }
    if status != reqwest::StatusCode::PARTIAL_CONTENT {
        return Err(format!("File download failed: {}", status.as_u16()));
    }
    let parse = || {
        let (range, total) = content_range?.strip_prefix("bytes ")?.split_once('/')?;
        let (start, last) = range.split_once('-')?;
        let start = start.parse::<u64>().ok()?;
        let last = last.parse::<u64>().ok()?;
        let end = last.checked_add(1)?;
        let total = total.parse::<u64>().ok()?;
        if start != offset
            || end <= start
            || end > total
            || expected_bytes.is_some_and(|bytes| bytes != total)
            || content_length.is_some_and(|len| len != end - start)
        {
            return None;
        }
        Some(TransferSpan {
            start,
            end: Some(end),
            total: Some(total),
        })
    };
    parse().ok_or_else(|| "Invalid resumed response; retry to resume".into())
}

async fn repository(input: &str, token: &str, inspect: bool) -> Result<Repository, String> {
    let url = reqwest::Url::parse(input).map_err(|_| "Invalid Hugging Face URL")?;
    if url.scheme() != "https"
        || url.host_str() != Some("huggingface.co")
        || url.port().is_some()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some_and(|q| q != "download=true")
    {
        return Err(
            "Use an HTTPS huggingface.co URL without credentials or query parameters".into(),
        );
    }
    let parts: Vec<_> = url
        .path()
        .trim_end_matches('/')
        .split('/')
        .skip(1)
        .map(|part| {
            let decoded = percent_encoding::percent_decode_str(part)
                .decode_utf8()
                .map_err(|_| "Invalid repository path")?;
            if decoded.contains(['/', '?', '#', '\0']) || !safe_path(&decoded) {
                return Err("Invalid repository path");
            }
            Ok(decoded)
        })
        .collect::<Result<_, _>>()?;
    if parts.len() < 2 || !safe_path(&parts.join("/")) {
        return Err("Invalid repository path".into());
    }
    if !parts[..2].iter().all(|s| {
        s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
    }) {
        return Err("Invalid repository name".into());
    }
    let repo = format!("{}/{}", parts[0], parts[1]);
    let (revision, selected) = if parts.len() == 2 {
        ("main", None)
    } else if parts.len() >= 4 && ["tree", "resolve", "blob"].contains(&parts[2].as_ref()) {
        (
            parts[3].as_ref(),
            if parts[2] == "tree" {
                None
            } else {
                Some(parts[4..].join("/"))
            },
        )
    } else {
        return Err("Use a repository, tree, resolve or blob URL".into());
    };
    if parts.get(2).is_some_and(|p| p == "tree") && parts.len() != 4 {
        return Err("Use the repository root tree URL, without a subfolder".into());
    }
    let client = client()?;
    if !revision
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
    {
        return Err("Invalid model revision".into());
    }
    let query = if inspect { "?blobs=true" } else { "" };
    let request = client.get(format!(
        "https://huggingface.co/api/models/{repo}/revision/{revision}{query}"
    ));
    let mut metadata = read_json(auth(request, token), 16 << 20).await?;
    let sha = metadata["sha"]
        .as_str()
        .filter(|s| s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit()))
        .ok_or("Missing immutable repository revision")?
        .to_owned();
    let files = metadata["siblings"]
        .as_array_mut()
        .map(std::mem::take)
        .ok_or("Missing file inventory")?;
    for file in &files {
        if !file["rfilename"].as_str().is_some_and(safe_path) {
            return Err("Invalid repository filename".into());
        }
    }
    if let Some(name) = &selected {
        if !files.iter().any(|f| f["rfilename"].as_str() == Some(name)) {
            return Err("No matching repository file".into());
        }
    }
    let gguf_architecture = metadata["gguf"]["architecture"].as_str().map(str::to_owned);
    Ok(Repository {
        client,
        repo,
        sha,
        selected,
        files,
        gguf_architecture,
    })
}

pub async fn inspect(
    input: &str,
    token: &str,
    settings: &studio_core::Settings,
) -> Result<serde_json::Value, String> {
    let Repository {
        client,
        repo,
        sha,
        selected,
        files,
        gguf_architecture,
    } = repository(input, token, true).await?;
    let parent = selected
        .as_deref()
        .and_then(|s| s.rsplit_once('/'))
        .map(|(p, _)| p);
    let config_path = parent.map_or_else(|| "config.json".into(), |p| format!("{p}/config.json"));
    let mut artifacts = studio_core::model_compatibility::ModelArtifacts::default();
    // The Hub GGUF architecture describes the repository, not arbitrary selected sidecars.
    if selected.is_none() {
        artifacts.gguf_architecture = gguf_architecture;
    }
    if files.iter().any(|f| f["rfilename"] == config_path) {
        let mut url = reqwest::Url::parse(&format!("https://huggingface.co/{repo}/resolve/{sha}/"))
            .map_err(|_| "Invalid configuration URL")?;
        url.path_segments_mut()
            .map_err(|_| "Invalid configuration path")?
            .pop_if_empty()
            .extend(config_path.split('/'));
        artifacts.config = read_json(auth(client.get(url), token), 1 << 20).await?;
    }
    for file in files {
        let name = file["rfilename"].as_str().ok_or("Missing filename")?;
        if selected_file(name, selected.as_deref()) {
            let same_dir = name.rsplit_once('/').map(|(p, _)| p) == parent;
            artifacts.add_file(name, file["lfs"]["sha256"].as_str(), same_dir);
        }
    }
    let mut result = artifacts.assess(settings, false).await;
    result["revision"] = sha.into();
    Ok(result)
}

pub async fn download(
    base: &Path,
    input: &str,
    token: &str,
    language: &str,
    control: &DownloadControl,
    progress: impl Fn(u64, Option<u64>),
) -> Result<String, String> {
    download_selection(base, input, token, language, control, None, progress).await
}

pub async fn download_verified(
    base: &Path,
    id: &str,
    token: &str,
    language: &str,
    control: &DownloadControl,
    progress: impl Fn(u64, Option<u64>),
) -> Result<String, String> {
    let model = verified_models()
        .into_iter()
        .find(|model| model.id == id)
        .ok_or("Unknown verified model")?;
    let url = format!(
        "https://huggingface.co/{}/tree/{}",
        model.repository, model.revision
    );
    download_selection(base, &url, token, language, control, Some(&model), progress).await
}

fn partial_path(destination: &Path) -> Result<std::path::PathBuf, String> {
    let filename = destination.file_name().ok_or("Invalid download filename")?;
    Ok(destination.with_file_name(format!(".{}.soliton-part", filename.to_string_lossy())))
}

async fn existing_bytes(path: &Path) -> Result<Option<u64>, String> {
    match tokio::fs::metadata(path).await {
        Ok(metadata) if metadata.is_file() => Ok(Some(metadata.len())),
        Ok(_) => Err(format!("Expected a regular file: {}", path.display())),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.to_string()),
    }
}

async fn remaining_download_bytes(
    dir: &Path,
    files: &[serde_json::Value],
    control: &DownloadControl,
) -> Result<u64, String> {
    let mut remaining = 0u64;
    for file in files {
        control.check()?;
        let Some(bytes) = file["size"].as_u64() else {
            continue;
        };
        let name = file["rfilename"].as_str().ok_or("Invalid filename")?;
        let destination = dir.join(name);
        if let Some(existing) = existing_bytes(&destination).await? {
            if existing != bytes {
                return Err(format!("File size does not match Hub metadata: {name}. Move the existing file aside before retrying."));
            }
            continue;
        }
        let partial = existing_bytes(&partial_path(&destination)?)
            .await?
            .unwrap_or(0);
        let reusable = if partial <= bytes { partial } else { 0 };
        remaining = remaining.saturating_add(bytes - reusable);
    }
    Ok(remaining)
}

fn check_download_capacity(
    available: Option<u64>,
    remaining: u64,
    language: &str,
) -> Result<(), String> {
    let Some(available) = available.filter(|&bytes| bytes < remaining) else {
        return Ok(());
    };
    let required = remaining as f64 / 1e9;
    let free = available as f64 / 1e9;
    Err(match language {
        "ja" => format!("モデルの保存先の空き容量が不足しています。残りのダウンロードには {required:.2} GB が必要です。空き容量は {free:.2} GB です。"),
        "zh" => format!("模型保存位置的可用空间不足。剩余下载需要 {required:.2} GB，当前可用 {free:.2} GB。"),
        _ => format!("The model destination has {free:.2} GB free. The remaining download needs {required:.2} GB."),
    })
}

fn check_gguf_shard_sets(files: &[serde_json::Value], language: &str) -> Result<bool, String> {
    let sets = gguf_shard_sets(files);
    if let Some((&(prefix, _), _)) = sets.iter().find(|((_, total), set)| !set.complete(*total)) {
        return Err(match language {
            "ja" => format!("分割 GGUF のファイルが揃っていないか、重複しています。{prefix}"),
            "zh" => format!("GGUF 分片缺失或重复。{prefix}"),
            _ => format!("The GGUF set has missing or duplicate shards: {prefix}"),
        });
    }
    Ok(!sets.is_empty())
}

async fn download_selection(
    base: &Path,
    input: &str,
    token: &str,
    language: &str,
    control: &DownloadControl,
    verified: Option<&VerifiedModel>,
    progress: impl Fn(u64, Option<u64>),
) -> Result<String, String> {
    let Repository {
        client,
        repo,
        sha,
        selected,
        files,
        ..
    } = control
        .network(repository(input, token, true), NETWORK_IDLE)
        .await??;
    let mut files = files
        .into_iter()
        .filter(|f| {
            let name = f["rfilename"].as_str().unwrap_or_default();
            if let Some(model) = verified {
                return model.files.iter().any(|f| f.name == name);
            }
            selected_file(name, selected.as_deref())
        })
        .collect::<Vec<_>>();
    let has_shards = check_gguf_shard_sets(&files, language)?;
    if let Some(model) = verified {
        if sha != model.revision
            || files.len() != model.files.len()
            || !model.files.iter().all(|f| {
                files.iter().any(|remote| {
                    remote["rfilename"] == f.name
                        && remote["lfs"]["sha256"] == f.sha256
                        && remote["size"] == f.bytes
                })
            })
        {
            return Err("Hub metadata differs from the verified model".into());
        }
    }
    files.sort_by(|a, b| a["rfilename"].as_str().cmp(&b["rfilename"].as_str()));
    // Finish the projector or later shards before publishing the entry file.
    if verified.is_some() || has_shards {
        files.reverse();
    }
    let bundle_total = files.iter().try_fold(0u64, |total, file| {
        total.checked_add(file["size"].as_u64()?)
    });
    let dir = base.join(&repo).join(&sha);
    let remaining = remaining_download_bytes(&dir, &files, control).await?;
    if remaining != 0 {
        let target = dir.clone();
        let available =
            tokio::task::spawn_blocking(move || studio_core::preparation::free_bytes(&target))
                .await
                .map_err(|error| error.to_string())?;
        control.check()?;
        check_download_capacity(available, remaining, language)?;
    }
    let mut finished = 0u64;
    let mut count = 0;
    for file in files {
        let name = file["rfilename"].as_str().ok_or("Invalid filename")?;
        if !safe_path(name) {
            return Err("Unsafe repository filename".into());
        }
        control.check()?;
        count += 1;
        let destination = dir.join(name);
        // A curated model has already matched this exact inventory above.
        let expected = FileIntegrity {
            bytes: file["size"].as_u64(),
            sha256: file["lfs"]["sha256"].as_str(),
        };
        if let Some(bytes) = existing_bytes(&destination).await? {
            if let Some(error) = file_mismatch(&destination, expected, control).await? {
                return Err(format!(
                    "{error}: {name}. Move the existing file aside before retrying."
                ));
            }
            finished = finished.saturating_add(bytes);
            progress(finished, bundle_total);
            continue;
        }
        let parent = destination.parent().ok_or("Invalid download directory")?;
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(|e| e.to_string())?;
        let partial = partial_path(&destination)?;
        let offset = existing_bytes(&partial).await?.unwrap_or(0);
        if offset > 0 && expected.bytes == Some(offset) {
            publish_file(&partial, &destination, expected, control).await?;
            finished = finished.saturating_add(offset);
            progress(finished, bundle_total);
            continue;
        }
        // A stale temporary file larger than the inventory cannot be resumed.
        let offset = if expected.bytes.is_some_and(|bytes| offset > bytes) {
            0
        } else {
            offset
        };
        let request = auth(client.get(artifact_url(&repo, &sha, name)?), token);
        let request = if offset > 0 {
            request.header("Range", format!("bytes={offset}-"))
        } else {
            request
        };
        let response = control
            .network(request.send(), NETWORK_IDLE)
            .await?
            .map_err(|_| "File request failed; retry to resume")?;
        let span = transfer_span(
            response.status(),
            response
                .headers()
                .get("content-range")
                .and_then(|v| v.to_str().ok()),
            response.content_length(),
            offset,
            expected.bytes,
        )?;
        let total = bundle_total.or(span.total.and_then(|n| finished.checked_add(n)));
        let received = receive_file(response, &partial, span, control, |received| {
            progress(finished.saturating_add(received), total);
        })
        .await?;
        publish_file(&partial, &destination, expected, control).await?;
        finished = finished.saturating_add(received);
    }
    if count == 0 {
        return Err("No matching repository files".into());
    }
    Ok(dir.to_string_lossy().into())
}

async fn receive_file(
    response: reqwest::Response,
    partial: &Path,
    span: TransferSpan,
    control: &DownloadControl,
    progress: impl Fn(u64),
) -> Result<u64, String> {
    control.check()?;
    let mut output = tokio::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .append(span.start > 0)
        .truncate(span.start == 0)
        .open(partial)
        .await
        .map_err(|e| e.to_string())?;
    let mut stream = response.bytes_stream();
    let mut received = span.start;
    let mut last_report = std::time::Instant::now();
    progress(received);
    let transfer = async {
        while let Some(chunk) = control.network(stream.next(), NETWORK_IDLE).await? {
            let chunk = chunk.map_err(|_| "Transfer interrupted; retry to resume")?;
            let next = received
                .checked_add(chunk.len() as u64)
                .filter(|&end| span.end.is_none_or(|limit| end <= limit))
                .ok_or("Response exceeds declared file range; retry to resume")?;
            output.write_all(&chunk).await.map_err(|e| e.to_string())?;
            received = next;
            if last_report.elapsed() >= Duration::from_millis(250) {
                progress(received);
                last_report = std::time::Instant::now();
            }
        }
        Ok::<(), String>(())
    }
    .await;
    // Settle queued writes before a paused or interrupted transfer can be resumed.
    output.sync_all().await.map_err(|e| e.to_string())?;
    transfer?;
    if span.end.is_some_and(|n| n != received) || span.total.is_some_and(|n| n != received) {
        return Err("Incomplete transfer; retry to resume".into());
    }
    progress(received);
    Ok(received)
}

#[cfg(test)]
mod tests {
    #[test]
    fn repository_paths_allow_nested_files_and_reject_unsafe_components() {
        assert!(super::safe_path("weights/model.safetensors"));
        for path in [
            "/absolute",
            "../outside",
            "weights/../outside",
            "weights//file",
            "weights\\file",
            "C:/file",
            "%2e%2e/file",
            "file.soliton-part",
        ] {
            assert!(!super::safe_path(path), "{path}");
        }
    }

    #[test]
    fn quantization_matches_complete_names_and_gguf_shards() {
        use super::{matches_quantization, selected_file, shard_group};
        assert!(matches_quantization(
            "nested/model-AD-IQ3_S.gguf",
            "ad-iq3-s"
        ));
        assert!(matches_quantization(
            "model-Q4_K_M-00002-of-00003.gguf",
            "Q4_K_M"
        ));
        assert!(!matches_quantization("model-Q4_K_M.gguf", "Q4_K"));
        assert!(!matches_quantization("model-IQ4_K_M.gguf", "Q4_K_M"));
        assert_eq!(
            shard_group("nested/model-Q4_K_M-00002-of-00003.gguf"),
            Some(("nested/model-Q4_K_M", 2, 3))
        );
        assert!(shard_group("model-00004-of-00003.gguf").is_none());
        let selected = Some("nested/model-Q4_K_M-00001-of-00003.gguf");
        assert!(selected_file("nested/model-Q4_K_M-00002-of-00003.gguf", selected));
        assert!(!selected_file("other/model-Q4_K_M-00002-of-00003.gguf", selected));
        assert!(!selected_file("nested/model-Q4_K_M-00002-of-00002.gguf", selected));
        assert!(!selected_file("model-00002-of-00002.safetensors", Some("model-00001-of-00002.safetensors")));
    }

    #[test]
    fn gguf_choices_skip_incomplete_sets_and_report_the_selected_set_total() {
        use serde_json::json;

        let mut repo = super::Repository {
            client: reqwest::Client::new(),
            repo: "example/model".into(),
            sha: "0".repeat(40),
            selected: None,
            files: vec![
                json!({"rfilename":"weights/complete-00001-of-00002.gguf","size":10}),
                json!({"rfilename":"weights/complete-00002-of-00002.gguf","size":20}),
                json!({"rfilename":"weights/incomplete-00001-of-00003.gguf","size":40}),
                json!({"rfilename":"weights/incomplete-00001-of-00003.gguf","size":40}),
                json!({"rfilename":"weights/incomplete-00003-of-00003.gguf","size":60}),
                json!({"rfilename":"other/incomplete-00002-of-00003.gguf","size":50}),
                json!({"rfilename":"standalone.gguf","size":90}),
            ],
            gguf_architecture: None,
        };
        let choices = super::download_choices(&repo, "").unwrap();
        assert_eq!(choices.len(), 2);
        assert_eq!(choices[0]["name"], "weights/complete-00001-of-00002.gguf");
        assert_eq!(choices[0]["bytes"], 30);
        assert_eq!(choices[1]["name"], "standalone.gguf");

        repo.selected = Some("weights/complete-00002-of-00002.gguf".into());
        let selected = super::download_choices(&repo, "").unwrap();
        assert_eq!(selected[0]["name"], "weights/complete-00002-of-00002.gguf");
        assert_eq!(selected[0]["bytes"], 30);

        repo.selected = Some("weights/incomplete-00003-of-00003.gguf".into());
        assert!(super::download_choices(&repo, "").unwrap().is_empty());

        assert_eq!(super::check_gguf_shard_sets(&repo.files[..2], "en"), Ok(true));
        assert_eq!(super::check_gguf_shard_sets(&repo.files[6..], "en"), Ok(false));
        assert!(super::check_gguf_shard_sets(&repo.files, "en").is_err());
        assert!(super::check_gguf_shard_sets(&repo.files[..1], "ja").unwrap_err().contains("揃って"));
        let mut duplicate = repo.files[..2].to_vec();
        duplicate.push(repo.files[0].clone());
        assert!(super::check_gguf_shard_sets(&duplicate, "zh").unwrap_err().contains("重复"));
    }

    #[tokio::test]
    async fn verified_download_publishes_only_matching_bytes() {
        let root =
            std::env::temp_dir().join(format!("soliton-hub-verify-{}", uuid::Uuid::new_v4()));
        tokio::fs::create_dir(&root).await.unwrap();
        let partial = root.join(".example.soliton-part");
        let destination = root.join("example.gguf");
        let asset = super::FileIntegrity {
            bytes: Some(3),
            sha256: Some("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
        };
        let cancel = super::DownloadControl::default();
        tokio::fs::write(&partial, b"bad").await.unwrap();
        assert!(
            super::publish_file(&partial, &destination, asset, &cancel)
                .await
                .is_err()
        );
        assert!(!partial.exists());
        assert!(!destination.exists());
        tokio::fs::write(&partial, b"abc").await.unwrap();
        cancel.pause();
        assert!(
            super::publish_file(&partial, &destination, asset, &cancel)
                .await
                .is_err()
        );
        assert!(partial.exists());
        cancel.reset();
        super::publish_file(&partial, &destination, asset, &cancel)
            .await
            .unwrap();
        assert_eq!(tokio::fs::read(&destination).await.unwrap(), b"abc");
        tokio::fs::remove_dir_all(root).await.unwrap();
    }

    #[test]
    fn resumed_ranges_distinguish_a_segment_from_the_complete_file() {
        use super::{transfer_span, TransferSpan};
        use reqwest::StatusCode;

        for (range, length, expected) in [
            (
                "bytes 100-299/400",
                Some(200),
                TransferSpan {
                    start: 100,
                    end: Some(300),
                    total: Some(400),
                },
            ),
            (
                "bytes 100-399/400",
                None,
                TransferSpan {
                    start: 100,
                    end: Some(400),
                    total: Some(400),
                },
            ),
        ] {
            assert_eq!(
                transfer_span(
                    StatusCode::PARTIAL_CONTENT,
                    Some(range),
                    length,
                    100,
                    Some(400)
                ),
                Ok(expected)
            );
        }
        for (range, length) in [
            (Some("bytes 100-399/401"), Some(300)),
            (Some("bytes 99-399/400"), Some(301)),
            (Some("bytes 100-400/400"), Some(301)),
            (Some("bytes 100-399/400"), Some(299)),
            (Some("bytes 100-18446744073709551615/400"), None),
            (Some("bytes 100-99/400"), None),
            (Some("bytes 100-399/*"), None),
            (None, Some(300)),
        ] {
            assert!(
                transfer_span(StatusCode::PARTIAL_CONTENT, range, length, 100, Some(400)).is_err(),
                "{range:?}"
            );
        }
        assert_eq!(
            transfer_span(StatusCode::OK, None, Some(400), 100, Some(400)),
            Ok(TransferSpan {
                start: 0,
                end: Some(400),
                total: Some(400)
            })
        );
        assert!(transfer_span(StatusCode::OK, None, Some(300), 100, Some(400)).is_err());
    }

    #[tokio::test]
    async fn pause_interrupts_pending_network_work_and_idle_timeout_resets_per_read() {
        let control = super::DownloadControl::default();
        let mut stalled =
            Box::pin(control.network(std::future::pending::<()>(), super::NETWORK_IDLE));
        assert!(futures_util::poll!(&mut stalled).is_pending());
        control.pause();
        assert_eq!(stalled.await.unwrap_err(), super::PAUSED);
        assert_eq!(
            control
                .network(async { 1 }, super::NETWORK_IDLE)
                .await
                .unwrap_err(),
            super::PAUSED
        );
        control.reset();
        let early = control
            .network(std::future::pending::<()>(), super::Duration::ZERO)
            .await;
        assert_eq!(early.unwrap_err(), "Download stalled; retry to resume");
        assert_eq!(
            control
                .network(async { 2 }, super::NETWORK_IDLE)
                .await
                .unwrap(),
            2
        );
    }

    #[tokio::test]
    async fn paused_body_and_capped_ranges_preserve_the_resumable_prefix() {
        use std::sync::Arc;
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

        async fn open_response(
            bytes: &'static [u8],
            keep_open: bool,
        ) -> (reqwest::Response, tokio::task::JoinHandle<()>) {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let server = tokio::spawn(async move {
                let (stream, _) = listener.accept().await.unwrap();
                let mut stream = BufReader::new(stream);
                let mut headers = String::new();
                while !headers.ends_with("\r\n\r\n") {
                    assert_ne!(stream.read_line(&mut headers).await.unwrap(), 0);
                }
                stream.get_mut().write_all(bytes).await.unwrap();
                if keep_open {
                    std::future::pending::<()>().await;
                }
            });
            let response = reqwest::get(format!("http://{address}")).await.unwrap();
            (response, server)
        }

        let root = std::env::temp_dir().join(format!("soliton-hub-pause-{}", uuid::Uuid::new_v4()));
        tokio::fs::create_dir(&root).await.unwrap();
        let partial = root.join(".model.soliton-part");
        let control = Arc::new(super::DownloadControl::default());
        let (response, server) =
            open_response(b"HTTP/1.1 200 OK\r\nContent-Length: 6\r\n\r\nabc", true).await;
        let span = super::transfer_span(
            response.status(),
            None,
            response.content_length(),
            0,
            Some(6),
        )
        .unwrap();
        let writing = tokio::spawn({
            let control = control.clone();
            let partial = partial.clone();
            async move { super::receive_file(response, &partial, span, &control, |_| {}).await }
        });
        tokio::time::timeout(super::Duration::from_secs(5), async {
            while tokio::fs::metadata(&partial).await.map_or(0, |m| m.len()) < 3 {
                tokio::time::sleep(super::Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
        control.pause();
        assert_eq!(writing.await.unwrap().unwrap_err(), super::PAUSED);
        assert_eq!(tokio::fs::read(&partial).await.unwrap(), b"abc");
        server.abort();

        control.reset();
        for (offset, wire, complete, contents) in [
            (3, b"HTTP/1.1 206 Partial Content\r\nContent-Length: 2\r\nContent-Range: bytes 3-4/6\r\n\r\nde".as_slice(), false, b"abcde".as_slice()),
            (5, b"HTTP/1.1 206 Partial Content\r\nContent-Length: 1\r\nContent-Range: bytes 5-5/6\r\n\r\nf".as_slice(), true, b"abcdef".as_slice()),
        ] {
            let (response, server) = open_response(wire, false).await;
            let range = response.headers()["content-range"].to_str().unwrap();
            let span = super::transfer_span(response.status(), Some(range), response.content_length(), offset, Some(6)).unwrap();
            let result = super::receive_file(response, &partial, span, &control, |_| {}).await;
            if complete {
                assert_eq!(result.unwrap(), 6);
            } else {
                assert_eq!(result.unwrap_err(), "Incomplete transfer; retry to resume");
            }
            assert_eq!(tokio::fs::read(&partial).await.unwrap(), contents);
            server.await.unwrap();
        }
        tokio::fs::remove_dir_all(root).await.unwrap();
    }

    #[tokio::test]
    async fn capacity_counts_remaining_bytes_before_transferring_a_bundle() {
        use serde_json::json;

        let root = std::env::temp_dir().join(format!("soliton-hub-space-{}", uuid::Uuid::new_v4()));
        tokio::fs::create_dir_all(root.join("weights"))
            .await
            .unwrap();
        tokio::fs::write(root.join("config.json"), b"ok")
            .await
            .unwrap();
        tokio::fs::write(root.join("weights/.valid.safetensors.soliton-part"), b"abc")
            .await
            .unwrap();
        tokio::fs::write(
            root.join("weights/.overlong.safetensors.soliton-part"),
            b"012345",
        )
        .await
        .unwrap();
        let files = [
            json!({"rfilename":"config.json","size":2}),
            json!({"rfilename":"weights/valid.safetensors","size":8}),
            json!({"rfilename":"weights/overlong.safetensors","size":4}),
            json!({"rfilename":"weights/fresh.safetensors","size":7}),
            json!({"rfilename":"not-sized.json"}),
        ];
        let control = super::DownloadControl::default();
        let needed = super::remaining_download_bytes(&root, &files, &control)
            .await
            .unwrap();
        assert_eq!(needed, 16);
        assert!(super::check_download_capacity(Some(needed), needed, "en").is_ok());
        assert!(super::check_download_capacity(None, needed, "en").is_ok());
        for (language, expected) in [
            ("en", "destination"),
            ("ja", "空き容量"),
            ("zh", "可用空间"),
        ] {
            assert!(
                super::check_download_capacity(Some(3_000_000_000), 6_000_000_000, language)
                    .unwrap_err()
                    .contains(expected)
            );
        }
        tokio::fs::write(root.join("config.json"), b"bad")
            .await
            .unwrap();
        assert!(super::remaining_download_bytes(&root, &files, &control)
            .await
            .unwrap_err()
            .contains("File size does not match Hub metadata"));
        assert!(!root.join("weights/fresh.safetensors").exists());
        tokio::fs::remove_dir_all(root).await.unwrap();
    }

    #[tokio::test]
    #[ignore = "reads live public Hugging Face search and pinned GGUF inventory"]
    async fn live_hub_search_and_choices() {
        let matches = super::search("shoumenchougou", "RWKV7-G1m-1.5B-GGUF", "Q6_K", "")
            .await
            .unwrap();
        let repo = "shoumenchougou/RWKV7-G1m-1.5B-GGUF";
        assert!(matches.iter().any(|id| id == repo), "{matches:?}");
        let url =
            format!("https://huggingface.co/{repo}/tree/951a4e07b6d5a1a6362f335d670708dd0627341c");
        let files = super::choices(&url, "Q6_K", "").await.unwrap();
        assert_eq!(files.len(), 1);
        assert_eq!(files[0]["name"], "rwkv7-g1m-1.5b-Q6_K.gguf");
        assert_eq!(files[0]["bytes"], 1336087072);
        assert!(super::choices(&url, "totally-unknown", "")
            .await
            .unwrap()
            .is_empty());

        let base = "https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF";
        let revision = "ed59f92082b1e93c0e96d60a8b11aab089b52f09";
        let choices = super::choices(&format!("{base}/tree/{revision}"), "Q2_0", "").await.unwrap();
        let first = choices.iter().find(|file| {
            file["name"] == "Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf"
        }).unwrap();
        let second = super::choices(&format!(
            "{base}/resolve/{revision}/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf"
        ), "", "").await.unwrap();
        assert_eq!(first["bytes"], 66_423_878_624u64);
        assert_eq!(second[0]["bytes"], first["bytes"]);

        let quantized = super::search("", "", "Q4_K_M", "").await.unwrap();
        assert!(!quantized.is_empty());
        for model in super::verified_models() {
            let url = format!(
                "https://huggingface.co/{}/tree/{}",
                model.repository, model.revision
            );
            let remote = super::repository(&url, "", true).await.unwrap();
            assert_eq!(model.revision, remote.sha);
            for file in model.files {
                assert!(remote.files.iter().any(|row| row["rfilename"] == file.name
                    && row["size"] == file.bytes
                    && row["lfs"]["sha256"] == file.sha256));
            }
        }
    }

    #[tokio::test]
    #[ignore = "reads public Hub metadata and probes a configured MLX-LM environment"]
    async fn live_compatibility_without_weights() {
        let mut settings = studio_core::Settings::default();
        settings.vllm.python = std::env::var("SOLITON_TEST_MLX_PYTHON").expect("Set MLX Python");
        settings.vllm.executable.clear();
        let result = super::inspect(
            "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct",
            "",
            &settings,
        )
        .await
        .unwrap();
        assert_eq!(result["architecture"], "llama");
        assert_eq!(result["registry"], "matched", "{result}");
        assert_eq!(
            result["candidates"],
            serde_json::json!(["vLLM-Apple / MLX LM"])
        );
        println!("{result}");
        let omni = super::inspect(
            "https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF/resolve/2918dd47cfceb4f260cd1734cd1aac1b22bbe4b6/LFM3-Omni-2B-Q4_K_M.gguf",
            "", &settings,
        ).await.unwrap();
        assert_eq!(
            omni["candidates"],
            serde_json::json!(["LFM3-Omni"]),
            "{omni}"
        );
        println!("{omni}");
        let majorana = super::inspect(
            "https://huggingface.co/SyzygyResearch/Majorana-1/tree/286650951c520d657809d1893a1bcf5b47047413",
            "",
            &settings,
        ).await.unwrap();
        assert_eq!(majorana["architecture"], "inkling2_loop");
        assert_eq!(majorana["artifactIssue"], "packedInkling");
        assert_eq!(majorana["registry"], "notApplicable");
        assert_eq!(majorana["candidates"], serde_json::json!([]));
        println!("{majorana}");
        if let Ok(python) = std::env::var("SOLITON_TEST_METAL_PYTHON") {
            settings.vllm.backend = "vllm_metal".into();
            settings.vllm.python = python;
            let metal = super::inspect(
                "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct",
                "",
                &settings,
            )
            .await
            .unwrap();
            assert_eq!(
                metal["candidates"],
                serde_json::json!(["vLLM-Apple / vLLM Metal"]),
                "{metal}"
            );
            println!("{metal}");
        }
    }

    #[tokio::test]
    #[ignore = "downloads a public Hugging Face configuration"]
    async fn live_download_and_repeat() {
        let root = std::env::temp_dir().join(format!("soliton-hub-{}", uuid::Uuid::new_v4()));
        let cancel = super::DownloadControl::default();
        let url = "https://huggingface.co/sshleifer/tiny-gpt2/blob/main/config.json?download=true";
        let dir = super::download(&root, url, "", "en", &cancel, |_, _| {})
            .await
            .unwrap();
        let bytes = std::fs::read(std::path::Path::new(&dir).join("config.json")).unwrap();
        assert!(serde_json::from_slice::<serde_json::Value>(&bytes).is_ok());
        super::download(&root, url, "", "en", &cancel, |_, _| {})
            .await
            .unwrap();
        let target = std::path::Path::new(&dir).join("config.json");
        let partial = target.with_file_name(".config.json.soliton-part");
        std::fs::write(&partial, &bytes[..100]).unwrap();
        std::fs::remove_file(&target).unwrap();
        super::download(&root, url, "", "en", &cancel, |_, _| {})
            .await
            .unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), bytes);
        // Overlong legacy partials restart cleanly instead of sending a range past EOF.
        std::fs::rename(&target, &partial).unwrap();
        let mut oversized = bytes.clone();
        oversized.push(0);
        std::fs::write(&partial, oversized).unwrap();
        super::download(&root, url, "", "en", &cancel, |_, _| {})
            .await
            .unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), bytes);
        std::fs::write(&target, &bytes[..100]).unwrap();
        assert!(super::download(&root, url, "", "en", &cancel, |_, _| {})
            .await
            .unwrap_err()
            .contains("File size does not match Hub metadata"));
        assert_eq!(std::fs::read(&target).unwrap(), bytes[..100]);
        std::fs::write(&target, &bytes).unwrap();
        super::download(
            &root,
            "https://huggingface.co/sshleifer/tiny-gpt2",
            "",
            "en",
            &cancel,
            |_, _| {},
        )
        .await
        .unwrap();
        assert!(std::path::Path::new(&dir)
            .join("pytorch_model.bin")
            .is_file());

        std::fs::remove_dir_all(root).unwrap();
    }
}
