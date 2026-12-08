#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
mod hub;
mod installation;
#[cfg(target_os = "macos")]
mod microphone;
mod strata_migration;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod strata_runtime;
use std::{path::PathBuf, sync::Arc};
use tauri::{Emitter, Manager, State};
use tauri_plugin_dialog::DialogExt;
struct Runtime {
    installation: std::sync::Mutex<Option<serde_json::Value>>,
    install_data: PathBuf,
    resources: PathBuf,
    install_lock: tokio::sync::Mutex<()>,
    download: tokio::sync::Mutex<()>,
    cancel_download: std::sync::atomic::AtomicBool,
    studio: Arc<studio_core::Studio>,
    panels: tokio::sync::Mutex<()>,
    shutdown: std::sync::Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
}
fn provision(
    resources: &std::path::Path,
    data: &std::path::Path,
) -> Result<PathBuf, serde_json::Value> {
    installation::preflight(data)?;
    let archive = resources.join("strata.tar.gz");
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let root = strata_runtime::install_bundled(&archive, data);
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    let root = install_bundled_engine(&archive, data);
    let root = root.map_err(|e| installation::failure(data, "installation", &e))?;
    install_bundled_python(&resources.join("python.tar.gz"), data)
        .map_err(|e| installation::failure(data, "installation", &e))?;
    Ok(root)
}
#[tauri::command]
async fn open_preferences(app: tauri::AppHandle, tab: String, title: String) -> Result<(), String> {
    const LABEL: &str = "panel-preferences";
    if let Some(window) = app.get_webview_window(LABEL) {
        window.show().map_err(|e| e.to_string())?;
        window.set_focus().map_err(|e| e.to_string())?;
        return Ok(());
    }
    let tab = match tab.as_str() {
        "engine" => "engine",
        "hub" => "hub",
        "status" => "status",
        "api" => "api",
        _ => "general",
    };
    tauri::WebviewWindowBuilder::new(
        &app,
        LABEL,
        tauri::WebviewUrl::App(format!("index.html?panel=preferences&tab={tab}").into()),
    )
    .title(title)
    .inner_size(800., 720.)
    .min_inner_size(420., 320.)
    .disable_drag_drop_handler()
    .build()
    .map_err(|e| e.to_string())?;
    Ok(())
}

#[tauri::command]
fn close_preferences(window: tauri::WebviewWindow) -> Result<(), String> {
    if window.label() != "panel-preferences" {
        return Err("Expected the Preferences window".into());
    }
    window.destroy().map_err(|e| e.to_string())
}

#[tauri::command]
fn installation_status(runtime: State<Runtime>) -> Option<serde_json::Value> {
    runtime.installation.lock().unwrap().clone()
}
#[tauri::command]
async fn retry_installation(
    app: tauri::AppHandle,
    runtime: State<'_, Runtime>,
) -> Result<(), String> {
    let _guard = runtime.install_lock.lock().await;
    if runtime.installation.lock().unwrap().is_none() {
        return Ok(());
    }
    let resources = runtime.resources.clone();
    let data = runtime.install_data.clone();
    let result = tauri::async_runtime::spawn_blocking(move || provision(&resources, &data))
        .await
        .map_err(|e| e.to_string())?;
    match result {
        Ok(_) => {
            runtime.studio.shutdown().await?;
            app.request_restart();
            Ok(())
        }
        Err(error) => {
            *runtime.installation.lock().unwrap() = Some(error);
            Err("Installation failed".into())
        }
    }
}
#[tauri::command]
fn connection(runtime: State<Runtime>) -> serde_json::Value {
    serde_json::json!({
        "url": format!("http://127.0.0.1:{}", runtime.studio.port),
        "token": runtime.studio.token,
        "stateEvents": std::env::var("SOLITON_STATE_TRANSPORT").as_deref() == Ok("sse"),
    })
}
#[tauri::command]
async fn trace_workspace_drag(
    window: tauri::WebviewWindow,
    runtime: State<'_, Runtime>,
    event: serde_json::Value,
) -> Result<(), String> {
    runtime
        .studio
        .docking_diagnostics
        .lock()
        .await
        .record(window.label(), event);
    Ok(())
}
#[tauri::command]
async fn float_panel(
    app: tauri::AppHandle,
    runtime: State<'_, Runtime>,
    panel: String,
) -> Result<(), String> {
    let _guard = runtime.panels.lock().await;
    let mut document = runtime.studio.document.write().await;
    if !["engine", "api", "logs"].contains(&panel.as_str()) && !document.layout.is_group(&panel) {
        return Err("Unknown or stale panel group".into());
    }
    let workspace = document.layout.is_group(&panel);
    let host = document.host_for(&panel).to_string();
    if workspace && host != "main" {
        if let Some(w) = app.get_webview_window(&format!("panel-{host}")) {
            w.show().map_err(|e| e.to_string())?;
            w.set_focus().map_err(|e| e.to_string())?;
            return Ok(());
        }
        document.release_host(&host);
    }
    let label = format!("panel-{panel}");
    if let Some(w) = app.get_webview_window(&label) {
        if workspace {
            document.float_group(&panel, &panel)?;
        }
        w.show().map_err(|e| e.to_string())?;
        w.set_focus().map_err(|e| e.to_string())?;
        return Ok(());
    }
    let window = tauri::WebviewWindowBuilder::new(
        &app,
        &label,
        tauri::WebviewUrl::App(format!("index.html?panel={panel}").into()),
    )
    .title(format!("Soliton · {panel}"))
    .inner_size(
        if workspace || panel == "logs" {
            900.0
        } else {
            380.0
        },
        640.0,
    )
    .min_inner_size(320.0, 320.0)
    .disable_drag_drop_handler()
    .build()
    .map_err(|e| e.to_string())?;
    if workspace {
        document.float_group(&panel, &panel)?;
    } else {
        document.detached.retain(|id| id != &panel);
        document.detached.push(panel.clone());
    }
    drop(document);
    let studio = runtime.studio.clone();
    let handle = app.clone();
    window.on_window_event(move |event| {
        if matches!(event, tauri::WindowEvent::Destroyed) {
            let studio = studio.clone();
            let panel = panel.clone();
            let handle = handle.clone();
            tauri::async_runtime::spawn(async move {
                let runtime = handle.state::<Runtime>();
                let _guard = runtime.panels.lock().await;
                if handle
                    .get_webview_window(&format!("panel-{panel}"))
                    .is_some()
                {
                    return;
                }
                let mut document = studio.document.write().await;
                if studio_core::docking::workspace_host(&panel) {
                    document.release_host(&panel);
                } else {
                    document.detached.retain(|p| p != &panel);
                }
            });
        }
    });
    Ok(())
}
#[tauri::command]
async fn dock_panel(
    app: tauri::AppHandle,
    runtime: State<'_, Runtime>,
    panel: String,
) -> Result<(), String> {
    let _guard = runtime.panels.lock().await;
    if ![
        "engine",
        "api",
        "logs",
        "workspace",
        "group-chat",
        "group-logs",
    ]
    .contains(&panel.as_str())
    {
        return Err("Unknown panel".into());
    }
    if studio_core::docking::workspace_host(&panel) {
        let retired = runtime.studio.document.write().await.return_group(&panel);
        if let Some(host) = retired {
            retire_workspace_hosts(&app, runtime.studio.clone(), vec![host]).await?;
        }
    } else {
        if let Some(w) = app.get_webview_window(&format!("panel-{panel}")) {
            w.close().map_err(|e| e.to_string())?;
        }
        runtime
            .studio
            .document
            .write()
            .await
            .detached
            .retain(|p| p != &panel);
    }
    Ok(())
}
/// Keep a generating source WebView alive but hidden until its stream finishes.
async fn retire_workspace_hosts(
    app: &tauri::AppHandle,
    studio: Arc<studio_core::Studio>,
    hosts: Vec<String>,
) -> Result<(), String> {
    for host in hosts {
        let document = studio.document.read().await;
        if document.workspace_hosts.values().any(|id| id == &host) {
            continue;
        }
        let generating = document.generating;
        drop(document);
        if let Some(window) = app.get_webview_window(&format!("panel-{host}")) {
            if !generating {
                window.close().map_err(|e| e.to_string())?;
                continue;
            }
            window.hide().map_err(|e| e.to_string())?;
            let handle = app.clone();
            let studio = studio.clone();
            tauri::async_runtime::spawn(async move {
                loop {
                    tokio::time::sleep(std::time::Duration::from_millis(250)).await;
                    let runtime = handle.state::<Runtime>();
                    let _guard = runtime.panels.lock().await;
                    let document = studio.document.read().await;
                    if document.workspace_hosts.values().any(|id| id == &host) {
                        return;
                    }
                    if document.generating {
                        continue;
                    }
                    drop(document);
                    if let Some(w) = handle.get_webview_window(&format!("panel-{host}")) {
                        let _ = w.close();
                    }
                    return;
                }
            });
        }
    }
    Ok(())
}
#[tauri::command]
async fn dock_workspace_tab(
    window: tauri::WebviewWindow,
    app: tauri::AppHandle,
    runtime: State<'_, Runtime>,
    tab: String,
    target: String,
    placement: String,
) -> Result<(), String> {
    let _guard = runtime.panels.lock().await;
    let destination = if window.label() == "main" {
        "main"
    } else {
        window
            .label()
            .strip_prefix("panel-")
            .ok_or("Invalid workspace window")?
    };
    let retired = runtime.studio.document.write().await.dock_workspace(
        &tab,
        &target,
        &placement,
        destination,
    )?;
    // Reconcile windows even if writing settings fails: the in-memory document is authoritative.
    let saved = runtime.studio.persist().await;
    retire_workspace_hosts(&app, runtime.studio.clone(), retired).await?;
    window.set_focus().map_err(|e| e.to_string())?;
    saved
}
#[tauri::command]
async fn focus_workspace_tab(
    app: tauri::AppHandle,
    runtime: State<'_, Runtime>,
    tab: String,
) -> Result<(), String> {
    let document = runtime.studio.document.read().await;
    let group = document
        .layout
        .groups()
        .into_iter()
        .find(|g| g.tabs.contains(&tab))
        .ok_or("Unknown workspace tab")?;
    let host = document.host_for(&group.id);
    let label = if host != "main" {
        format!("panel-{host}")
    } else {
        "main".into()
    };
    drop(document);
    app.get_webview_window(&label)
        .ok_or("Workspace window not found")?
        .set_focus()
        .map_err(|e| e.to_string())
}
#[tauri::command]
async fn select_path(app: tauri::AppHandle, kind: String) -> Result<Option<String>, String> {
    if !["root", "config", "python", "models", "evidence", "omni-media"].contains(&kind.as_str()) {
        return Err("Unknown selection type".into());
    }
    tauri::async_runtime::spawn_blocking(move || {
        let dialog = app.dialog().file();
        let selected = if kind == "root" || kind == "models" {
            dialog.blocking_pick_folder()
        } else if kind == "evidence" {
            dialog
                .add_filter("Qualification evidence", &["json"])
                .blocking_pick_file()
        } else if kind == "omni-media" {
            dialog
                .add_filter("Media", &["png", "jpg", "jpeg", "wav", "mp4"])
                .blocking_pick_file()
        } else if kind == "config" {
            dialog
                .add_filter("Strata config", &["json"])
                .blocking_pick_file()
        } else {
            dialog.blocking_pick_file()
        };
        selected
            .map(|p| {
                p.into_path()
                    .map(|p| p.to_string_lossy().into_owned())
                    .map_err(|e| e.to_string())
            })
            .transpose()
    })
    .await
    .map_err(|e| e.to_string())?
}
#[tauri::command]
async fn quit_app(app: tauri::AppHandle, runtime: State<'_, Runtime>) -> Result<(), String> {
    runtime.studio.shutdown().await.map_err(|e| e.to_string())?;
    app.exit(0);
    Ok(())
}
#[tauri::command]
async fn export_conversation(
    app: tauri::AppHandle,
    runtime: State<'_, Runtime>,
) -> Result<Option<String>, String> {
    let messages = runtime.studio.document.read().await.messages.clone();
    let data = serde_json::to_vec_pretty(&serde_json::json!({"version": 1, "messages": messages}))
        .map_err(|e| e.to_string())?;
    let selected = tauri::async_runtime::spawn_blocking(move || {
        app.dialog()
            .file()
            .set_file_name("Soliton-conversation.json")
            .add_filter("JSON", &["json"])
            .blocking_save_file()
    })
    .await
    .map_err(|e| e.to_string())?;
    if let Some(file) = selected {
        let path = file.into_path().map_err(|e| e.to_string())?;
        tokio::fs::write(&path, data)
            .await
            .map_err(|e| e.to_string())?;
        Ok(Some(path.to_string_lossy().into_owned()))
    } else {
        Ok(None)
    }
}
#[tauri::command]
async fn export_knowledge_report(
    app: tauri::AppHandle,
    runtime: State<'_, Runtime>,
    id: String,
) -> Result<Option<String>, String> {
    let data = {
        let document = runtime.studio.document.read().await;
        let experiment = document
            .knowledge
            .experiments
            .iter()
            .find(|e| e.id == id)
            .ok_or("Unknown knowledge experiment")?;
        serde_json::to_vec_pretty(experiment).map_err(|e| e.to_string())?
    };
    let selected = tauri::async_runtime::spawn_blocking(move || {
        app.dialog()
            .file()
            .set_file_name(format!("Soliton-knowledge-{id}.json"))
            .add_filter("JSON", &["json"])
            .blocking_save_file()
    })
    .await
    .map_err(|e| e.to_string())?;
    if let Some(file) = selected {
        let path = file.into_path().map_err(|e| e.to_string())?;
        tokio::fs::write(&path, data)
            .await
            .map_err(|e| e.to_string())?;
        Ok(Some(path.to_string_lossy().into_owned()))
    } else {
        Ok(None)
    }
}
#[tauri::command]
async fn check_software_update() -> Result<serde_json::Value, String> {
    let response = reqwest::Client::builder()
        .user_agent("Soliton-update-check")
        .timeout(std::time::Duration::from_secs(15))
        .build()
        .map_err(|e| e.to_string())?
        .get("https://api.github.com/repos/matsushibadenki/Soliton/releases/latest")
        .send()
        .await
        .map_err(|e| e.to_string())?;
    if response.status() == reqwest::StatusCode::NOT_FOUND {
        return Ok(serde_json::json!({"status":"noRelease", "current":env!("CARGO_PKG_VERSION")}));
    }
    let release: serde_json::Value = response
        .error_for_status()
        .map_err(|e| e.to_string())?
        .json()
        .await
        .map_err(|e| e.to_string())?;
    let tag = release["tag_name"]
        .as_str()
        .ok_or("Release has no version tag")?;
    let latest = semver::Version::parse(tag.strip_prefix('v').unwrap_or(tag))
        .map_err(|_| "Release tag is not a semantic version")?;
    let current = semver::Version::parse(env!("CARGO_PKG_VERSION")).map_err(|e| e.to_string())?;
    Ok(
        serde_json::json!({"status":if latest > current {"available"} else {"current"}, "current":current.to_string(), "latest":latest.to_string()}),
    )
}

#[tauri::command]
fn open_releases_page() -> Result<(), String> {
    open_browser("https://github.com/matsushibadenki/Soliton/releases/latest")
}

#[tauri::command]
fn open_roundtable_provider(provider: String) -> Result<(), String> {
    let url = match provider.as_str() {
        "chatgpt" => "https://chatgpt.com/",
        "gemini" => "https://gemini.google.com/",
        _ => return Err("Unknown discussion participant".into()),
    };
    open_browser(url)
}

fn open_browser(url: &'static str) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    let mut command = std::process::Command::new("/usr/bin/open");
    #[cfg(target_os = "linux")]
    let mut command = std::process::Command::new("xdg-open");
    #[cfg(target_os = "windows")]
    let mut command = {
        let mut command = std::process::Command::new("rundll32.exe");
        command.arg("url.dll,FileProtocolHandler");
        command
    };
    let status = command.arg(url)
        .status()
        .map_err(|e| e.to_string())?;
    if status.success() {
        Ok(())
    } else {
        Err("Unable to open the browser".into())
    }
}

#[tauri::command]
fn cancel_model_download(runtime: State<'_, Runtime>) {
    runtime
        .cancel_download
        .store(true, std::sync::atomic::Ordering::SeqCst);
}

#[tauri::command]
async fn inspect_huggingface_model(
    runtime: State<'_, Runtime>,
    url: String,
    token: Option<String>,
) -> Result<serde_json::Value, String> {
    let settings = runtime.studio.settings.read().await.clone();
    hub::inspect(&url, token.as_deref().unwrap_or(""), &settings).await
}

#[tauri::command]
fn verified_huggingface_models(runtime: State<'_, Runtime>) -> Vec<serde_json::Value> {
    hub::inventory(&runtime.install_data.join("models"))
}

#[tauri::command]
async fn search_huggingface_models(
    author: String,
    model: String,
    quantization: String,
    token: Option<String>,
) -> Result<Vec<String>, String> {
    hub::search(
        &author,
        &model,
        &quantization,
        token.as_deref().unwrap_or(""),
    )
    .await
}

#[tauri::command]
async fn huggingface_download_choices(
    url: String,
    quantization: String,
    token: Option<String>,
) -> Result<Vec<serde_json::Value>, String> {
    hub::choices(&url, &quantization, token.as_deref().unwrap_or("")).await
}

#[tauri::command]
async fn download_huggingface_file(
    window: tauri::WebviewWindow,
    runtime: State<'_, Runtime>,
    url: Option<String>,
    token: Option<String>,
    verified_id: Option<String>,
) -> Result<String, String> {
    let _permit = runtime
        .download
        .try_lock()
        .map_err(|_| "A model download is already running")?;
    runtime
        .cancel_download
        .store(false, std::sync::atomic::Ordering::SeqCst);
    let base = runtime.install_data.join("models");
    let token = token.unwrap_or_default();
    let progress = |received, total| {
        let _ = window.emit(
            "model-download-progress",
            serde_json::json!({"received":received,"total":total}),
        );
    };
    let path = match (url, verified_id) {
        (Some(url), None) => {
            hub::download(&base, &url, &token, &runtime.cancel_download, progress).await?
        }
        (None, Some(id)) => {
            hub::download_verified(&base, &id, &token, &runtime.cancel_download, progress).await?
        }
        _ => return Err("Select one model download".into()),
    };
    runtime.studio.refresh_model_catalog().await;
    Ok(path)
}
// Preserve interrupted or damaged installations for recovery; never delete user data.
fn preserve_incomplete_install(root: &std::path::Path) -> Result<(), String> {
    if root.exists() {
        let backup = root.with_file_name(format!(
            "{}.recovery-{}",
            root.file_name().unwrap().to_string_lossy(),
            uuid::Uuid::new_v4()
        ));
        std::fs::rename(root, backup)
            .map_err(|e| format!("Cannot preserve incomplete installation: {e}"))?;
    }
    Ok(())
}

fn install_bundled_python(
    archive: &std::path::Path,
    app_data: &std::path::Path,
) -> Result<PathBuf, String> {
    let root = app_data.join("python-3.12.16");
    if root.join("bin/python3").is_file() {
        let healthy = std::process::Command::new(root.join("bin/python3"))
            .args([
                "-I",
                "-c",
                "import ssl, numpy, jinja2, regex, PIL, requests, yaml, psutil, sentencepiece",
            ])
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if healthy {
            return Ok(root);
        }
    }
    preserve_incomplete_install(&root)?;
    std::fs::create_dir_all(app_data).map_err(|e| e.to_string())?;
    let staging = app_data.join(format!(".python-install-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir(&staging).map_err(|e| e.to_string())?;
    let result = (|| {
        let status = std::process::Command::new("/usr/bin/tar")
            .arg("-xzf")
            .arg(archive)
            .arg("-C")
            .arg(&staging)
            .status()
            .map_err(|e| e.to_string())?;
        if !status.success() {
            return Err("Python extraction failed".into());
        }
        let status = std::process::Command::new(staging.join("bin/python3"))
            .args([
                "-I",
                "-c",
                "import ssl, numpy, jinja2, regex, PIL, requests, yaml, psutil, sentencepiece",
            ])
            .status()
            .map_err(|e| e.to_string())?;
        if !status.success() {
            return Err("Bundled Python dependency validation failed".into());
        }
        std::fs::rename(&staging, &root).map_err(|e| e.to_string())?;
        Ok(root)
    })();
    if result.is_err() {
        let _ = std::fs::remove_dir_all(staging);
    }
    result
}
#[cfg(any(test, not(all(target_os = "macos", target_arch = "aarch64"))))]
fn bundled_component_current(
    archive: &std::path::Path,
    root: &std::path::Path,
    marker: &str,
    files: &[&str],
) -> bool {
    if files.iter().any(|name| !root.join(name).exists()) {
        return false;
    }
    let Ok(installed) = std::fs::read(root.join(marker)) else {
        return false;
    };
    let Ok(output) = std::process::Command::new("/usr/bin/tar")
        .arg("-xOzf")
        .arg(archive)
        .arg(marker)
        .output()
    else {
        return false;
    };
    output.status.success() && output.stdout == installed
}
#[cfg(any(test, not(all(target_os = "macos", target_arch = "aarch64"))))]
fn gemma_addon_current(archive: &std::path::Path, root: &std::path::Path) -> bool {
    bundled_component_current(
        archive,
        root,
        ".bundled-gemma3.json",
        &[
            "build-metal/strata-gemma-server",
            "third_party/gemma3-gguf/gguf/__init__.py",
        ],
    )
}
#[cfg(any(test, not(all(target_os = "macos", target_arch = "aarch64"))))]
fn install_gemma_addon(archive: &std::path::Path, root: &std::path::Path) -> Result<(), String> {
    install_runtime_files(
        archive,
        root,
        &[
            "build-metal/strata-gemma-server",
            "third_party/gemma3-gguf",
            "third_party/gemma3-LICENSE",
            ".bundled-gemma3.json",
        ],
    )
}
// Replace only owned runtime resources. Back up previous files and publish the
// manifest last; a failed extraction never touches the working installation.
#[cfg(any(test, not(all(target_os = "macos", target_arch = "aarch64"))))]
fn install_runtime_files(
    archive: &std::path::Path,
    root: &std::path::Path,
    files: &[&str],
) -> Result<(), String> {
    let stage = root.join(format!(".runtime-install-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir(&stage).map_err(|e| e.to_string())?;
    let mut published: Vec<(PathBuf, Option<PathBuf>)> = Vec::new();
    let mut result = (|| {
        let status = std::process::Command::new("/usr/bin/tar")
            .arg("-xzf")
            .arg(archive)
            .arg("-C")
            .arg(&stage)
            .args(files)
            .status()
            .map_err(|e| e.to_string())?;
        if !status.success() {
            return Err("Cannot extract bundled runtime update".into());
        }
        for name in files {
            let target = root.join(name);
            std::fs::create_dir_all(target.parent().unwrap()).map_err(|e| e.to_string())?;
            let previous = if target.exists() {
                let backup = target.with_file_name(format!(
                    "{}.recovery-{}",
                    target.file_name().unwrap().to_string_lossy(),
                    uuid::Uuid::new_v4()
                ));
                std::fs::rename(&target, &backup).map_err(|e| e.to_string())?;
                Some(backup)
            } else {
                None
            };
            published.push((target.clone(), previous));
            std::fs::rename(stage.join(name), &target).map_err(|e| e.to_string())?;
        }
        Ok(())
    })();
    if result.is_err() {
        for (target, previous) in published.into_iter().rev() {
            let restored = preserve_incomplete_install(&target).and_then(|()| {
                if let Some(previous) = previous {
                    std::fs::rename(previous, &target).map_err(|e| e.to_string())?;
                }
                Ok(())
            });
            if let Err(error) = restored {
                result = Err(format!(
                    "Runtime update failed; recovery for {} needs attention: {error}",
                    target.display()
                ));
            }
        }
    }
    let _ = std::fs::remove_dir_all(stage);
    result
}

fn managed_strata_root(app_data: &std::path::Path) -> PathBuf {
    app_data.join("Strata-metal-v2")
}

#[cfg(any(test, not(all(target_os = "macos", target_arch = "aarch64"))))]
fn bundled_strata_paths(root: &std::path::Path) -> (&'static str, &'static str, &'static str) {
    if studio_core::strata_terminal_root(root) != root {
        (
            "engine/build-metal/strata",
            "engine/build-metal/metal/ggml-common.h",
            "engine/build-metal/metal",
        )
    } else {
        (
            "build-metal/strata",
            "build-metal/metal/ggml-common.h",
            "build-metal/metal",
        )
    }
}

// Install the immutable bundled source into a writable per-user directory.  A
// partially extracted tree is never treated as an installation.
#[cfg(any(test, not(all(target_os = "macos", target_arch = "aarch64"))))]
fn install_bundled_engine(
    archive: &std::path::Path,
    app_data: &std::path::Path,
) -> Result<PathBuf, String> {
    let root = managed_strata_root(app_data);
    let (binary, quant_header, resources) = bundled_strata_paths(&root);
    if studio_core::strata_terminal_root(&root)
        .join("serve/server.py")
        .is_file()
        && studio_core::strata_setup_path(&root).is_file()
        && (!root.join(".bundled-metal.json").exists() || root.join(binary).is_file())
    {
        if root.join(".bundled-metal.json").exists()
            && !bundled_component_current(
                archive,
                &root,
                ".bundled-metal.json",
                &[binary, quant_header],
            )
        {
            let mut files = vec![binary, resources];
            if studio_core::strata_terminal_root(&root) != root {
                // Update the matching server/setup sources with the native engine.
                // Generated configs and model data live outside these owned source paths.
                files.extend([
                    "terminal",
                    "engine/metal",
                    "engine/src",
                    "engine/include",
                    "engine/third_party",
                    "engine/cmake",
                    "engine/CMakeLists.txt",
                ]);
            }
            files.push(".bundled-metal.json");
            install_runtime_files(archive, &root, &files)?;
        }
        if root.join(".bundled-metal.json").exists() && !gemma_addon_current(archive, &root) {
            install_gemma_addon(archive, &root)?;
        }
        return Ok(root);
    }
    preserve_incomplete_install(&root)?;
    std::fs::create_dir_all(app_data).map_err(|e| e.to_string())?;
    let staging = app_data.join(format!(".strata-install-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir(&staging).map_err(|e| e.to_string())?;
    let result = (|| {
        let status = std::process::Command::new("/usr/bin/tar")
            .args(["-xzf"])
            .arg(archive)
            .arg("-C")
            .arg(&staging)
            .status()
            .map_err(|e| e.to_string())?;
        if !status.success()
            || !studio_core::strata_terminal_root(&staging)
                .join("serve/server.py")
                .is_file()
            || !studio_core::strata_setup_path(&staging).is_file()
            || !staging.join("engine/build-metal/strata").is_file()
        {
            return Err("Bundled Strata extraction failed".to_string());
        }
        std::fs::rename(&staging, &root).map_err(|e| e.to_string())?;
        Ok(root)
    })();
    if result.is_err() {
        let _ = std::fs::remove_dir_all(&staging);
    }
    result
}
fn bind_studio_listener() -> std::io::Result<std::net::TcpListener> {
    match std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 8080)) {
        Err(error) if error.kind() == std::io::ErrorKind::AddrInUse => {
            std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
        }
        result => result,
    }
}

fn main() {
    let mut args = std::env::args_os().skip(1);
    let command = args.next();
    let result = match command.as_deref().and_then(std::ffi::OsStr::to_str) {
        Some("native-runtime") => Some(studio_core::native_runtime::command(args)),
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        Some("strata-runtime") => Some(strata_runtime::command(args)),
        _ => None,
    };
    if let Some(result) = result {
        match result {
            Ok(output) => println!("{output}"),
            Err(error) => {
                eprintln!("{error}");
                std::process::exit(1);
            }
        }
        return;
    }
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            let listener = bind_studio_listener()?;
            listener.set_nonblocking(true)?;
            let address = listener.local_addr()?;
            let app_data = if let Some(path) = std::env::var_os("SOLITON_DATA_DIR") {
                let path = PathBuf::from(path);
                if !path.is_absolute() {
                    return Err("SOLITON_DATA_DIR must be absolute".into());
                }
                path
            } else {
                app.path().app_data_dir()?
            };
            let resources = app.path().resource_dir()?;
            let managed = !cfg!(debug_assertions) && std::env::var_os("STRATA_ROOT").is_none();
            let (installed_root, install_error) = if managed {
                match provision(&resources, &app_data) {
                    Ok(root) => (Some(root), None),
                    Err(error) => (None, Some(error)),
                }
            } else {
                (None, None)
            };
            let root = if let Some(root) = std::env::var_os("STRATA_ROOT") {
                PathBuf::from(root)
            } else if cfg!(debug_assertions) {
                PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../Strata")
            } else {
                managed_strata_root(&app_data)
            };
            let legacy = app_data
                .parent()
                .unwrap_or(&app_data)
                .join("dev.strata.studio/studio.json");
            let mut studio = studio_core::Studio::new(root, address.port())
                .with_model_downloads(app_data.join("models"));
            if managed {
                let settings = studio.settings.get_mut();
                if let Some(root) = &installed_root {
                    if PathBuf::from(&settings.strata_root) != *root {
                        settings.strata_root = root.to_string_lossy().into();
                        settings.config.clear();
                    }
                }
                settings.python = app_data
                    .join("python-3.12.16/bin/python3")
                    .to_string_lossy()
                    .into();
            }
            // Match the headless runtime's explicit state override for isolated native QA.
            let mut studio = if let Some(path) = std::env::var_os("STUDIO_STATE_PATH") {
                studio.with_storage(PathBuf::from(path))
            } else {
                studio.with_legacy_storage(app_data.join("studio.json"), legacy)
            };
            if let Some(root) = &installed_root {
                // A saved empty default can survive an earlier failed setup.
                let settings = studio.settings.get_mut();
                if settings.config.is_empty()
                    && !settings.mock
                    && PathBuf::from(&settings.strata_root) == managed_strata_root(&app_data)
                {
                    settings.strata_root = root.to_string_lossy().into();
                }
                match strata_migration::stage(studio.settings.get_mut(), &app_data, root) {
                    Ok(Some((next, path))) => {
                        let previous = std::mem::replace(studio.settings.get_mut(), next);
                        if let Err(error) = tauri::async_runtime::block_on(studio.persist()) {
                            *studio.settings.get_mut() = previous;
                            let _ = std::fs::remove_file(path);
                            eprintln!("Soliton kept its legacy Strata configuration: {error}");
                        }
                    }
                    Ok(None) => {}
                    Err(error) => {
                        eprintln!("Soliton kept its legacy Strata configuration: {error}")
                    }
                }
            }
            let studio = Arc::new(studio);
            let (tx, rx) = tokio::sync::oneshot::channel();
            let s = studio.clone();
            tauri::async_runtime::spawn(async move {
                let listener =
                    tokio::net::TcpListener::from_std(listener).expect("nonblocking listener");
                let _ = studio_core::serve(listener, s, async {
                    let _ = rx.await;
                })
                .await;
            });
            eprintln!("Soliton: http://{address}");
            // Terminal/test termination must run the same ordered cleanup as Quit.
            // OS signal termination does not necessarily emit Tauri's Exit event.
            #[cfg(unix)]
            {
                let signal_studio = studio.clone();
                let signal_app = app.handle().clone();
                tauri::async_runtime::spawn(async move {
                    use tokio::signal::unix::{signal, SignalKind};
                    let (Ok(mut interrupt), Ok(mut terminate)) = (
                        signal(SignalKind::interrupt()),
                        signal(SignalKind::terminate()),
                    ) else {
                        return;
                    };
                    loop {
                        tokio::select! { _ = interrupt.recv() => {}, _ = terminate.recv() => {} }
                        if signal_studio.shutdown().await.is_ok() {
                            signal_app.exit(0);
                            break;
                        }
                        eprintln!("Soliton shutdown incomplete; retry stop before exiting");
                    }
                });
            }
            app.manage(Runtime {
                installation: std::sync::Mutex::new(install_error),
                install_data: app_data,
                resources,
                install_lock: tokio::sync::Mutex::new(()),
                download: tokio::sync::Mutex::new(()),
                cancel_download: std::sync::atomic::AtomicBool::new(false),
                studio,
                panels: tokio::sync::Mutex::new(()),
                shutdown: std::sync::Mutex::new(Some(tx)),
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            connection,
            open_preferences,
            close_preferences,
            #[cfg(target_os = "macos")]
            microphone::microphone_permission,
            #[cfg(target_os = "macos")]
            microphone::microphone_start,
            #[cfg(target_os = "macos")]
            microphone::microphone_stop,
            installation_status,
            retry_installation,
            inspect_huggingface_model,
            verified_huggingface_models,
            search_huggingface_models,
            huggingface_download_choices,
            download_huggingface_file,
            cancel_model_download,
            check_software_update,
            open_releases_page,
            open_roundtable_provider,
            quit_app,
            export_conversation,
            export_knowledge_report,
            select_path,
            float_panel,
            dock_panel,
            focus_workspace_tab,
            dock_workspace_tab,
            trace_workspace_drag
        ])
        .build(tauri::generate_context!())
        .expect("Cannot start Soliton")
        .run(|app, event| {
            if matches!(event, tauri::RunEvent::Exit) {
                let runtime = app.state::<Runtime>();
                tauri::async_runtime::block_on(runtime.studio.shutdown()).ok();
                if let Some(tx) = runtime.shutdown.lock().unwrap().take() {
                    let _ = tx.send(());
                };
            }
        });
}

#[cfg(test)]
mod bundled_engine_tests {
    use super::install_bundled_engine;
    #[test]
    fn gemma_addon_upgrade_preserves_existing_models_and_config() {
        let base =
            std::env::temp_dir().join(format!("soliton-gemma-upgrade-{}", uuid::Uuid::new_v4()));
        let source = base.join("source");
        let root = base.join("installed");
        for folder in [
            source.join("build-metal"),
            source.join("third_party/gemma3-gguf/gguf"),
            root.clone(),
        ] {
            std::fs::create_dir_all(folder).unwrap();
        }
        for (name, text) in [
            ("build-metal/strata-gemma-server", "backend"),
            ("third_party/gemma3-gguf/gguf/__init__.py", "converter"),
            ("third_party/gemma3-LICENSE", "license"),
            (".bundled-gemma3.json", "manifest"),
        ] {
            std::fs::write(source.join(name), text).unwrap();
        }
        std::fs::write(root.join("strata-q2_0.json"), "user configuration").unwrap();
        let archive = base.join("addon.tar.gz");
        assert!(std::process::Command::new("/usr/bin/tar")
            .arg("-czf")
            .arg(&archive)
            .arg("-C")
            .arg(&source)
            .args([
                "build-metal/strata-gemma-server",
                "third_party/gemma3-gguf",
                "third_party/gemma3-LICENSE",
                ".bundled-gemma3.json"
            ])
            .status()
            .unwrap()
            .success());
        super::install_gemma_addon(&archive, &root).unwrap();
        assert_eq!(
            std::fs::read_to_string(root.join("strata-q2_0.json")).unwrap(),
            "user configuration"
        );
        assert!(root.join("build-metal/strata-gemma-server").is_file());
        assert!(root.join(".bundled-gemma3.json").is_file());
        assert!(super::gemma_addon_current(&archive, &root));
        std::fs::write(root.join(".bundled-gemma3.json"), "older manifest").unwrap();
        assert!(!super::gemma_addon_current(&archive, &root));
        std::fs::remove_dir_all(base).unwrap();
    }
    #[test]
    fn metal_update_preserves_configuration_and_failed_extraction_keeps_old_runtime() {
        let base =
            std::env::temp_dir().join(format!("soliton-metal-update-{}", uuid::Uuid::new_v4()));
        let source = base.join("source");
        let root = base.join("installed");
        for folder in [source.join("build-metal/metal"), root.join("build-metal")] {
            std::fs::create_dir_all(folder).unwrap();
        }
        std::fs::write(source.join("build-metal/strata"), "new runtime").unwrap();
        std::fs::write(
            source.join("build-metal/metal/ggml-common.h"),
            "shader resource",
        )
        .unwrap();
        std::fs::write(source.join(".bundled-metal.json"), "new manifest").unwrap();
        std::fs::write(root.join("build-metal/strata"), "old runtime").unwrap();
        std::fs::write(root.join(".bundled-metal.json"), "old manifest").unwrap();
        std::fs::write(root.join("strata-custom.json"), "user configuration").unwrap();
        let archive = base.join("runtime.tar.gz");
        assert!(std::process::Command::new("/usr/bin/tar")
            .arg("-czf")
            .arg(&archive)
            .arg("-C")
            .arg(&source)
            .args([
                "build-metal/strata",
                "build-metal/metal",
                ".bundled-metal.json"
            ])
            .status()
            .unwrap()
            .success());
        let files = ["build-metal/strata", "build-metal/metal/ggml-common.h"];
        assert!(!super::bundled_component_current(
            &archive,
            &root,
            ".bundled-metal.json",
            &files
        ));
        assert!(super::install_runtime_files(
            &archive,
            &root,
            &["build-metal/strata", "missing-manifest"]
        )
        .is_err());
        assert_eq!(
            std::fs::read_to_string(root.join("build-metal/strata")).unwrap(),
            "old runtime"
        );
        super::install_runtime_files(
            &archive,
            &root,
            &[
                "build-metal/strata",
                "build-metal/metal",
                ".bundled-metal.json",
            ],
        )
        .unwrap();
        assert!(super::bundled_component_current(
            &archive,
            &root,
            ".bundled-metal.json",
            &files
        ));
        assert_eq!(
            std::fs::read_to_string(root.join("strata-custom.json")).unwrap(),
            "user configuration"
        );
        assert!(std::fs::read_dir(root.join("build-metal"))
            .unwrap()
            .flatten()
            .any(|e| e.file_name().to_string_lossy().contains("recovery")));
        std::fs::remove_dir_all(base).unwrap();
    }
    fn archive_fixture(source: &std::path::Path, archive: &std::path::Path) {
        let entries: Vec<_> = std::fs::read_dir(source)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert!(std::process::Command::new("/usr/bin/tar")
            .arg("-czf")
            .arg(archive)
            .arg("-C")
            .arg(source)
            .args(entries)
            .status()
            .unwrap()
            .success());
    }

    #[test]
    fn split_revision_update_keeps_sources_and_engine_together() {
        let base =
            std::env::temp_dir().join(format!("soliton-source-update-{}", uuid::Uuid::new_v4()));
        let source = base.join("source");
        let data = base.join("data");
        for folder in [
            "terminal/serve",
            "engine/metal",
            "engine/src",
            "engine/include",
            "engine/third_party",
            "engine/cmake",
            "engine/build-metal/metal",
            "build-metal",
            "third_party/gemma3-gguf/gguf",
        ] {
            std::fs::create_dir_all(source.join(folder)).unwrap();
        }
        for file in [
            "terminal/serve/server.py",
            "engine/metal/setup_mac.py",
            "engine/build-metal/strata",
            "engine/build-metal/metal/ggml-common.h",
            "engine/CMakeLists.txt",
        ] {
            std::fs::write(source.join(file), "old revision").unwrap();
        }
        for file in [
            "build-metal/strata-gemma-server",
            "third_party/gemma3-gguf/gguf/__init__.py",
            "third_party/gemma3-LICENSE",
            ".bundled-gemma3.json",
        ] {
            std::fs::write(source.join(file), "unchanged addon").unwrap();
        }
        std::fs::write(source.join(".bundled-metal.json"), "old manifest").unwrap();
        let archive = base.join("strata.tar.gz");
        archive_fixture(&source, &archive);
        let root = install_bundled_engine(&archive, &data).unwrap();
        std::fs::write(root.join("engine/strata-custom.json"), "user configuration").unwrap();
        std::fs::write(root.join("model.bin"), "existing model").unwrap();
        for file in [
            "terminal/serve/server.py",
            "engine/metal/setup_mac.py",
            "engine/build-metal/strata",
            "engine/build-metal/metal/ggml-common.h",
            "engine/CMakeLists.txt",
        ] {
            std::fs::write(source.join(file), "new revision").unwrap();
        }
        std::fs::write(source.join(".bundled-metal.json"), "new manifest").unwrap();
        archive_fixture(&source, &archive);
        install_bundled_engine(&archive, &data).unwrap();
        for file in [
            "terminal/serve/server.py",
            "engine/metal/setup_mac.py",
            "engine/build-metal/strata",
            "engine/CMakeLists.txt",
        ] {
            assert_eq!(
                std::fs::read_to_string(root.join(file)).unwrap(),
                "new revision"
            );
        }
        assert_eq!(
            std::fs::read_to_string(root.join("engine/strata-custom.json")).unwrap(),
            "user configuration"
        );
        assert_eq!(
            std::fs::read_to_string(root.join("model.bin")).unwrap(),
            "existing model"
        );
        assert!(std::fs::read_dir(&root)
            .unwrap()
            .flatten()
            .any(|entry| entry
                .file_name()
                .to_string_lossy()
                .starts_with("terminal.recovery-")));
        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn failed_runtime_publish_restores_already_updated_sources() {
        let base =
            std::env::temp_dir().join(format!("soliton-update-rollback-{}", uuid::Uuid::new_v4()));
        let source = base.join("source");
        let root = base.join("installed");
        for folder in [
            source.join("terminal/serve"),
            source.join("blocked"),
            root.join("terminal/serve"),
        ] {
            std::fs::create_dir_all(folder).unwrap();
        }
        std::fs::write(source.join("terminal/serve/server.py"), "new server").unwrap();
        std::fs::write(source.join("blocked/file"), "cannot publish here").unwrap();
        std::fs::write(source.join(".bundled-metal.json"), "new manifest").unwrap();
        std::fs::write(root.join("terminal/serve/server.py"), "old server").unwrap();
        std::fs::write(root.join("blocked"), "user file").unwrap();
        std::fs::write(root.join(".bundled-metal.json"), "old manifest").unwrap();
        let archive = base.join("strata.tar.gz");
        archive_fixture(&source, &archive);
        assert!(super::install_runtime_files(
            &archive,
            &root,
            &[
                "terminal/serve/server.py",
                "blocked/file",
                ".bundled-metal.json"
            ]
        )
        .is_err());
        assert_eq!(
            std::fs::read_to_string(root.join("terminal/serve/server.py")).unwrap(),
            "old server"
        );
        assert_eq!(
            std::fs::read_to_string(root.join("blocked")).unwrap(),
            "user file"
        );
        assert_eq!(
            std::fs::read_to_string(root.join(".bundled-metal.json")).unwrap(),
            "old manifest"
        );
        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn install_is_atomic_and_preserves_existing_tree() {
        let base =
            std::env::temp_dir().join(format!("soliton-install-test-{}", uuid::Uuid::new_v4()));
        let source = base.join("source");
        let data = base.join("data");
        std::fs::create_dir_all(source.join("terminal/serve")).unwrap();
        std::fs::create_dir_all(source.join("engine/metal")).unwrap();
        std::fs::write(source.join("terminal/serve/server.py"), "original").unwrap();
        std::fs::write(source.join("engine/metal/setup_mac.py"), "setup").unwrap();
        std::fs::create_dir_all(source.join("engine/build-metal")).unwrap();
        std::fs::write(source.join("engine/build-metal/strata"), "engine").unwrap();
        let archive = base.join("strata.tar.gz");
        assert!(std::process::Command::new("/usr/bin/tar")
            .arg("-czf")
            .arg(&archive)
            .arg("-C")
            .arg(&source)
            .arg(".")
            .status()
            .unwrap()
            .success());
        let root = install_bundled_engine(&archive, &data).unwrap();
        std::fs::write(root.join("terminal/serve/server.py"), "user data").unwrap();
        install_bundled_engine(&archive, &data).unwrap();
        assert_eq!(
            std::fs::read_to_string(root.join("terminal/serve/server.py")).unwrap(),
            "user data"
        );
        std::fs::remove_file(root.join("terminal/serve/server.py")).unwrap();
        std::fs::write(root.join("keep-user-config.json"), "preserve").unwrap();
        install_bundled_engine(&archive, &data).unwrap();
        assert!(root.join("terminal/serve/server.py").is_file());
        let backup = std::fs::read_dir(&data)
            .unwrap()
            .flatten()
            .find(|e| e.file_name().to_string_lossy().contains(".recovery-"))
            .unwrap()
            .path();
        assert_eq!(
            std::fs::read_to_string(backup.join("keep-user-config.json")).unwrap(),
            "preserve"
        );
        std::fs::remove_dir_all(base).unwrap();
    }
}
