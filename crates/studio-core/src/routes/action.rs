use crate::{
    authorized, capabilities, catalog, coded_error, conversations, engine, error, layout,
    maintain_prefix, maintain_prefix_operation, valid_appearance, Message, Settings, Studio,
    LaunchSelection, ENGINE_START_CANCELLED, MODEL_SELECTION_CHANGED, PHOTON_MODEL_UNSUPPORTED,
};
use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use serde_json::{json, Value};
use std::sync::Arc;

pub(crate) async fn action(
    State(s): State<Arc<Studio>>,
    h: HeaderMap,
    Json(v): Json<Value>,
) -> Response {
    if !authorized(&h, &s) {
        return error(StatusCode::UNAUTHORIZED, "Studio token required");
    }
    if v["action"] == "traceDocking" {
        let mut trace = s.docking_diagnostics.lock().await;
        trace.enabled = v["enabled"].as_bool().unwrap_or(false);
        trace.events.clear();
        return Json(json!({"ok":true})).into_response();
    }
    let result = match v["action"].as_str().unwrap_or("") {
        "workspaceMode" => match v["mode"].as_str() {
            Some(mode @ ("inference" | "knowledge" | "roundtable")) => {
                s.document.write().await.workspace_mode = mode.into();
                Ok(())
            }
            _ => Err("Unknown workspace mode".into()),
        },
        "switchEngine" | "switchMlxSsdTo4096" => {
            let result = if v["action"] == "switchMlxSsdTo4096" {
                s.select_engine(engine::Engine::VllmApple, true).await
            } else {
                match serde_json::from_value(v["engine"].clone()) {
                    Ok(engine) => s.select_engine(engine, false).await,
                    Err(_) => Err(engine::SwitchError::Configuration("Invalid engine".into())),
                }
            };
            return match result {
                Ok(()) => Json(json!({"ok":true})).into_response(),
                Err(engine::SwitchError::Qualification(reason)) => coded_error(
                    StatusCode::BAD_REQUEST, &reason, format!("4,096-token MLX SSD qualification failed ({reason})"),
                ),
                Err(engine::SwitchError::Configuration(message)) => error(StatusCode::BAD_REQUEST, message),
            };
        }
        "inspectPrefix" => {
            let settings = s.settings.read().await.clone();
            if settings.engine != engine::Engine::MlxPrefix {
                return error(StatusCode::CONFLICT, "Select MLX SSD");
            }
            return match settings.prefix_cache.inspect().await {
                Ok(value) => Json(value).into_response(),
                Err(e) => error(StatusCode::BAD_REQUEST, e),
            };
        }
        "trimPrefixCache" => return maintain_prefix(&s, true).await,
        "cleanupPrefixStaging" => return maintain_prefix_operation(&s, false, true).await,
        "inspectVllm" => s.inspect_vllm().await,
        "refreshBackendBudget" => s.refresh_backend_budget().await,
        "engineChoices" => return Json(s.engine_choices().await).into_response(),
        "strataConfigs" => {
            let settings = s.settings.read().await.clone();
            let configs = s.selectable_strata_configs(&settings).await;
            return Json(configs).into_response();
        }
        "selectStrataConfig" => s.select_strata_config(v["config"].as_str().unwrap_or("")).await,
        "start" => {
            let selection = if v.get("engine").is_some() || v.get("model").is_some() {
                match serde_json::from_value::<LaunchSelection>(v.clone()) {
                    Ok(selection) if v.get("strataConfig").is_none() => Some(selection),
                    _ => return error(StatusCode::BAD_REQUEST, "Invalid engine/model selection"),
                }
            } else if let Some(config) = v.get("strataConfig") {
                match (config.as_str(), v["mock"].as_bool()) {
                    (Some(config), Some(mock)) => Some(LaunchSelection {
                        engine: engine::Engine::Strata, model: config.into(), mock: Some(mock),
                    }),
                    _ => return error(StatusCode::BAD_REQUEST, "Invalid Strata selection"),
                }
            } else { None };
            match s.start_selected(selection).await {
                Err(message) if message == ENGINE_START_CANCELLED =>
                    return coded_error(StatusCode::CONFLICT, "engine_start_cancelled", message),
                Err(message) if message == MODEL_SELECTION_CHANGED =>
                    return coded_error(StatusCode::CONFLICT, "model_selection_changed", message),
                Err(message) if message == PHOTON_MODEL_UNSUPPORTED =>
                    return coded_error(StatusCode::BAD_REQUEST, "photon_model_unsupported", message),
                result => result,
            }
        }
        "applyMemoryRestart" => match serde_json::from_value(v["memory"].clone()) {
            Ok(memory) => s.apply_memory_restart(memory).await,
            Err(_) => Err("Invalid Metal memory settings".into()),
        },
        "prepare" => {
            s.prepare(
                v["model"].as_str().unwrap_or(""),
                v["confirmed"].as_bool().unwrap_or(false),
            )
            .await
        }
        "inspectLocalModel" => {
            let path = v["path"].as_str().unwrap_or("");
            return match s.inspect_local(path).await {
                Ok(mut info) => {
                    let path = std::path::Path::new(path);
                    let settings = s.settings.read().await.clone();
                    let compatibility = crate::model_compatibility::local(path, &settings, &info).await;
                    info["capabilityModel"] = json!(capabilities::library_model(&info, &compatibility));
                    info["compatibility"] = compatibility;
                    Json(info).into_response()
                }
                Err(e) => error(StatusCode::BAD_REQUEST, e),
            };
        }
        "useLocalModel" => {
            s.use_local(
                v["path"].as_str().unwrap_or(""),
                v["confirmed"].as_bool().unwrap_or(false),
            )
            .await
        }
        "cancelPreparation" => s.cancel_preparation().await,
        "workspaceTab" | "moveWorkspaceTab" => {
            let tab = v["tab"].as_str().unwrap_or("");
            let before = if v["action"] == "moveWorkspaceTab" {
                Some(v["before"].as_str().unwrap_or(""))
            } else {
                None
            };
            s.document.write().await.layout.workspace(tab, before)
        }
        "dockWorkspaceTab" | "resetWorkspace" => {
            let mut d = s.document.write().await;
            // Native windows must return to their slots before changing group membership.
            if d.detached
                .iter()
                .any(|id| id == "workspace" || id.starts_with("group-"))
            {
                Err("Dock floating workspace groups before changing the split".into())
            } else if v["action"] == "dockWorkspaceTab" {
                d.layout.dock(
                    v["tab"].as_str().unwrap_or(""),
                    v["target"].as_str().unwrap_or(""),
                    v["placement"].as_str().unwrap_or(""),
                )
            } else {
                d.layout.workspace_order = layout::Layout::default().workspace_order;
                d.layout.workspace_active = "chat".into();
                d.layout.workspace_split = None;
                d.layout.workspace_ratio = 50;
                Ok(())
            }
        }
        "resizeWorkspace" => s
            .document
            .write()
            .await
            .layout
            .resize_workspace(v["ratio"].as_u64().unwrap_or(0)),
        "layout" => {
            let mut document = s.document.write().await;
            match document.layout.patch(&v["layout"]) {
                Ok(layout) => {
                    document.layout = layout;
                    Ok(())
                }
                Err(e) => Err(e),
            }
        }
        "stop" => s.stop().await,
        "appearance" => {
            let mut settings = s.settings.write().await;
            let size = v
                .get("chatFontSize")
                .map(|n| n.as_u64().filter(|n| *n <= 255).map(|n| n as u8));
            let theme = v.get("theme").map(|n| n.as_str());
            match (size, theme) {
                (Some(None), _) | (_, Some(None)) => Err("Invalid appearance settings".into()),
                _ => {
                    let size = size.flatten().unwrap_or(settings.chat_font_size);
                    let theme = theme.flatten().unwrap_or(&settings.theme).to_string();
                    if valid_appearance(size, &theme) {
                        settings.chat_font_size = size;
                        settings.theme = theme;
                        Ok(())
                    } else {
                        Err("Invalid appearance settings".into())
                    }
                }
            }
        }
        "settings" => match serde_json::from_value::<Settings>(v["settings"].clone()) {
            Ok(mut settings)
                if valid_appearance(settings.chat_font_size, &settings.theme)
                    && settings.max_tokens > 0
                    && settings.max_tokens <= 262144
                    && settings.temperature.is_finite()
                    && (0.0..=2.0).contains(&settings.temperature)
                    && ["en", "ja", "zh"].contains(&settings.language.as_str())
                    && catalog::valid_directories(&settings.model_directories)
                    && settings.metal_memory.valid(s.memory_bytes)
                    && settings.vllm.valid()
                    && (settings.engine != engine::Engine::Lfm3Omni || settings.omni.valid())
                    && settings.prefix_cache.valid() =>
            {
                let _lifecycle = s.lifecycle.lock().await;
                if s.preparation.lock().await.busy() {
                    return error(
                        StatusCode::CONFLICT,
                        "Settings are locked during model preparation",
                    );
                }
                let current = s.settings.read().await.clone();
                settings.recent_strata_configs = current.recent_strata_configs;
                if settings.config != current.config {
                    settings.remember_strata_config(&current.config);
                }
                settings.mlx_ssd_previous_preference = current.mlx_ssd_previous_preference;
                if settings.engine != current.engine {
                    return error(StatusCode::CONFLICT, "Use switchEngine to change engines");
                }
                let strata_runtime_changed = current.engine == engine::Engine::Strata
                    && (settings.strata_root != current.strata_root
                        || settings.python != current.python
                        || settings.config != current.config
                        || settings.mock != current.mock);
                if strata_runtime_changed
                    || settings.photon_cpu != current.photon_cpu
                    || settings.photon_cpu_python != current.photon_cpu_python
                    || settings.photon_python != current.photon_python
                    || settings.photon_model != current.photon_model
                    || settings.vllm != current.vllm
                    || settings.omni != current.omni
                    || settings.prefix_cache != current.prefix_cache
                {
                    let mut process = s.process.lock().await;
                    if process.is_running() {
                        return error(
                            StatusCode::CONFLICT,
                            "Stop the engine before changing runtime settings",
                        );
                    }
                }
                if settings.metal_memory != current.metal_memory {
                    let mut process = s.process.lock().await;
                    if process.is_running() {
                        return error(
                            StatusCode::CONFLICT,
                            "Stop the engine before changing memory settings",
                        );
                    }
                }
                if settings.metal_memory != s.settings.read().await.metal_memory {
                    s.capture_memory().await;
                    s.memory_usage
                        .lock()
                        .await
                        .event("settings", Some(settings.metal_memory.context));
                }
                if settings.vllm != current.vllm {
                    if let Err(e) = s.token_counter.lock().await.stop().await {
                        return error(StatusCode::CONFLICT, e);
                    }
                    *s.vllm_inspection.lock().await = None;
                }
                *s.settings.write().await = settings;
                Ok(())
            }
            _ => Err("Invalid settings".into()),
        },
        "newConversation" | "switchConversation" | "deleteConversation" => {
            let mut d = s.document.write().await;
            conversations::change(
                &mut d,
                v["action"].as_str().unwrap(),
                v["id"].as_str().unwrap_or(""),
            )
        }
        "photonRevisionFile" | "swapPhotonRevisions" => {
            let mut d = s.document.write().await;
            if d.generating || v["conversationId"].as_str() != Some(d.conversations.active_id.as_str())
                || v["revisionSet"].as_str() != d.photon_revisions.id()
            {
                return coded_error(StatusCode::CONFLICT, "photon_revisions_changed",
                                   "The conversation or source versions changed. Refresh and try again.");
            }
            d.photon_revisions.update(&v).map(|changed| {
                if changed {
                    let current = d.photon_revisions.id().map(str::to_owned);
                    crate::photon::invalidate_file_evidence(d.messages_mut(), current.as_deref());
                    d.conversations.touch();
                }
            }).map_err(str::to_owned)
        }
        "photonRevisionSource" => {
            let d = s.document.read().await;
            if v["conversationId"].as_str() == Some(d.conversations.active_id.as_str()) {
                if let Some(source) = d.photon_revisions.open(&v) {
                    return Json(source).into_response();
                }
            }
            return coded_error(StatusCode::CONFLICT, "photon_revisions_changed",
                               "The source changed. Ask again to see its evidence.");
        }
        "messages" => match serde_json::from_value::<Vec<Message>>(v["messages"].clone()) {
            Ok(mut m)
                if m.len() <= 1000
                    && m.iter().all(|x| {
                        ["system", "user", "assistant"].contains(&x.role.as_str())
                            && x.content.len() <= 1_000_000
                    }) =>
            {
                let mut d = s.document.write().await;
                if d.generating {
                    return error(StatusCode::CONFLICT, "Conversation is generating");
                }
                crate::photon::revalidate_transcript_evidence(&mut m);
                crate::photon::invalidate_file_evidence(&mut m, d.photon_revisions.id());
                *d.messages_mut() = m;
                d.conversations.touch();
                Ok(())
            }
            _ => Err("Invalid messages".into()),
        },
        "detach" | "dock" => {
            let panel = v["panel"].as_str().unwrap_or("");
            if !["engine", "api", "logs"].contains(&panel) {
                Err("Invalid panel".into())
            } else {
                let mut d = s.document.write().await;
                d.detached.retain(|x| x != panel);
                if v["action"] == "detach" {
                    d.detached.push(panel.into());
                }
                Ok(())
            }
        }
        "clearLogs" => {
            s.logs.lock().await.clear();
            Ok(())
        }
        _ => Err("Unknown action".into()),
    };
    match result {
        Ok(()) => match s.persist().await {
            Ok(()) => Json(json!({"ok":true})).into_response(),
            Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
        },
        Err(e) => error(StatusCode::BAD_REQUEST, e),
    }
}
