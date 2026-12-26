use super::*;
use crate::routes::chat::dispatch_chat;
use axum::body::Body;

#[test]
fn storage_relocates_the_renamed_strata_source() {
    let temp = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
    let new_root = temp.join("Strata-apple");
    for file in ["terminal/serve/server.py", ".venv/bin/python", "terminal/strata-q2_0.json"] {
        let path = new_root.join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, "").unwrap();
    }
    let new_root = new_root.canonicalize().unwrap();
    let old_root = new_root.with_file_name("Strata");
    let external_config = new_root.with_file_name("custom.json");
    let settings = Settings {
        strata_root: old_root.to_string_lossy().into_owned(),
        python: old_root.join(".venv/bin/python").to_string_lossy().into_owned(),
        config: old_root.join("terminal/strata-q2_0.json").to_string_lossy().into_owned(),
        recent_strata_configs: vec![external_config.to_string_lossy().into_owned()],
        ..Settings::default()
    };
    let state = temp.join("studio.json");
    std::fs::write(&state, serde_json::to_vec(&json!({"settings":settings})).unwrap()).unwrap();
    let mut studio = Studio::new(new_root.clone(), 8080).with_storage(state.clone());
    let loaded = studio.settings.get_mut();
    assert_eq!(PathBuf::from(&loaded.strata_root), new_root);
    assert_eq!(PathBuf::from(&loaded.python), new_root.join(".venv/bin/python"));
    assert_eq!(PathBuf::from(&loaded.config), new_root.join("terminal/strata-q2_0.json"));
    assert_eq!(PathBuf::from(&loaded.recent_strata_configs[0]), external_config);
    std::fs::create_dir(&old_root).unwrap();
    let mut studio = Studio::new(new_root, 8080).with_storage(state);
    assert_eq!(PathBuf::from(&studio.settings.get_mut().strata_root), old_root);
    std::fs::remove_dir_all(temp).unwrap();
}

#[tokio::test]
async fn allocation_pump_keeps_reading_after_non_utf8_metadata() {
    let collector = std::sync::Arc::new(tokio::sync::Mutex::new(
        crate::allocation_report::Collector::default(),
    ));
    let logs = std::sync::Arc::new(tokio::sync::Mutex::new(Default::default()));
    let stream: &[u8] = b"metadata \xff\nllama_kv_cache: Metal KV buffer size = 16.00 MiB\n";
    super::pump_allocations(stream, logs, collector.clone())
        .await
        .unwrap();
    let report = collector.lock().await.report("test".into(), 1);
    assert_eq!(report.kv_bytes, Some(16 * 1024 * 1024));
}

#[tokio::test]
async fn cancelled_inference_admission_does_not_leave_engine_busy() {
    let studio = Arc::new(Studio::new(PathBuf::new(), 8080));
    let memory = studio.memory_usage.lock().await;
    {
        let mut admission = Box::pin(InferenceGuard::new(studio.clone()));
        assert!(futures_util::poll!(admission.as_mut()).is_pending());
    }
    assert_eq!(studio.active_requests.load(Ordering::SeqCst), 0);
    drop(memory);
    let guard = InferenceGuard::new(studio.clone()).await;
    assert_eq!(studio.active_requests.load(Ordering::SeqCst), 1);
    drop(guard);
    assert_eq!(studio.active_requests.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn pending_token_admission_keeps_state_available_and_rejects_changed_history() {
    use tokio::sync::Semaphore;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let engine_port = listener.local_addr().unwrap().port();
    let release_count = Arc::new(Semaphore::new(0));
    let (counted, mut counts) = tokio::sync::mpsc::unbounded_channel();
    let dispatched = Arc::new(AtomicUsize::new(0));
    let backend = Router::new()
        .route("/health", get(|| async { Json(json!({"status":"ok"})) }))
        .route("/v1/chat/completions/input_tokens", post({
            let release_count = release_count.clone();
            move |Json(body): Json<Value>| async move {
                counted.send(body["messages"].clone()).unwrap();
                release_count.acquire().await.unwrap().forget();
                Json(json!({"input_tokens":20}))
            }
        }))
        .route("/v1/chat/completions", post({
            let dispatched = dispatched.clone();
            move || async move {
                dispatched.fetch_add(1, Ordering::SeqCst);
                (
                    [("content-type", "text/event-stream")],
                    "data: {\"choices\":[{\"delta\":{\"content\":\"42\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
                )
            }
        }));
    let backend = tokio::spawn(async move { axum::serve(listener, backend).await.unwrap() });
    let studio = Arc::new(Studio::new(PathBuf::new(), 8080));
    let current_chat = {
        let mut doc = studio.document.write().await;
        doc.messages_mut().push(Message {
            role: "user".into(),
            content: "Earlier turn".into(),
            attachments: vec![],
            inference: None,
        });
        doc.conversations.active_id.clone()
    };
    {
        let mut engine = studio.process.lock().await;
        engine.port = engine_port;
        engine.memory = Some(json!({"strataTextContext":512}));
        engine.child = Some(
            Command::new("/bin/sleep")
                .arg("30")
                .kill_on_drop(true)
                .spawn()
                .unwrap(),
        );
    }
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let gateway = router(studio.clone());
    let gateway = tokio::spawn(async move { axum::serve(listener, gateway).await.unwrap() });
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(3))
        .build()
        .unwrap();
    let send_chat = |prompt: &str| {
        client
            .post(format!("{origin}/studio/chat"))
            .header("x-studio-token", &studio.token)
            .json(
                &json!({"conversationId":current_chat,"messages":[{"role":"user","content":prompt}],
                "max_tokens":8,"stream":true}),
            )
            .send()
    };
    let changing = tokio::spawn(send_chat("Discard this draft"));
    let observed = tokio::time::timeout(Duration::from_secs(2), counts.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(observed[0]["content"], "Earlier turn");
    let before = client
        .get(format!("{origin}/studio/state"))
        .header("x-studio-token", &studio.token)
        .send()
        .await
        .unwrap()
        .json::<Value>()
        .await
        .unwrap();
    assert_eq!(before["document"]["generating"], false);
    assert_eq!(before["document"]["messages"].as_array().unwrap().len(), 1);
    for action in [
        json!({"action":"newConversation"}),
        json!({"action":"switchConversation","id":current_chat}),
    ] {
        let response = client
            .post(format!("{origin}/studio/action"))
            .header("x-studio-token", &studio.token)
            .json(&action)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }
    release_count.add_permits(1);
    let rejected = changing.await.unwrap().unwrap();
    assert_eq!(rejected.status(), StatusCode::CONFLICT);
    assert_eq!(
        rejected.json::<Value>().await.unwrap()["error"]["code"],
        "conversation_changed"
    );
    assert_eq!(dispatched.load(Ordering::SeqCst), 0);
    assert_eq!(studio.document.read().await.messages.len(), 1);

    release_count.add_permits(1);
    let accepted = send_chat("Keep this draft").await.unwrap();
    assert_eq!(accepted.status(), StatusCode::OK);
    assert!(accepted.text().await.unwrap().contains("\"42\""));
    let doc = studio.document.read().await;
    assert_eq!(dispatched.load(Ordering::SeqCst), 1);
    assert_eq!(doc.messages[1].content, "Keep this draft");
    assert_eq!(doc.messages[2].content, "42");
    assert!(!doc.generating);
    gateway.abort();
    backend.abort();
}

#[tokio::test]
async fn disconnected_previews_leave_the_engine_queue_before_counting() {
    use crate::routes::chat::chat_budget;
    use axum::extract::State;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let (drafts, mut received) = tokio::sync::mpsc::unbounded_channel();
    let backend = Router::new().route(
        "/v1/chat/completions/input_tokens",
        post(move |Json(body): Json<Value>| async move {
            drafts.send(body["messages"][0]["content"].clone()).unwrap();
            Json(json!({"input_tokens":20}))
        }),
    );
    let backend = tokio::spawn(async move { axum::serve(listener, backend).await.unwrap() });
    let studio = Arc::new(Studio::new(PathBuf::new(), 8080));
    let conversation = studio.document.read().await.conversations.active_id.clone();
    {
        let mut engine = studio.process.lock().await;
        engine.port = port;
        engine.memory = Some(json!({"strataTextContext":512}));
        engine.child = Some(
            Command::new("/bin/sleep")
                .arg("30")
                .kill_on_drop(true)
                .spawn()
                .unwrap(),
        );
    }
    let mut headers = HeaderMap::new();
    headers.insert("x-studio-token", studio.token.parse().unwrap());
    let preview = |draft: &str| {
        chat_budget(
            State(studio.clone()),
            headers.clone(),
            Json(json!({"conversationId":conversation, "content":draft, "max_tokens":8})),
        )
    };

    let lifecycle = studio.lifecycle.lock().await;
    for draft in ["Old draft", "Superseded draft"] {
        let mut cancelled = Box::pin(preview(draft));
        assert!(futures_util::poll!(cancelled.as_mut()).is_pending());
        tokio::task::yield_now().await;
    }
    let mut latest = Box::pin(preview("Current draft"));
    assert!(futures_util::poll!(latest.as_mut()).is_pending());
    drop(lifecycle);

    let response = tokio::time::timeout(Duration::from_secs(2), latest)
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(received.try_recv().unwrap(), "Current draft");
    assert!(received.try_recv().is_err());
    backend.abort();
}

#[cfg(unix)]
#[tokio::test]
async fn incomplete_api_body_does_not_block_engine_stop() {
    use crate::routes::proxy::proxy;
    use axum::{body::Bytes, extract::State, http::Request};
    use tokio_stream::wrappers::ReceiverStream;

    let studio = Arc::new(Studio::new(PathBuf::new(), 8080));
    {
        let mut command = Command::new("/bin/sleep");
        command.arg("30").kill_on_drop(true).process_group(0);
        let child = command.spawn().unwrap();
        let mut process = studio.process.lock().await;
        process.group = child.id();
        process.child = Some(child);
    }
    let (upload, chunks) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(2);
    upload.send(Ok(Bytes::from_static(b"{"))).await.unwrap();
    let request = Request::post("/v1/chat/completions")
        .header("x-studio-token", &studio.token)
        .header("content-type", "application/json")
        .body(Body::from_stream(ReceiverStream::new(chunks)))
        .unwrap();
    let mut pending = Box::pin(proxy(State(studio.clone()), request));
    assert!(futures_util::poll!(pending.as_mut()).is_pending());

    tokio::time::timeout(Duration::from_secs(2), studio.stop())
        .await
        .expect("engine stop must not wait for API request content")
        .unwrap();
    assert!(studio.process.lock().await.child.is_none());
    assert_eq!(studio.active_requests.load(Ordering::SeqCst), 0);

    upload.send(Ok(Bytes::from_static(b"}"))).await.unwrap();
    drop(upload);
    assert_eq!(pending.await.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn api_model_discovery_and_inference_admission_do_not_wait_on_each_other() {
    use crate::routes::{chat::chat_budget, proxy::proxy};
    use axum::{extract::State, http::Request};
    use tokio::sync::Semaphore;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let (arrived, mut listings) = tokio::sync::mpsc::unbounded_channel();
    let release = Arc::new(Semaphore::new(0));
    let backend = Router::new()
        .route("/v1/models", get({
            let release = release.clone();
            move || async move {
                arrived.send(()).unwrap();
                release.acquire().await.unwrap().forget();
                Json(json!({"object":"list","data":[{"id":"fixture"}]}))
            }
        }))
        .route("/v1/chat/completions/input_tokens", post(|| async {
            Json(json!({"input_tokens":20}))
        }));
    let backend = tokio::spawn(async move { axum::serve(listener, backend).await.unwrap() });
    let studio = Arc::new(Studio::new(PathBuf::new(), 8080));
    let conversation = studio.document.read().await.conversations.active_id.clone();
    {
        let mut process = studio.process.lock().await;
        process.port = port;
        process.memory = Some(json!({"strataTextContext":512}));
        process.child = Some(
            Command::new("/bin/sleep").arg("30").kill_on_drop(true).spawn().unwrap(),
        );
    }
    let mut headers = HeaderMap::new();
    headers.insert("x-studio-token", studio.token.parse().unwrap());
    let list = || {
        let request = Request::get("/v1/models")
            .header("x-studio-token", &studio.token)
            .body(Body::empty()).unwrap();
        tokio::spawn(proxy(State(studio.clone()), request))
    };

    let lifecycle = studio.lifecycle.lock().await;
    let listing = list();
    let deadline = Duration::from_secs(2);
    tokio::time::timeout(deadline, listings.recv()).await.unwrap().unwrap();
    assert_eq!(studio.active_requests.load(Ordering::SeqCst), 0);
    drop(lifecycle);

    let preview = chat_budget(State(studio.clone()), headers, Json(json!({
        "conversationId":conversation, "content":"Current draft", "max_tokens":8,
    })));
    assert_eq!(tokio::time::timeout(deadline, preview).await.unwrap().status(), StatusCode::OK);
    release.add_permits(1);
    let response = tokio::time::timeout(deadline, listing).await.unwrap().unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), 1024).await.unwrap();
    assert_eq!(serde_json::from_slice::<Value>(&bytes).unwrap()["data"][0]["id"], "fixture");

    for engine in [engine::Engine::Lfm3Omni, engine::Engine::MlxPrefix] {
        studio.settings.write().await.engine = engine;
        let inference = InferenceGuard::new(studio.clone()).await;
        let listing = list();
        tokio::time::timeout(deadline, listings.recv()).await.unwrap().unwrap();
        assert_eq!(studio.active_requests.load(Ordering::SeqCst), 1);
        release.add_permits(1);
        assert_eq!(tokio::time::timeout(deadline, listing).await.unwrap().unwrap().status(), StatusCode::OK);
        drop(inference);
    }
    backend.abort();
}

#[tokio::test]
async fn streamed_chat_publishes_complete_frames_and_appends_multilingual_content() {
    use axum::body::Bytes;
    use tokio_stream::{wrappers::ReceiverStream, StreamExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let (upstream_tx, upstream_rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(1);
    let upstream_rx = Arc::new(Mutex::new(Some(upstream_rx)));
    let upstream = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let upstream_rx = upstream_rx.clone();
            async move {
                let rx = upstream_rx.lock().await.take().unwrap();
                (
                    [("content-type", "text/event-stream")],
                    Body::from_stream(ReceiverStream::new(rx)),
                )
            }
        }),
    );
    let server = tokio::spawn(async move { axum::serve(listener, upstream).await.unwrap() });

    let studio = Arc::new(Studio::new(PathBuf::new(), 8080));
    let tracker = inference::Tracker::new("chat", "fixture");
    let initial_revision = {
        let mut doc = studio.document.write().await;
        doc.generating = true;
        doc.messages_mut().push(Message {
            role: "assistant".into(),
            content: String::new(),
            attachments: vec![],
            inference: Some(tracker.info.clone()),
        });
        doc.messages_revision
    };
    let guard = InferenceGuard::new(studio.clone()).await;
    let reply = dispatch_chat(
        studio.clone(),
        guard,
        tracker,
        port,
        "test".into(),
        json!({"stream":true}),
        false,
        false,
    )
    .await;
    assert_eq!(reply.status(), StatusCode::OK);
    let mut body = reply.into_body().into_data_stream();
    let first = "data: {\"choices\":[{\"delta\":{\"content\":\"答え\"}}]}\n\n";
    let split = first.find("答").unwrap() + 1;
    let chunks: [(&[u8], &str, bool); 4] = [
        (b": keep-alive\n\n", "", false),
        (&first.as_bytes()[..split], "", false),
        (&first.as_bytes()[split..], "答え", true),
        (
            "data: {\"choices\":[{\"delta\":{\"content\":\" / 回答 / answer\"},\"finish_reason\":\"stop\"}]}\r\r".as_bytes(),
            "答え / 回答 / answer",
            true,
        ),
    ];
    let mut revision = initial_revision;
    for (chunk, expected, changed) in chunks {
        upstream_tx.send(Ok(Bytes::copy_from_slice(chunk))).await.unwrap();
        let forwarded = tokio::time::timeout(Duration::from_secs(3), body.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(forwarded.as_ref(), chunk);
        let doc = studio.document.read().await;
        assert_eq!(doc.messages[0].content, expected);
        assert_eq!(doc.messages_revision != revision, changed);
        revision = doc.messages_revision;
    }
    drop(upstream_tx);
    assert!(tokio::time::timeout(Duration::from_secs(3), body.next())
        .await
        .unwrap()
        .is_none());
    let doc = studio.document.read().await;
    assert!(!doc.generating);
    assert_eq!(doc.messages[0].content, "答え / 回答 / answer");
    assert_eq!(doc.messages[0].inference.as_ref().unwrap().metrics.status, "completed");
    server.abort();
}

#[tokio::test]
async fn chat_transport_failure_after_finish_reason_keeps_only_complete_frames() {
    use axum::body::Bytes;
    use tokio_stream::{wrappers::ReceiverStream, StreamExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let (send_chunk, receiver) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(1);
    let receiver = Arc::new(Mutex::new(Some(receiver)));
    let backend = Router::new().route("/v1/chat/completions", post(move || {
        let receiver = receiver.clone();
        async move {
            ([ ("content-type", "text/event-stream") ], Body::from_stream(ReceiverStream::new(receiver.lock().await.take().unwrap())))
        }
    }));
    let backend = tokio::spawn(async move { axum::serve(listener, backend).await.unwrap() });
    let studio = Arc::new(Studio::new(PathBuf::new(), 8080));
    {
        let mut document = studio.document.write().await;
        document.generating = true;
        document.messages_mut().push(Message { role: "assistant".into(), ..Message::default() });
    }
    let guard = InferenceGuard::new(studio.clone()).await;
    let tracker = inference::Tracker::new("chat", "fixture");
    let reply = dispatch_chat(studio.clone(), guard, tracker, port, "fixture".into(), json!({}), false, false).await;
    let mut stream = reply.into_body().into_data_stream();
    let bytes = Bytes::from_static(concat!(
        "data: {\"choices\":[{\"delta\":{\"content\":\"42\"},\"finish_reason\":\"stop\"}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"content\":\" unseen\"}}]}\n",
    ).as_bytes());
    send_chunk.send(Ok(bytes.clone())).await.unwrap();
    assert_eq!(stream.next().await.unwrap().unwrap(), bytes);
    send_chunk.send(Err(std::io::Error::other("connection lost"))).await.unwrap();
    assert!(stream.next().await.unwrap().is_err());
    tokio::time::timeout(Duration::from_secs(2), async {
        while studio.active_requests.load(Ordering::SeqCst) != 0 {
            tokio::task::yield_now().await;
        }
    }).await.unwrap();
    let document = studio.document.read().await;
    assert!(!document.generating);
    let saved = document.messages.last().unwrap();
    assert_eq!(saved.inference.as_ref().unwrap().metrics.status, "error");
    assert_eq!(saved.content, "42");
    assert_eq!(studio.requests.lock().await.back().unwrap().status, "error");
    backend.abort();
}

#[tokio::test]
async fn cancelled_chat_before_headers_releases_strata() {
    check_cancelled_chat_before_headers(engine::Engine::Strata).await;
}

#[tokio::test]
async fn cancelled_chat_before_headers_releases_managed_mlx() {
    check_cancelled_chat_before_headers(engine::Engine::VllmApple).await;
}

async fn check_cancelled_chat_before_headers(engine: engine::Engine) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let started = Arc::new(tokio::sync::Notify::new());
    let disconnected = Arc::new(tokio::sync::Notify::new());
    let backend = tokio::spawn({
        let started = started.clone();
        let disconnected = disconnected.clone();
        async move {
            use tokio::io::{AsyncBufReadExt, AsyncReadExt, BufReader};
            let (connection, _) = listener.accept().await.unwrap();
            let mut connection = BufReader::new(connection);
            let mut request = String::new();
            while !request.ends_with("\r\n\r\n") {
                assert_ne!(connection.read_line(&mut request).await.unwrap(), 0);
            }
            assert!(request.starts_with("POST /v1/chat/completions "));
            let size = request
                .lines()
                .find_map(|line| line.strip_prefix("content-length: "))
                .unwrap()
                .parse::<usize>()
                .unwrap();
            connection.read_exact(&mut vec![0; size]).await.unwrap();
            started.notify_one();
            // Wait for Studio to close this connection without sending headers.
            assert_eq!(connection.read(&mut [0]).await.unwrap(), 0);
            disconnected.notify_one();
            let app = axum::Router::new().route(
                "/v1/chat/completions",
                axum::routing::post(|Json(body): Json<Value>| async move {
                    assert_eq!(body["messages"], json!([{"role":"user","content":"second"}]));
                    "data: {\"choices\":[{\"delta\":{\"content\":\"42\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"
                }),
            );
            axum::serve(listener, app).await.unwrap();
        }
    });
    let storage = std::env::temp_dir().join(format!("chat-cancel-{}.json", uuid::Uuid::new_v4()));
    let studio = Arc::new(Studio::new(PathBuf::new(), 8080).with_storage(storage.clone()));
    studio.settings.write().await.engine = engine;
    {
        let mut process = studio.process.lock().await;
        process.port = port;
        process.child = Some(
            Command::new("/bin/sleep")
                .arg("15")
                .kill_on_drop(true)
                .spawn()
                .unwrap(),
        );
    }
    let gateway = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/studio/chat", gateway.local_addr().unwrap());
    let app = router(studio.clone());
    let gateway = tokio::spawn(async move { axum::serve(gateway, app).await.unwrap() });
    let client = reqwest::Client::new();
    let request = |conversation: String, content: &'static str| {
        client
            .post(&url)
            .header("x-studio-token", &studio.token)
            .json(&json!({
                "conversationId": conversation, "messages": [{"role":"user","content":content}]
            }))
    };
    let original = studio.document.read().await.conversations.active_id.clone();
    let first = tokio::spawn(request(original.clone(), "first").send());
    tokio::time::timeout(Duration::from_secs(3), started.notified())
        .await
        .unwrap();
    assert!(studio.document.read().await.generating);
    first.abort();
    assert!(first.await.unwrap_err().is_cancelled());
    tokio::time::timeout(Duration::from_secs(3), disconnected.notified())
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(3), async {
        while studio.active_requests.load(Ordering::SeqCst) != 0
            || studio.document.read().await.generating
        {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(
        studio.requests.lock().await.back().unwrap().status,
        "cancelled"
    );
    let saved: Value = serde_json::from_slice(&tokio::fs::read(&storage).await.unwrap()).unwrap();
    assert_eq!(saved["document"]["generating"], false);
    assert_eq!(saved["document"]["messages"][0]["content"], "first");
    assert_eq!(
        saved["document"]["messages"][1]["inference"]["metrics"]["status"],
        "cancelled"
    );
    let next = {
        let mut doc = studio.document.write().await;
        assert_eq!(doc.messages[0].content, "first");
        assert_eq!(
            doc.messages[1].inference.as_ref().unwrap().metrics.status,
            "cancelled"
        );
        assert!(doc.messages[1].content.is_empty());
        conversations::change(&mut doc, "newConversation", "").unwrap();
        doc.conversations.active_id.clone()
    };
    assert_ne!(next, original);
    let reply = request(next, "second")
        .timeout(Duration::from_secs(3))
        .send()
        .await
        .unwrap();
    assert_eq!(reply.status(), StatusCode::OK);
    assert!(reply.text().await.unwrap().contains("\"42\""));
    let doc = studio.document.read().await;
    assert!(!doc.generating);
    assert_eq!(doc.messages[1].content, "42");
    tokio::fs::remove_file(storage).await.unwrap();
    gateway.abort();
    backend.abort();
}

#[tokio::test]
async fn cancelled_omni_chat_holds_engine_until_native_stream_finishes() {
    check_cancelled_omni_chat(false, false, false).await;
}

#[tokio::test]
async fn cancelled_omni_chat_with_broken_stream_waits_for_idle_slot() {
    check_cancelled_omni_chat(true, false, false).await;
}

#[tokio::test]
async fn cancelled_omni_chat_discards_first_late_content_and_closes_native_stream() {
    check_cancelled_omni_chat(false, true, false).await;
}

#[tokio::test]
async fn cancelled_omni_chat_releases_a_stalled_body_after_engine_stop() {
    check_cancelled_omni_chat(false, false, true).await;
}

#[tokio::test]
async fn managed_mlx_retries_only_explicit_pre_generation_busy() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let attempts = Arc::new(AtomicUsize::new(0));
    let native_attempts = attempts.clone();
    let upstream = axum::Router::new().route(
        "/v1/chat/completions",
        axum::routing::post(move || {
            let attempt = native_attempts.fetch_add(1, Ordering::SeqCst);
            async move {
                let code = match attempt {
                    0 => "server_busy",
                    1 => "engine_busy",
                    _ => "backend_unavailable",
                };
                (
                    StatusCode::SERVICE_UNAVAILABLE,
                    Json(json!({"error": {"code": code}})),
                )
            }
        }),
    );
    let server = tokio::spawn(async move { axum::serve(listener, upstream).await.unwrap() });
    let studio = Arc::new(Studio::new(PathBuf::new(), 8080));
    let inference = InferenceGuard::new(studio.clone()).await;
    let mut tracker = inference::Tracker::new("chat", "test");
    tracker.begin_gateway(std::time::Instant::now());
    let reply = dispatch_chat(
        studio,
        inference,
        tracker,
        port,
        "test".into(),
        json!({}),
        false,
        true,
    )
    .await;
    assert_eq!(attempts.load(Ordering::SeqCst), 3);
    assert_eq!(reply.status(), StatusCode::SERVICE_UNAVAILABLE);
    let bytes = axum::body::to_bytes(reply.into_body(), 1024).await.unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&bytes).unwrap()["error"]["code"],
        "backend_unavailable"
    );
    server.abort();
}

#[tokio::test]
async fn stalled_or_oversized_engine_rejections_release_chat_without_retrying() {
    use axum::body::Bytes;
    use tokio_stream::{once, StreamExt};

    for (status, mlx, language, expected) in [
        (StatusCode::SERVICE_UNAVAILABLE, true, "en", "incomplete or oversized"),
        (StatusCode::BAD_REQUEST, false, "ja", "サイズの上限"),
        (StatusCode::BAD_REQUEST, false, "zh", "大小限制"),
    ] {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let dispatched = Arc::new(AtomicUsize::new(0));
        let backend = Router::new().route(
            "/v1/chat/completions",
            post({
                let dispatched = dispatched.clone();
                move || async move {
                    dispatched.fetch_add(1, Ordering::SeqCst);
                    let bytes = if mlx {
                        Bytes::from_static(br#"{"error":{"code":"server_busy"}}"#)
                    } else {
                        Bytes::from(vec![b'x'; 65_537])
                    };
                    // The peer sends data and then stalls without completing the HTTP body.
                    let stream =
                        once(Ok::<_, std::io::Error>(bytes)).chain(futures_util::stream::pending());
                    (status, Body::from_stream(stream))
                }
            }),
        );
        let backend = tokio::spawn(async move { axum::serve(listener, backend).await.unwrap() });

        let studio = Arc::new(Studio::new(PathBuf::new(), 8080));
        studio.settings.write().await.language = language.into();
        let mut tracker = inference::Tracker::new("chat", "fixture");
        tracker.begin_gateway(std::time::Instant::now());
        {
            let mut doc = studio.document.write().await;
            doc.generating = true;
            doc.messages_mut().push(Message {
                role: "assistant".into(),
                content: String::new(),
                attachments: vec![],
                inference: Some(tracker.info.clone()),
            });
        }
        let guard = InferenceGuard::new(studio.clone()).await;
        let response = tokio::time::timeout(
            Duration::from_secs(3),
            dispatch_chat(
                studio.clone(),
                guard,
                tracker,
                port,
                "fixture".into(),
                json!({}),
                false,
                mlx,
            ),
        )
        .await
        .unwrap();
        assert_eq!(response.status(), status);
        let bytes = axum::body::to_bytes(response.into_body(), 1024)
            .await
            .unwrap();
        assert!(
            serde_json::from_slice::<Value>(&bytes).unwrap()["error"]["message"]
                .as_str()
                .unwrap()
                .contains(expected)
        );
        assert_eq!(dispatched.load(Ordering::SeqCst), 1);
        assert_eq!(studio.active_requests.load(Ordering::SeqCst), 0);
        let doc = studio.document.read().await;
        assert!(!doc.generating);
        assert_eq!(
            doc.messages[0].inference.as_ref().unwrap().metrics.status,
            "error"
        );
        backend.abort();
    }
}

async fn check_cancelled_omni_chat(break_stream: bool, late_content: bool, stop_engine: bool) {
    let storage =
        std::env::temp_dir().join(format!("omni-chat-cancel-{}.json", uuid::Uuid::new_v4()));
    let studio = Arc::new(Studio::new(PathBuf::new(), 8080).with_storage(storage.clone()));
    studio.settings.write().await.engine = engine::Engine::Lfm3Omni;
    let mut tracker = inference::Tracker::new("chat", "test");
    tracker.begin_gateway(std::time::Instant::now());
    let original = {
        let mut doc = studio.document.write().await;
        doc.generating = true;
        doc.messages_mut().push(Message {
            role: "assistant".into(),
            content: String::new(),
            attachments: vec![],
            inference: Some(tracker.info.clone()),
        });
        doc.conversations.active_id.clone()
    };
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let (upstream_tx, upstream_rx) =
        tokio::sync::mpsc::channel::<Result<axum::body::Bytes, std::io::Error>>(2);
    upstream_tx
        .send(Ok(axum::body::Bytes::from_static(b": ready\n\n")))
        .await
        .unwrap();
    let upstream_rx = Arc::new(Mutex::new(Some(upstream_rx)));
    let idle = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let probes = Arc::new(AtomicUsize::new(0));
    let probe_idle = idle.clone();
    let probe_count = probes.clone();
    let upstream = axum::Router::new()
        .route(
            "/v1/chat/completions",
            axum::routing::post(move || {
                let upstream_rx = upstream_rx.clone();
                async move {
                    let rx = upstream_rx.lock().await.take().unwrap();
                    Body::from_stream(tokio_stream::wrappers::ReceiverStream::new(rx))
                }
            }),
        )
        .route(
            "/slots",
            axum::routing::get(move || {
                let idle = probe_idle.clone();
                let count = probe_count.clone();
                async move {
                    count.fetch_add(1, Ordering::SeqCst);
                    Json(json!([{"id": 0, "is_processing": !idle.load(Ordering::SeqCst)}]))
                }
            }),
        );
    {
        let mut process = studio.process.lock().await;
        process.key = "test".into();
        process.port = port;
        let mut command = Command::new("/bin/sleep");
        command.arg("15").kill_on_drop(true);
        #[cfg(unix)]
        command.process_group(0);
        let child = command.spawn().unwrap();
        process.group = child.id();
        process.child = Some(child);
    }
    let server = tokio::spawn(async move { axum::serve(listener, upstream).await.unwrap() });
    let inference = InferenceGuard::new(studio.clone()).await;
    let reply = dispatch_chat(
        studio.clone(),
        inference,
        tracker,
        port,
        "test".into(),
        json!({}),
        true,
        false,
    )
    .await;
    assert_eq!(reply.status(), StatusCode::OK);
    drop(reply);
    // The same native connection remains open after the downstream body is dropped.
    upstream_tx
        .send(Ok(axum::body::Bytes::from_static(b": native tail\n\n")))
        .await
        .unwrap();
    let wait_until_released = || async {
        while studio.active_requests.load(Ordering::SeqCst) != 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    assert!(
        tokio::time::timeout(Duration::from_millis(50), wait_until_released())
            .await
            .is_err()
    );
    tokio::time::timeout(Duration::from_secs(3), async {
        while !storage.is_file() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(studio.active_requests.load(Ordering::SeqCst), 1);
    let recovering = studio.snapshot().await;
    assert_eq!(recovering["omniBusy"], true);
    assert_eq!(recovering["document"]["generating"], false);
    let saved: Value = serde_json::from_slice(&tokio::fs::read(&storage).await.unwrap()).unwrap();
    assert_eq!(saved["document"]["generating"], false);
    assert_eq!(
        saved["document"]["messages"][0]["inference"]["metrics"]["status"],
        "cancelled"
    );
    let next = {
        let mut doc = studio.document.write().await;
        conversations::change(&mut doc, "newConversation", "").unwrap();
        doc.conversations.active_id.clone()
    };
    assert_ne!(next, original);
    if break_stream {
        upstream_tx
            .send(Err(std::io::Error::other("broken upstream")))
            .await
            .unwrap();
    }
    if late_content {
        upstream_tx
            .send(Ok(axum::body::Bytes::from_static(
                b"data: {\"choices\":[{\"delta\":{\"content\":\"discarded\"}}]}\n\n",
            )))
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(3), upstream_tx.closed())
            .await
            .unwrap();
    }
    if stop_engine {
        assert!(!upstream_tx.is_closed());
        tokio::time::timeout(Duration::from_secs(3), studio.stop())
            .await
            .unwrap()
            .unwrap();
        tokio::time::timeout(Duration::from_secs(3), upstream_tx.closed())
            .await
            .unwrap();
        assert_eq!(probes.load(Ordering::SeqCst), 0);
    }
    drop(upstream_tx);
    if break_stream || late_content {
        tokio::time::timeout(Duration::from_secs(3), async {
            while probes.load(Ordering::SeqCst) == 0 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
        assert_eq!(studio.active_requests.load(Ordering::SeqCst), 1);
        idle.store(true, Ordering::SeqCst);
    }
    tokio::time::timeout(Duration::from_secs(3), wait_until_released())
        .await
        .unwrap();
    assert_eq!(studio.snapshot().await["omniBusy"], false);
    {
        let mut doc = studio.document.write().await;
        assert!(!doc.generating);
        assert_eq!(doc.conversations.active_id, next);
        assert!(doc.messages.is_empty());
        conversations::change(&mut doc, "switchConversation", &original).unwrap();
        assert!(doc.messages[0].content.is_empty());
        assert_eq!(
            doc.messages[0].inference.as_ref().unwrap().metrics.status,
            "cancelled"
        );
    }
    assert_eq!(
        studio.requests.lock().await.back().unwrap().status,
        "cancelled"
    );
    tokio::fs::remove_file(storage).await.unwrap();
    server.abort();
}

#[cfg(target_os = "macos")]
#[tokio::test]
async fn failed_omni_ssd_slot_setup_persists_the_error_without_releasing_the_slot() {
    use std::os::unix::fs::DirBuilderExt;

    let root = std::env::temp_dir().join(format!("omni-ssd-error-{}", uuid::Uuid::new_v4()));
    std::fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .unwrap();
    let storage = root.join("state.json");
    let studio = Arc::new(Studio::new(PathBuf::new(), 8080).with_storage(storage.clone()));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let backend = Router::new()
        .route(
            "/slots/0",
            post(|| async { StatusCode::INTERNAL_SERVER_ERROR }),
        )
        .route(
            "/slots",
            get(|| async { Json(json!([{"id":0,"is_processing":false}])) }),
        );
    let backend = tokio::spawn(async move { axum::serve(listener, backend).await.unwrap() });
    let key = "omni-ssd-fixture";
    let tracker = inference::Tracker::new("chat", "fixture");
    let conversation = {
        let mut doc = studio.document.write().await;
        doc.generating = true;
        doc.messages_mut().push(Message {
            role: "assistant".into(),
            content: String::new(),
            attachments: vec![],
            inference: Some(tracker.info.clone()),
        });
        doc.conversations.active_id.clone()
    };
    {
        let mut process = studio.process.lock().await;
        let mut command = Command::new("/bin/sleep");
        let cache = omni_ssd::Cache::configure(&mut command, &root, key).unwrap();
        process.omni_ssd = Some(Arc::new(cache));
        process.port = port;
        process.key = key.into();
        process.child = Some(
            Command::new("/bin/sleep")
                .arg("15")
                .kill_on_drop(true)
                .spawn()
                .unwrap(),
        );
    }
    let guard = InferenceGuard::new(studio.clone()).await;
    let response = tokio::time::timeout(
        Duration::from_secs(3),
        dispatch_chat(
            studio.clone(),
            guard,
            tracker,
            port,
            key.into(),
            json!({"_ssdConversation":conversation,"messages":[{"role":"user","content":"test"}]}),
            true,
            false,
        ),
    )
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    let saved: Value = serde_json::from_slice(&tokio::fs::read(&storage).await.unwrap()).unwrap();
    assert_eq!(saved["document"]["generating"], false);
    assert_eq!(
        saved["document"]["messages"][0]["inference"]["metrics"]["status"],
        "error"
    );
    assert!(!studio.document.read().await.generating);
    assert_eq!(studio.requests.lock().await.back().unwrap().status, "error");
    assert_eq!(studio.active_requests.load(Ordering::SeqCst), 1);
    {
        let mut process = studio.process.lock().await;
        process.child.take();
        process.omni_ssd.take();
    }
    tokio::time::timeout(Duration::from_secs(3), async {
        while studio.active_requests.load(Ordering::SeqCst) != 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    backend.abort();
    tokio::fs::remove_dir_all(root).await.unwrap();
}

#[tokio::test]
async fn cancelling_omni_before_headers_saves_the_turn_while_keeping_the_native_slot() {
    check_cancelling_omni_before_headers(false).await;
}

#[tokio::test]
async fn cancelling_omni_before_headers_releases_the_slot_after_engine_stop() {
    check_cancelling_omni_before_headers(true).await;
}

async fn check_cancelling_omni_before_headers(stop_engine: bool) {
    use axum::body::Bytes;
    use tokio::sync::Notify;
    use tokio_stream::{once, StreamExt};

    let storage = std::env::temp_dir().join(format!("omni-queued-{}.json", uuid::Uuid::new_v4()));
    let studio = Arc::new(Studio::new(PathBuf::new(), 8080).with_storage(storage.clone()));
    {
        let mut settings = studio.settings.write().await;
        settings.engine = engine::Engine::Lfm3Omni;
        settings.omni.context = 4096;
    }
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let submitted = Arc::new(Notify::new());
    let release_headers = Arc::new(Notify::new());
    let probes = Arc::new(AtomicUsize::new(0));
    let calls = Arc::new(AtomicUsize::new(0));
    let busy = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let native = Router::new()
        .route("/v1/chat/completions/input_tokens", post(|| async { Json(json!({"input_tokens":20})) }))
        .route("/v1/chat/completions", post({
            let (submitted, release_headers, calls) = (submitted.clone(), release_headers.clone(), calls.clone());
            move || async move {
                if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                    submitted.notify_one();
                    release_headers.notified().await;
                    let frame = Bytes::from_static(b"data: {\"choices\":[{\"delta\":{\"content\":\"discarded\"}}]}\n\n");
                    let stream = once(Ok::<_, std::io::Error>(frame)).chain(futures_util::stream::pending());
                    Body::from_stream(stream)
                } else {
                    Body::from("data: {\"choices\":[{\"delta\":{\"content\":\"42\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
                }
            }
        }))
        .route("/slots", get({
            let (busy, probes) = (busy.clone(), probes.clone());
            move || async move {
                let busy = busy.load(Ordering::SeqCst);
                probes.fetch_add(1, Ordering::SeqCst);
                Json(json!([{"id":0,"is_processing":busy}]))
            }
        }));
    let native = tokio::spawn(async move { axum::serve(listener, native).await.unwrap() });
    {
        let mut process = studio.process.lock().await;
        process.port = port;
        process.key = "omni-fixture".into();
        let mut command = Command::new("/bin/sleep");
        command.arg("15").kill_on_drop(true);
        #[cfg(unix)]
        command.process_group(0);
        let child = command.spawn().unwrap();
        process.group = child.id();
        process.child = Some(child);
    }
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let gateway = router(studio.clone());
    let gateway = tokio::spawn(async move { axum::serve(listener, gateway).await.unwrap() });
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(3))
        .build()
        .unwrap();
    let send = |conversation: &str, text: &str| {
        client.post(format!("{origin}/studio/chat"))
            .header("x-studio-token", &studio.token)
            .json(&json!({"conversationId":conversation,"messages":[{"role":"user","content":text}],"max_tokens":8}))
            .send()
    };
    let original = studio.document.read().await.conversations.active_id.clone();
    let first = tokio::spawn(send(&original, "First"));
    tokio::time::timeout(Duration::from_secs(3), submitted.notified())
        .await
        .unwrap();
    first.abort();
    assert!(first.await.unwrap_err().is_cancelled());
    tokio::time::timeout(Duration::from_secs(3), async {
        while !storage.is_file() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    let saved: Value = serde_json::from_slice(&tokio::fs::read(&storage).await.unwrap()).unwrap();
    assert_eq!(saved["document"]["generating"], false);
    assert_eq!(
        saved["document"]["messages"][1]["inference"]["metrics"]["status"],
        "cancelled"
    );
    assert_eq!(studio.active_requests.load(Ordering::SeqCst), 1);
    let next = {
        let mut doc = studio.document.write().await;
        conversations::change(&mut doc, "newConversation", "").unwrap();
        doc.conversations.active_id.clone()
    };
    let rejected = send(&next, "Second").await.unwrap();
    assert_eq!(rejected.status(), StatusCode::CONFLICT);
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    if stop_engine {
        tokio::time::timeout(Duration::from_secs(3), studio.stop())
            .await
            .unwrap()
            .unwrap();
        tokio::time::timeout(Duration::from_secs(3), async {
            while studio.active_requests.load(Ordering::SeqCst) != 0 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
        // The mock HTTP service remains blocked before headers even after the worker exits.
        assert_eq!(probes.load(Ordering::SeqCst), 0);
        let offline = send(&next, "Second").await.unwrap();
        assert_eq!(offline.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        gateway.abort();
        native.abort();
        tokio::fs::remove_file(storage).await.unwrap();
        return;
    }

    release_headers.notify_one();
    tokio::time::timeout(Duration::from_secs(3), async {
        while probes.load(Ordering::SeqCst) == 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(studio.active_requests.load(Ordering::SeqCst), 1);
        busy.store(false, Ordering::SeqCst);
        while studio.active_requests.load(Ordering::SeqCst) != 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    let response = send(&next, "Second").await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert!(response.text().await.unwrap().contains("\"42\""));
    {
        let mut doc = studio.document.write().await;
        assert_eq!(doc.messages[1].content, "42");
        conversations::change(&mut doc, "switchConversation", &original).unwrap();
        assert_eq!(doc.messages[0].content, "First");
        assert!(doc.messages[1].content.is_empty());
        assert_eq!(
            doc.messages[1].inference.as_ref().unwrap().metrics.status,
            "cancelled"
        );
    }
    gateway.abort();
    native.abort();
    tokio::fs::remove_file(storage).await.unwrap();
}

#[tokio::test]
async fn interrupted_omni_dispatch_before_headers_keeps_queued_slot_owned() {
    use tokio::io::{AsyncBufReadExt, BufReader};
    let studio = Arc::new(Studio::new(PathBuf::new(), 8080));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let (observed_tx, mut observed_rx) = tokio::sync::mpsc::unbounded_channel();
    let busy = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let native_busy = busy.clone();
    let server = tokio::spawn(async move {
        let (connection, _) = listener.accept().await.unwrap();
        let mut connection = BufReader::new(connection);
        let mut first_line = String::new();
        connection.read_line(&mut first_line).await.unwrap();
        assert!(first_line.starts_with("POST /v1/chat/completions "));
        drop(connection);
        let slots = axum::Router::new().route(
            "/slots",
            axum::routing::get(move || {
                let observed = native_busy.load(Ordering::SeqCst);
                observed_tx.send(observed).unwrap();
                async move { Json(json!([{"id":0,"is_processing":observed}])) }
            }),
        );
        axum::serve(listener, slots).await.unwrap();
    });
    {
        let mut process = studio.process.lock().await;
        process.port = port;
        process.key = "test".into();
        process.child = Some(
            Command::new("/bin/sleep")
                .arg("15")
                .kill_on_drop(true)
                .spawn()
                .unwrap(),
        );
    }
    let guard = InferenceGuard::new(studio.clone()).await;
    let tracker = inference::Tracker::new("chat", "test");
    let response = dispatch_chat(
        studio.clone(),
        guard,
        tracker,
        port,
        "test".into(),
        json!({}),
        true,
        false,
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    tokio::time::timeout(Duration::from_secs(5), async {
        // Two idle polls show the first observation was consumed without releasing.
        for _ in 0..2 {
            assert_eq!(observed_rx.recv().await, Some(false));
        }
        assert_eq!(studio.active_requests.load(Ordering::SeqCst), 1);
        busy.store(true, Ordering::SeqCst);
        while observed_rx.recv().await == Some(false) {}
        assert_eq!(studio.active_requests.load(Ordering::SeqCst), 1);
        busy.store(false, Ordering::SeqCst);
        while studio.active_requests.load(Ordering::SeqCst) != 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    server.abort();
}

#[tokio::test]
async fn request_log_is_bounded_and_contains_no_response_text() {
    let s = Studio::new(PathBuf::new(), 8080);
    for i in 0..101 {
        let mut t = inference::Tracker::new("api", "test");
        t.info.metrics.id = i.to_string();
        s.record_request(t.info.metrics).await;
    }
    let log = s.requests.lock().await;
    assert_eq!(log.len(), 100);
    assert_eq!(log.front().unwrap().id, "1");
    assert_eq!(log.back().unwrap().id, "100");
    let v = serde_json::to_value(log.back()).unwrap();
    assert!(v.get("reasoning").is_none());
}
#[tokio::test]
async fn appearance_changes_do_not_touch_engine_or_generation() {
    let s = Arc::new(Studio::new(PathBuf::new(), 8080));
    s.document.write().await.generating = true;
    let before = s.settings.read().await.metal_memory.clone();
    let mut h = HeaderMap::new();
    h.insert("x-studio-token", s.token.parse().unwrap());
    let r = action(
        State(s.clone()),
        h.clone(),
        Json(json!({"action":"appearance","theme":"light","chatFontSize":24})),
    )
    .await;
    assert_eq!(r.status(), StatusCode::OK);
    assert!(s.document.read().await.generating);
    assert_eq!(s.settings.read().await.metal_memory, before);
    assert_eq!(s.settings.read().await.chat_font_size, 24);
    let r = action(
        State(s.clone()),
        h,
        Json(json!({"action":"appearance","theme":"invalid","chatFontSize":12})),
    )
    .await;
    assert_eq!(r.status(), StatusCode::BAD_REQUEST);
    assert_eq!(s.settings.read().await.chat_font_size, 24);
}
#[test]
fn appearance_defaults_migrate_and_validate() {
    let mut legacy = serde_json::to_value(Settings::default()).unwrap();
    legacy.as_object_mut().unwrap().remove("chatFontSize");
    legacy.as_object_mut().unwrap().remove("theme");
    let restored: Settings = serde_json::from_value(legacy).unwrap();
    assert_eq!(restored.chat_font_size, 13);
    assert_eq!(restored.theme, "dark");
    assert!(valid_appearance(12, "light"));
    assert!(valid_appearance(32, "dark"));
    assert!(!valid_appearance(11, "light"));
    assert!(!valid_appearance(33, "dark"));
    assert!(!valid_appearance(16, "invalid"));
}
#[tokio::test]
async fn memory_restart_checks_before_stopping_or_saving() {
    let s = Studio::new(PathBuf::new(), 8080);
    let before = s.settings.read().await.metal_memory.clone();
    let mut changed = before.clone();
    changed.context = 0;
    assert!(s
        .apply_memory_restart(changed)
        .await
        .unwrap_err()
        .contains("Invalid"));
    s.document.write().await.generating = true;
    let mut changed = before.clone();
    changed.automatic = false;
    changed.context = 4096;
    assert!(s
        .apply_memory_restart(changed)
        .await
        .unwrap_err()
        .contains("reply"));
    assert_eq!(s.settings.read().await.metal_memory, before);
}
#[tokio::test]
async fn failed_memory_restart_keeps_saved_values_and_reports_failure() {
    let path = std::env::temp_dir().join(format!("restart-{}.json", uuid::Uuid::new_v4()));
    let s = Studio::new(PathBuf::new(), 8080).with_storage(path.clone());
    let memory = metal_policy::MemorySettings {
        automatic: false,
        context: 4096,
        ..Default::default()
    };
    let error = s.apply_memory_restart(memory.clone()).await.unwrap_err();
    assert!(error.contains("saved") && error.contains("restart failed"));
    assert_eq!(
        Studio::new(PathBuf::new(), 8080)
            .with_storage(path.clone())
            .settings
            .read()
            .await
            .metal_memory,
        memory
    );
    std::fs::remove_file(path).unwrap();
}
#[tokio::test]
async fn refuses_missing_model_config() {
    let s = Studio::new(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../Strata-apple"),
        8080,
    );
    s.settings.write().await.config.clear();
    assert!(s.start().await.unwrap_err().contains("config"));
}
#[tokio::test]
async fn docking_actions_preserve_messages_and_guard_native_group_membership() {
    let studio = Arc::new(Studio::new(PathBuf::new(), 8081));
    let mut headers = HeaderMap::new();
    headers.insert("x-studio-token", studio.token.parse().unwrap());
    studio.document.write().await.messages.push(Message {
        attachments: Vec::new(),
        role: "user".into(),
        content: "keep".into(),
        inference: None,
    });
    let apply = |value| action(State(studio.clone()), headers.clone(), Json(value));
    assert_eq!(
        apply(
            json!({"action":"dockWorkspaceTab","tab":"logs","target":"chat","placement":"right"})
        )
        .await
        .status(),
        StatusCode::OK
    );
    assert_eq!(studio.document.read().await.layout.groups().len(), 2);
    studio
        .document
        .write()
        .await
        .detached
        .push("group-logs".into());
    for value in [
        json!({"action":"resetWorkspace"}),
        json!({"action":"dockWorkspaceTab","tab":"logs","target":"chat","placement":"center"}),
    ] {
        assert_eq!(apply(value).await.status(), StatusCode::BAD_REQUEST);
    }
    assert_eq!(
        apply(json!({"action":"resizeWorkspace","ratio":61}))
            .await
            .status(),
        StatusCode::OK
    );
    assert_eq!(
        apply(json!({"action":"workspaceTab","tab":"logs"}))
            .await
            .status(),
        StatusCode::OK
    );
    studio.document.write().await.detached.clear();
    assert_eq!(
        apply(
            json!({"action":"dockWorkspaceTab","tab":"logs","target":"chat","placement":"center"})
        )
        .await
        .status(),
        StatusCode::OK
    );
    assert_eq!(
        apply(json!({"action":"resizeWorkspace","ratio":999}))
            .await
            .status(),
        StatusCode::BAD_REQUEST
    );
    let d = studio.document.read().await;
    assert_eq!(d.messages.len(), 1);
    assert_eq!(d.messages[0].content, "keep");
    assert!(d.layout.workspace_split.is_none());
    assert_eq!(d.layout.groups()[0].tabs, ["chat", "logs"]);
}
#[test]
fn authentication_requires_exact_token() {
    let s = Studio::new(PathBuf::new(), 8080);
    let mut h = HeaderMap::new();
    assert!(!authorized(&h, &s));
    h.insert("x-studio-token", s.token.parse().unwrap());
    assert!(authorized(&h, &s));
}
#[tokio::test]
async fn saves_document_and_restores_without_stale_windows_or_generation() {
    let path = std::env::temp_dir().join(format!("studio-{}.json", uuid::Uuid::new_v4()));
    let s = Studio::new(PathBuf::new(), 8080).with_storage(path.clone());
    {
        let mut d = s.document.write().await;
        d.messages.push(Message {
            attachments: Vec::new(),
            role: "user".into(),
            content: "保存する会話".into(),
            inference: Some(inference::Tracker::new("chat", "test").info),
        });
        d.detached.push("api".into());
        d.generating = true;
        d.layout.engine_width = 340;
        d.layout.workspace("logs", Some("chat")).unwrap();
        d.layout.workspace("logs", None).unwrap();
        d.layout.dock("logs", "chat", "left").unwrap();
        d.layout.resize_workspace(60).unwrap();
    }
    s.persist().await.unwrap();
    let restored = Studio::new(PathBuf::new(), 8080).with_storage(path.clone());
    let d = restored.document.read().await;
    assert_eq!(d.messages[0].content, "保存する会話");
    assert_eq!(
        d.messages[0].inference.as_ref().unwrap().metrics.status,
        "cancelled"
    );
    assert!(d.messages[0]
        .inference
        .as_ref()
        .unwrap()
        .metrics
        .elapsed_ms
        .is_none());
    assert!(d.detached.is_empty());
    assert!(!d.generating);
    assert_eq!(d.layout.engine_width, 340);
    assert_eq!(d.layout.workspace_order, ["logs", "chat"]);
    assert_eq!(d.layout.workspace_active, "logs");
    assert_eq!(d.layout.workspace_split.as_deref(), Some("horizontal"));
    assert_eq!(d.layout.workspace_ratio, 60);
    assert_ne!(s.token, restored.token);
    std::fs::remove_file(path).unwrap();
}

#[tokio::test]
async fn state_sampling_shares_frames_and_reuses_unchanged_messages() {
    let studio = Arc::new(Studio::new(PathBuf::new(), 8080));
    let mut first = studio.state_frames.subscribe();
    let mut second = studio.state_frames.subscribe();
    let sampler = tokio::spawn({
        let studio = studio.clone();
        async move { sample_state_frames(&studio).await }
    });
    tokio::time::timeout(Duration::from_secs(8), async {
        first.changed().await.unwrap();
        second.changed().await.unwrap();
        let initial = first.borrow_and_update().clone().unwrap();
        assert!(Arc::ptr_eq(
            &initial,
            second.borrow_and_update().as_ref().unwrap()
        ));

        first.changed().await.unwrap();
        let unchanged = first.borrow_and_update().clone().unwrap();
        assert_eq!(initial.revision, unchanged.revision);
        assert!(Arc::ptr_eq(&initial.messages, &unchanged.messages));

        studio.document.write().await.messages_mut().push(Message {
            role: "user".into(),
            content: "Updated".into(),
            ..Message::default()
        });
        first.changed().await.unwrap();
        let updated = first.borrow_and_update().clone().unwrap();
        assert_ne!(unchanged.revision, updated.revision);
        assert_eq!(updated.messages[0]["content"], "Updated");
        // The slower receiver can skip a sample and still read the latest history.
        assert!(Arc::ptr_eq(
            &updated,
            second.borrow_and_update().as_ref().unwrap()
        ));

        drop(first);
        drop(second);
        tokio::time::sleep(Duration::from_millis(1500)).await;
        assert!(studio.state_frames.borrow().is_none());
    })
    .await
    .unwrap();
    sampler.abort();
}
