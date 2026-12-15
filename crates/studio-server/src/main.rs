use std::{path::PathBuf, sync::Arc};
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    if args.next().as_deref() == Some(std::ffi::OsStr::new("native-runtime")) {
        println!("{}", studio_core::native_runtime::command(args).map_err(std::io::Error::other)?);
        return Ok(());
    }
    let root = std::env::var_os("STRATA_ROOT")
        .map(PathBuf::from)
        .unwrap_or(std::env::current_dir()?.join("Strata-apple"));
    let port = std::env::var("STUDIO_PORT")
        .unwrap_or("8080".into())
        .parse()?;
    let storage = std::env::var_os("STUDIO_STATE_PATH")
        .map(PathBuf::from)
        .unwrap_or(std::env::current_dir()?.join(".studio-state.json"));
    let mut state = studio_core::Studio::new(root, port).with_storage(storage);
    if std::env::args()
        .skip(1)
        .any(|arg| arg == "--omni-realtime-qualification")
    {
        if port == 8080 || std::env::var_os("STUDIO_STATE_PATH").is_none() {
            return Err("Realtime qualification requires an isolated port and state file".into());
        }
        state = state.with_omni_realtime_qualification();
    }
    let state = Arc::new(state);
    let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, port)).await?;
    println!("Soliton: http://127.0.0.1:{port}");
    let cleanup = state.clone();
    axum_serve(listener, state, cleanup).await
}
async fn axum_serve(
    listener: tokio::net::TcpListener,
    state: Arc<studio_core::Studio>,
    cleanup: Arc<studio_core::Studio>,
) -> Result<(), Box<dyn std::error::Error>> {
    let signal_cleanup = cleanup.clone();
    studio_core::serve(listener, state, async move {
        let _ = tokio::signal::ctrl_c().await;
        let _ = signal_cleanup.shutdown().await;
    })
    .await?;
    cleanup.shutdown().await.map_err(std::io::Error::other)?;
    Ok(())
}
