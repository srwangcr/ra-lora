//! Servidor HTTP local de RA-LoRA (`ra-lora-app`).
//!
//! Uso:
//! ```text
//! ra-lora-app --addr 127.0.0.1:8787           # API local (sin motor conectado)
//! ra-lora-app --addr 127.0.0.1:8787 --demo    # datos SIMULADOS para probar la API
//! ```

use std::net::SocketAddr;

use clap::Parser;
use ra_lora_app::{router, AppState};
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(
    name = "ra-lora-app",
    version,
    about = "API local mínima de RA-LoRA: estado de VRAM, métricas de pérdida y documentos RAG"
)]
struct Args {
    /// Dirección de escucha (host:puerto)
    #[arg(long, default_value = "127.0.0.1:8787")]
    addr: SocketAddr,
    /// Sirve telemetría SIMULADA (marcada como "demo-simulado") sin motor GPU
    #[arg(long)]
    demo: bool,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt().with_env_filter(filter).init();

    let args = Args::parse();
    let state = if args.demo {
        AppState::demo()
    } else {
        AppState::offline()
    };
    let app = router(state);

    let listener = tokio::net::TcpListener::bind(args.addr).await?;
    let local = listener.local_addr()?;
    tracing::info!(
        addr = %local,
        mode = if args.demo { "demo (telemetría simulada)" } else { "offline (sin motor conectado)" },
        "ra-lora-app escuchando"
    );
    if !args.demo {
        tracing::warn!(
            "sin motor conectado: /api/vram devolverá ceros; usa --demo para datos simulados \
             o implementa TelemetryProvider para conectar el motor"
        );
    }

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        if let Err(e) = tokio::signal::ctrl_c().await {
            tracing::error!("no se pudo instalar el manejador de Ctrl+C: {e}");
        }
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                sig.recv().await;
            }
            Err(e) => {
                tracing::error!("no se pudo instalar SIGTERM: {e}");
                std::future::pending::<()>().await;
            }
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    tracing::info!("señal de apagado recibida; cerrando servidor");
}
