//! `ra-lora` · binario headless de RA-LoRA.
//!
//! Subcomandos:
//! * `info`     — adaptadores Vulkan detectados y sus límites.
//! * `bench-h0` — Hito 0: N iteraciones de forward+backward LoRA (+ AdamW) en GPU.
//! * `train`    — MVP: `TinyModel` + LoRA sobre un dataset de texto (checkpoint + API).
//! * `infer`    — MVP: generación autoregresiva desde un checkpoint (con RAG opcional).

mod bench_h0;
mod data;
mod infer;
mod info;
mod train;

use clap::{Parser, Subcommand};

#[derive(Debug, Parser)]
#[command(
    name = "ra-lora",
    version,
    about = "RA-LoRA · motor de entrenamiento LoRA sobre wgpu/Vulkan (compute WGSL) para GPUs legacy",
    long_about = None
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Lista los adaptadores Vulkan detectados y sus límites
    Info(info::InfoArgs),
    /// Hito 0: ejecuta iteraciones de forward+backward LoRA en GPU, valida fugas y reporta métricas
    BenchH0(bench_h0::BenchH0Args),
    /// Entrena `TinyModel` con adaptadores LoRA: productor CPU (SPSC), loop GPU y checkpoint
    Train(train::TrainArgs),
    /// Genera texto desde un checkpoint (greedy o temperatura), con contexto RAG opcional
    Infer(infer::InferArgs),
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Info(args) => info::run(args),
        Command::BenchH0(args) => bench_h0::run(args),
        Command::Train(args) => train::run(args),
        Command::Infer(args) => infer::run(args),
    }
}
