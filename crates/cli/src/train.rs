//! `ra-lora train`: entrenamiento real de punta a punta de `TinyModel` con
//! adaptadores LoRA sobre Vulkan/WGSL.
//!
//! * Productor CPU en hilo aparte: ventanas causales desplazadas (`input` →
//!   `target`) empujadas a una `SpscQueue<Batch>` lock-free.
//! * Consumidor GPU (hilo principal): escribe ids/targets en buffers
//!   preasignados, ejecuta `forward + cross_entropy + backward + AdamW` y lee la
//!   pérdida con un staging persistente (`LossReader`). Cero buffers nuevos en
//!   el loop.
//! * Telemetría real (`AtomicTelemetry`) expuesta por la API local si se pasa
//!   `--api-port`; el servidor corre en su propio hilo y se apaga al terminar.

use std::io::Write;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use clap::Args;
use ra_lora_app::{spawn_server, ApiServer, AppState, AtomicTelemetry};
use ra_lora_engine::checkpoint::{
    load_checkpoint_with_config, read_checkpoint_header, save_checkpoint,
};
use ra_lora_engine::memory::{ArenaStats, VramArena};
use ra_lora_engine::optim::{AdamW, AdamWConfig};
use ra_lora_engine::tiny_model::{LossReader, TinyModel, TinyModelConfig};
use ra_lora_engine::{ContextOptions, GpuContext, VramBudget};
use ra_lora_rag::{MemoryIndex, SpscQueue};
use serde_json::json;

use crate::data::{
    build_dataset, build_dataset_with_vocab, load_rag_docs, next_batch, spawn_producer,
    steps_per_epoch, total_steps, Batch, Vocab,
};

#[derive(Debug, Clone, Args)]
pub struct TrainArgs {
    /// Archivo de texto de entrenamiento (UTF-8)
    #[arg(long)]
    pub data: PathBuf,
    /// Ruta del checkpoint de salida (pesos base + LoRA + estado AdamW)
    #[arg(long)]
    pub out: PathBuf,
    /// Épocas sobre el dataset (ignorado si --steps > 0)
    #[arg(long, default_value_t = 1)]
    pub epochs: usize,
    /// Pasos totales; si es > 0 manda sobre --epochs
    #[arg(long, default_value_t = 0)]
    pub steps: usize,
    /// Longitud de secuencia del modelo (2..=512)
    #[arg(long, default_value_t = 256)]
    pub seq_len: usize,
    /// Tamaño de vocabulario del modelo
    #[arg(long, default_value_t = 4096)]
    pub vocab_size: usize,
    /// Entrenar todos los pesos base + embeddings (full fine-tuning), no sólo LoRA
    #[arg(long, default_value_t = false)]
    pub full_ft: bool,
    /// Checkpoint base ya entrenado del que heredar pesos, arquitectura y vocabulario
    #[arg(long)]
    pub base_checkpoint: Option<PathBuf>,
    /// Learning rate de AdamW
    #[arg(long, default_value_t = 3e-3)]
    pub lr: f32,
    /// Tope duro de VRAM en MiB (por defecto 60% de la VRAM detectada)
    #[arg(long)]
    pub vram_mb: Option<u64>,
    /// Archivo o directorio de documentos a indexar en el RAG de la API
    #[arg(long)]
    pub rag_docs: Option<PathBuf>,
    /// Puerto local para la API de telemetría en vivo (127.0.0.1:PUERTO)
    #[arg(long)]
    pub api_port: Option<u16>,
    /// Cadencia de log (pasos)
    #[arg(long, default_value_t = 10)]
    pub log_every: usize,
    /// Semilla determinista de inicialización
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Índice de adaptador Vulkan (ver `ra-lora info`)
    #[arg(long)]
    pub adapter: Option<usize>,
    /// Permitir adaptador Vulkan de tipo CPU (p. ej. lavapipe)
    #[arg(long)]
    pub allow_cpu: bool,
}

struct TrainOutcome {
    first_loss: f32,
    last_loss: f32,
    compute_secs: f64,
    tokens_per_s: f64,
    stats_before: ArenaStats,
    stats_after: ArenaStats,
    steps_done: u64,
}

fn spawn_api(
    telemetry: Arc<AtomicTelemetry>,
    rag_index: MemoryIndex,
    port: u16,
) -> Result<ApiServer> {
    let state = if rag_index.len() > 0 {
        AppState::with_index(telemetry, rag_index)
    } else {
        AppState::new(telemetry)
    };
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let server = spawn_server(state, addr)
        .with_context(|| format!("no se pudo levantar la API en {addr}"))?;
    Ok(server)
}

fn publish_vram(telemetry: &AtomicTelemetry, stats: &ArenaStats) {
    telemetry.update_vram(
        stats.limit_bytes,
        stats.live_bytes,
        stats.peak_bytes,
        stats.allocations,
        stats.live_buffers,
    );
}

#[allow(clippy::too_many_arguments)]
fn run_loop(
    ctx: &GpuContext,
    model: &TinyModel,
    optim: &AdamW,
    loss_reader: &LossReader,
    queue: &SpscQueue<Batch>,
    done: &AtomicBool,
    telemetry: &AtomicTelemetry,
    arena: &VramArena,
    total: u64,
    log_every: usize,
    lr: f32,
) -> Result<TrainOutcome> {
    let seq_len = model.config().seq_len;
    // Primer batch: se usa para calentar shaders/lectura y luego como paso 1.
    let first_batch = next_batch(queue, done).context("obteniendo el primer batch")?;

    // Warmup (sin actualizar pesos): compila pipelines en el driver y valida
    // la lectura de pérdida. No se cronometra.
    {
        model
            .write_input_ids(&ctx.queue, &first_batch.input)
            .map_err(|e| anyhow!("write_input_ids warmup: {e}"))?;
        model
            .write_target_ids(&ctx.queue, &first_batch.target)
            .map_err(|e| anyhow!("write_target_ids warmup: {e}"))?;
        let mut enc = ctx.begin_commands();
        model.encode_step(&mut enc);
        loss_reader.encode_copy(&mut enc, model.loss_buffer());
        ctx.queue.submit(Some(enc.finish()));
        let warm = loss_reader
            .read(ctx)
            .map_err(|e| anyhow!("lectura de pérdida warmup: {e}"))?;
        if !warm.is_finite() {
            bail!("pérdida no finita en warmup: {warm}");
        }
        ctx.wait_idle().context("wait_idle warmup")?;
    }

    let stats_before = arena.stats();
    let stats_init = arena.stats();
    publish_vram(telemetry, &stats_init);

    let mut first_loss = f32::NAN;
    let mut last_loss = f32::NAN;
    let mut compute_secs = 0.0f64;
    let mut pending = Some(first_batch);

    for step in 1..=total {
        let batch = match pending.take() {
            Some(b) => b,
            None => next_batch(queue, done)?,
        };
        model
            .write_input_ids(&ctx.queue, &batch.input)
            .map_err(|e| anyhow!("write_input_ids paso {step}: {e}"))?;
        model
            .write_target_ids(&ctx.queue, &batch.target)
            .map_err(|e| anyhow!("write_target_ids paso {step}: {e}"))?;

        let t0 = Instant::now();
        let mut enc = ctx.begin_commands();
        model.encode_step(&mut enc);
        optim.encode_step(&mut enc);
        loss_reader.encode_copy(&mut enc, model.loss_buffer());
        ctx.queue.submit(Some(enc.finish()));
        let loss = loss_reader
            .read(ctx)
            .map_err(|e| anyhow!("lectura de pérdida paso {step}: {e}"))?;
        let dt = t0.elapsed().as_secs_f64();
        if !loss.is_finite() {
            bail!("pérdida no finita en el paso {step}: {loss}");
        }
        compute_secs += dt;
        if step == 1 {
            first_loss = loss;
        }
        last_loss = loss;
        let step_toks = seq_len as f64 / dt.max(1e-9);
        telemetry.record_loss(step, loss as f64, Some(lr as f64), Some(step_toks));

        if step == 1 || step % log_every as u64 == 0 || step == total {
            let stats = arena.stats();
            println!(
                "step {:>5}/{}  loss {:.6}  tokens/s {:>8.1}  arena_vram_mb {:.2}",
                step,
                total,
                loss,
                step_toks,
                stats.live_mib()
            );
            let _ = std::io::stdout().flush();
        }
    }

    let stats_after = arena.stats();
    if stats_after.allocations != stats_before.allocations
        || stats_after.live_bytes != stats_before.live_bytes
        || stats_after.live_buffers != stats_before.live_buffers
        || stats_after.peak_bytes != stats_before.peak_bytes
    {
        bail!(
            "fuga/asignación en el loop: alloc {}→{}, live {}→{}, buffers {}→{}, peak {}→{}",
            stats_before.allocations,
            stats_after.allocations,
            stats_before.live_bytes,
            stats_after.live_bytes,
            stats_before.live_buffers,
            stats_after.live_buffers,
            stats_before.peak_bytes,
            stats_after.peak_bytes
        );
    }
    publish_vram(telemetry, &stats_after);
    let total_tokens = total as f64 * seq_len as f64;
    let tokens_per_s = total_tokens / compute_secs.max(1e-9);
    Ok(TrainOutcome {
        first_loss,
        last_loss,
        compute_secs,
        tokens_per_s,
        stats_before,
        stats_after,
        steps_done: total,
    })
}

pub fn run(args: TrainArgs) -> Result<()> {
    // --- 1) Validación básica + herencia del checkpoint base (si lo hay) ---
    let base_header = match &args.base_checkpoint {
        Some(path) => Some(
            read_checkpoint_header(path)
                .with_context(|| format!("leyendo cabecera de '{}'", path.display()))?,
        ),
        None => None,
    };
    let defaults = TinyModelConfig::default();
    let cfg = match &base_header {
        Some(header) => {
            let base_cfg = &header.config;
            if args.seq_len != defaults.seq_len && args.seq_len != base_cfg.seq_len {
                bail!(
                    "--seq-len {} no coincide con seq_len {} del checkpoint base",
                    args.seq_len,
                    base_cfg.seq_len
                );
            }
            if args.vocab_size != defaults.vocab_size && args.vocab_size != base_cfg.vocab_size {
                bail!(
                    "--vocab-size {} no coincide con vocab_size {} del checkpoint base",
                    args.vocab_size,
                    base_cfg.vocab_size
                );
            }
            let mut inherited = base_cfg.clone();
            inherited.full_ft = args.full_ft;
            inherited
        }
        None => TinyModelConfig {
            seq_len: args.seq_len,
            vocab_size: args.vocab_size,
            full_ft: args.full_ft,
            ..TinyModelConfig::default()
        },
    };
    cfg.validate().map_err(|e| anyhow!("{e}"))?;
    let base_vocab = match &base_header {
        Some(header) => {
            let vocab = Vocab::from_extra(&header.extra).ok_or_else(|| {
                anyhow!(
                    "el checkpoint base '{}' no contiene 'extra.vocab' válido",
                    args.base_checkpoint.as_ref().unwrap().display()
                )
            })?;
            if vocab.len() > cfg.vocab_size {
                bail!(
                    "vocab del checkpoint base ({}) > vocab_size del modelo ({})",
                    vocab.len(),
                    cfg.vocab_size
                );
            }
            Some(vocab)
        }
        None => None,
    };
    if !args.lr.is_finite() || args.lr <= 0.0 {
        bail!("--lr debe ser finito y > 0");
    }
    if args.log_every == 0 {
        bail!("--log-every debe ser >= 1");
    }
    let adam_cfg = AdamWConfig {
        lr: args.lr,
        ..AdamWConfig::default()
    };
    adam_cfg.validate().map_err(|e| anyhow!("{e}"))?;

    // --- 2) Dataset + vocabulario (CPU) ---
    let (vocab, ids) = match base_vocab {
        Some(v) => build_dataset_with_vocab(&args.data, v)?,
        None => build_dataset(&args.data, cfg.vocab_size)?,
    };
    let per_epoch = steps_per_epoch(ids.len(), cfg.seq_len);
    let total = total_steps(args.epochs, args.steps, ids.len(), cfg.seq_len)?;
    if args.steps > 0 && args.epochs != 1 {
        eprintln!(
            "aviso: --steps {} tiene prioridad sobre --epochs {}",
            args.steps, args.epochs
        );
    }

    // --- 3) Contexto GPU + init (ÚNICO punto de asignación GPU) ---
    let budget = match args.vram_mb {
        Some(mb) => Some(VramBudget::hard_cap_mb(mb).map_err(|e| anyhow!("{e}"))?),
        None => None,
    };
    let ctx = GpuContext::new(&ContextOptions {
        budget,
        adapter_index: args.adapter,
        allow_cpu: args.allow_cpu,
    })
    .map_err(|e| anyhow!("init del motor falló: {}", e.describe_mib()))?;

    let mut arena = VramArena::with_budget(ctx.budget, &ctx.limits);
    let model = match &args.base_checkpoint {
        Some(path) => {
            let loaded = load_checkpoint_with_config(
                &ctx,
                &mut arena,
                path,
                false,
                Some(&cfg),
            )
            .with_context(|| format!("cargando checkpoint base '{}'", path.display()))?;
            loaded.model
        }
        None => {
            let model = TinyModel::new(&ctx, &mut arena, cfg.clone())
                .map_err(|e| anyhow!("init de TinyModel falló: {e}"))?;
            model.init_random(&ctx.queue, args.seed);
            model
        }
    };
    let optim = AdamW::new(&ctx, &mut arena, adam_cfg, &model.trainable_pairs())
        .map_err(|e| anyhow!("init de AdamW falló: {}", e.describe_mib()))?;
    let loss_reader = LossReader::new(&ctx, &mut arena)
        .map_err(|e| anyhow!("init de LossReader falló: {e}"))?;

    // --- 4) RAG de la API + servidor de telemetría ---
    let telemetry = Arc::new(AtomicTelemetry::new());
    let mut rag_index = MemoryIndex::with_default_config();
    let mut rag_loaded = 0usize;
    if let Some(path) = &args.rag_docs {
        rag_loaded = load_rag_docs(path, &mut rag_index)
            .with_context(|| format!("cargando --rag-docs '{}'", path.display()))?;
    }
    let server = match args.api_port {
        Some(port) => Some(spawn_api(telemetry.clone(), rag_index, port)?),
        None => None,
    };

    // --- 5) Productor CPU (SpscQueue) ---
    let num_tokens = ids.len();
    let queue = Arc::new(SpscQueue::<Batch>::new(64));
    let done = Arc::new(AtomicBool::new(false));
    let cancel = Arc::new(AtomicBool::new(false));
    let producer = spawn_producer(
        Arc::new(ids),
        cfg.seq_len,
        total,
        queue.clone(),
        done.clone(),
        cancel.clone(),
    )?;

    // --- 6) Cabecera ---
    let stats = arena.stats();
    let mode = if cfg.full_ft { "FULL-FT" } else { "LoRA" };
    println!("RA-LoRA · train (TinyModel + {mode}, Vulkan/WGSL)");
    if let Some(path) = &args.base_checkpoint {
        println!("base-checkpoint: {}", path.display());
    }
    println!(
        "device      : {} [{}] · {}",
        ctx.info.name, ctx.info.device_type, ctx.info.driver
    );
    println!(
        "config      : vocab={} d_model={} n_layers={} n_heads={} seq_len={} lora_rank={} (base {} + LoRA {} params)",
        cfg.vocab_size,
        cfg.d_model,
        cfg.n_layers,
        cfg.n_heads,
        cfg.seq_len,
        cfg.lora_rank,
        cfg.num_base_params(),
        cfg.num_lora_params()
    );
    println!(
        "modo        : {mode} · {} parámetros entrenables (base {} + LoRA {})",
        cfg.num_trainable_params(),
        if cfg.full_ft { cfg.num_base_params() } else { 0 },
        cfg.num_lora_params()
    );
    println!(
        "dataset     : {} · {} tokens · {} tokens en vocab · {} ventanas/época · {} pasos",
        args.data.display(),
        num_tokens,
        vocab.len(),
        per_epoch,
        total
    );
    println!(
        "vram        : límite {:.1} MiB · live {:.2} MiB · peak {:.2} MiB · {} buffers",
        stats.limit_mib(),
        stats.live_mib(),
        stats.peak_mib(),
        stats.live_buffers
    );
    if let Some(s) = &server {
        println!("api         : http://{} (telemetría en vivo)", s.local_addr());
    }
    if args.rag_docs.is_some() {
        println!(
            "rag docs    : {} documentos indexados desde {}",
            rag_loaded,
            args.rag_docs.as_ref().unwrap().display()
        );
    }
    println!();
    let _ = std::io::stdout().flush();

    // --- 7) Loop de entrenamiento ---
    let outcome = run_loop(
        &ctx,
        &model,
        &optim,
        &loss_reader,
        &queue,
        &done,
        &telemetry,
        &arena,
        total,
        args.log_every,
        args.lr,
    );

    // Limpieza ordenada del productor y del servidor, haya o no error.
    cancel.store(true, Ordering::Release);
    let _ = producer.join();
    if let Some(server) = server {
        server.shutdown();
    }
    let outcome = outcome?;

    // --- 8) Resumen + checkpoint ---
    let mut extra = vocab.to_extra();
    if let Some(map) = extra.as_object_mut() {
        map.insert("tokenizer".into(), json!("simple-word"));
        map.insert("dataset".into(), json!(args.data.display().to_string()));
        map.insert("seq_len".into(), json!(cfg.seq_len));
        map.insert("full_ft".into(), json!(cfg.full_ft));
        if let Some(path) = &args.base_checkpoint {
            map.insert("base_checkpoint".into(), json!(path.display().to_string()));
        }
        map.insert("steps".into(), json!(outcome.steps_done));
        map.insert("first_loss".into(), json!(outcome.first_loss));
        map.insert("final_loss".into(), json!(outcome.last_loss));
        map.insert(
            "train_tokens".into(),
            json!(outcome.steps_done * cfg.seq_len as u64),
        );
    }
    save_checkpoint(&ctx, &model, Some(&optim), extra, &args.out)
        .with_context(|| format!("guardando checkpoint '{}'", args.out.display()))?;
    let file_bytes = std::fs::metadata(&args.out).map(|m| m.len()).unwrap_or(0);

    println!();
    println!("resumen     : {} pasos · loss {:.6} → {:.6} · {:.2} s · {:.1} tokens/s",
        outcome.steps_done,
        outcome.first_loss,
        outcome.last_loss,
        outcome.compute_secs,
        outcome.tokens_per_s,
    );
    println!(
        "vram arena  : alloc {} → {} (0 nuevas) · live {} → {} bytes · peak {:.2} MiB",
        outcome.stats_before.allocations,
        outcome.stats_after.allocations,
        outcome.stats_before.live_bytes,
        outcome.stats_after.live_bytes,
        outcome.stats_after.peak_mib()
    );
    println!(
        "checkpoint  : {} ({:.2} MiB, {} pasos AdamW, vocab {} tokens)",
        args.out.display(),
        file_bytes as f64 / (1024.0 * 1024.0),
        outcome.steps_done,
        vocab.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::Vocab;

    #[test]
    fn args_and_config_defaults_are_consistent() {
        let cfg = TinyModelConfig::default();
        assert_eq!(cfg.seq_len, 256);
        assert_eq!(cfg.d_model, 256);
        assert_eq!(cfg.n_layers, 4);
        assert_eq!(cfg.n_heads, 4);
        assert_eq!(cfg.lora_rank, 8);
        assert_eq!(cfg.vocab_size, 4096);
        let total = cfg.num_base_params() + cfg.num_lora_params();
        assert!((4_000_000..=6_000_000).contains(&total), "params={total}");
        assert_eq!(cfg.num_base_params(), 5_245_184);
        assert_eq!(cfg.num_lora_params(), 182_272);
    }

    #[test]
    fn publish_vram_copies_all_fields() {
        let t = AtomicTelemetry::new();
        let stats = ArenaStats {
            limit_bytes: 1024,
            live_bytes: 512,
            peak_bytes: 768,
            allocations: 9,
            live_buffers: 8,
        };
        publish_vram(&t, &stats);
        let snap = ra_lora_app::TelemetryProvider::vram(&t);
        assert_eq!(snap.budget_bytes, 1024);
        assert_eq!(snap.live_bytes, 512);
        assert_eq!(snap.peak_bytes, 768);
        assert_eq!(snap.allocations, 9);
        assert_eq!(snap.live_buffers, 8);
        let _ = Vocab::from_extra(&json!({"vocab": ["<pad>", "<unk>", "<eos>"]})).unwrap();
    }
}
