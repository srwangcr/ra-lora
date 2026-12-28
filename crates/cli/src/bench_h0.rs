//! `ra-lora bench-h0`: benchmark del Hito 0.
//!
//! Ejecuta `--iters` iteraciones cronometradas de un paso completo de
//! entrenamiento LoRA en GPU:
//!
//! ```text
//! forward_a → forward_b → loss_grad(MSE) → grad_h → grad_b → grad_a → grad_x
//! → adamw_inc_step → adamw_update(A) → adamw_update(B)
//! ```
//!
//! Todo el estado (tensores, gradientes, activaciones, momentos de AdamW y el
//! contador de pasos) se asigna en `init()` dentro de la `VramArena`. El loop
//! no llama a `create_buffer` ni a `queue.write_buffer`: al final se compara la
//! contabilidad de la arena antes/después y se valida que no hubo asignaciones
//! ni fugas.

use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use clap::Args;
use ra_lora_engine::lora::{LoraConfig, LoraLayer};
use ra_lora_engine::memory::{read_buffer_f32, ArenaStats, VramArena};
use ra_lora_engine::optim::{AdamW, AdamWConfig};
use ra_lora_engine::reference::mse_loss;
use ra_lora_engine::rng::Rng;
use ra_lora_engine::{ContextOptions, GpuContext, VramBudget};
use serde_json::json;

#[derive(Debug, Clone, Args)]
pub struct BenchH0Args {
    /// Dimensión de entrada K (dim_in)
    #[arg(long, default_value_t = 512)]
    pub dim_in: usize,
    /// Dimensión de salida N (dim_out)
    #[arg(long, default_value_t = 512)]
    pub dim_out: usize,
    /// Rango LoRA r
    #[arg(long, default_value_t = 8)]
    pub rank: usize,
    /// Longitud de secuencia (tokens por muestra)
    #[arg(long, default_value_t = 128)]
    pub seq_len: usize,
    /// Tamaño de batch (tokens por iteración = batch × seq_len)
    #[arg(long, default_value_t = 1)]
    pub batch: usize,
    /// Número de iteraciones cronometradas
    #[arg(long, default_value_t = 1000)]
    pub iters: u64,
    /// Iteraciones de calentamiento (no cronometradas)
    #[arg(long, default_value_t = 10)]
    pub warmup: u64,
    /// Tope duro de VRAM en MiB (por defecto: 60% de la VRAM detectada)
    #[arg(long)]
    pub vram_mb: Option<u64>,
    /// Alpha de LoRA (scale = alpha / rank). Por defecto alpha = 2 × rank
    #[arg(long)]
    pub alpha: Option<f32>,
    /// Learning rate de AdamW
    #[arg(long, default_value_t = 1e-3)]
    pub lr: f32,
    /// Weight decay desacoplado de AdamW
    #[arg(long, default_value_t = 0.0)]
    pub weight_decay: f32,
    /// No calcular dX en el backward (omite el SGEMM dY·W)
    #[arg(long)]
    pub no_dx: bool,
    /// Semilla determinista para la inicialización de tensores
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Índice de adaptador Vulkan (ver `ra-lora info`)
    #[arg(long)]
    pub adapter: Option<usize>,
    /// Permitir adaptador Vulkan de tipo CPU (p. ej. lavapipe)
    #[arg(long)]
    pub allow_cpu: bool,
    /// Espera al GPU (poll síncrono) al final de cada iteración: mide latencia
    /// con sincronización. Por defecto se encola cada paso y se espera una sola
    /// vez al final (mide throughput sostenido).
    #[arg(long)]
    pub sync_each_iter: bool,
    /// Emite el resultado en JSON
    #[arg(long)]
    pub json: bool,
}

/// Loop cronometrado: un encoder + submit por iteración. Con
/// `sync_each_iter` se hace `poll(Wait)` tras cada paso; si no, se encolan
/// todos los pasos y se espera una sola vez al final.
fn run_iterations(
    ctx: &GpuContext,
    layer: &LoraLayer,
    optim: &AdamW,
    iters: u64,
    sync_each_iter: bool,
) -> Result<()> {
    for _ in 0..iters {
        let mut enc = ctx.begin_commands();
        layer.encode_step(&mut enc);
        optim.encode_step(&mut enc);
        if sync_each_iter {
            ctx.submit(enc)?;
        } else {
            ctx.queue.submit(Some(enc.finish()));
        }
    }
    if !sync_each_iter {
        ctx.wait_idle()?;
    }
    Ok(())
}

fn all_finite(values: &[f32]) -> bool {
    values.iter().all(|v| v.is_finite())
}

fn human_bytes_mib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

pub fn run(args: BenchH0Args) -> Result<()> {
    // --- 1) Validación de argumentos ---
    if args.iters == 0 {
        bail!("--iters debe ser >= 1");
    }
    if args.dim_in == 0
        || args.dim_out == 0
        || args.rank == 0
        || args.seq_len == 0
        || args.batch == 0
    {
        bail!("--dim-in, --dim-out, --rank, --seq-len y --batch deben ser > 0");
    }
    let tokens = args
        .seq_len
        .checked_mul(args.batch)
        .ok_or_else(|| anyhow!("--seq-len × --batch desborda usize"))?;
    let alpha = args.alpha.unwrap_or(2.0 * args.rank as f32);
    let adam_cfg = AdamWConfig {
        lr: args.lr,
        weight_decay: args.weight_decay,
        ..AdamWConfig::default()
    };
    adam_cfg.validate().map_err(|e| anyhow!("{e}"))?;

    // --- 2) Contexto GPU (Vulkan) y presupuesto de VRAM ---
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

    // --- 3) init(): arena + capa LoRA + AdamW (ÚNICO punto de asignación GPU) ---
    let mut arena = VramArena::with_budget(ctx.budget, &ctx.limits);
    let lora_cfg = LoraConfig::new(args.dim_in, args.dim_out, args.rank)
        .with_alpha(alpha)
        .with_compute_dx(!args.no_dx);
    let layer = LoraLayer::new(&ctx, &mut arena, lora_cfg, tokens)
        .map_err(|e| anyhow!("init de la capa LoRA falló: {}", e.describe_mib()))?;
    let optim = AdamW::new(&ctx, &mut arena, adam_cfg, &layer.trainable_pairs())
        .map_err(|e| anyhow!("init de AdamW falló: {}", e.describe_mib()))?;
    let stats_init: ArenaStats = arena.stats();

    // --- 4) Datos sintéticos deterministas (sólo init) ---
    let mut rng = Rng::new(args.seed);
    let mut x = vec![0.0f32; tokens * args.dim_in];
    let mut w = vec![0.0f32; args.dim_out * args.dim_in];
    let mut a = vec![0.0f32; args.rank * args.dim_in];
    let b = vec![0.0f32; args.dim_out * args.rank]; // B = 0: inicialización estándar LoRA
    let mut target = vec![0.0f32; tokens * args.dim_out];
    let fan_in_scale = 1.0 / (args.dim_in as f32).sqrt();
    rng.fill_symmetric(&mut x, 1.0);
    rng.fill_symmetric(&mut w, fan_in_scale);
    rng.fill_symmetric(&mut a, fan_in_scale);
    rng.fill_symmetric(&mut target, 0.5);

    layer.write_x(&ctx.queue, &x).map_err(|e| anyhow!("{e}"))?;
    layer.write_w(&ctx.queue, &w).map_err(|e| anyhow!("{e}"))?;
    layer.write_a(&ctx.queue, &a).map_err(|e| anyhow!("{e}"))?;
    layer.write_b(&ctx.queue, &b).map_err(|e| anyhow!("{e}"))?;
    layer
        .write_target(&ctx.queue, &target)
        .map_err(|e| anyhow!("{e}"))?;
    drop((x, w, a, b)); // liberar heap del host que no se usa en el loop

    // --- 5) Calentamiento (compilación de pipelines en driver, primer uso) ---
    if args.warmup > 0 {
        run_iterations(&ctx, &layer, &optim, args.warmup, false).context("warmup")?;
    }
    ctx.wait_idle().context("esperando warmup")?;

    // --- 6) Loop cronometrado ---
    let out_elems = tokens * args.dim_out;
    let y_before = read_buffer_f32(&ctx, layer.y(), out_elems).map_err(|e| anyhow!("{e}"))?;
    let loss_before = mse_loss(&y_before, &target);
    let stats_before = arena.stats();

    let started = Instant::now();
    run_iterations(&ctx, &layer, &optim, args.iters, args.sync_each_iter)
        .context("loop cronometrado")?;
    let elapsed = started.elapsed();
    let total_secs = elapsed.as_secs_f64();

    // --- 7) Validación post-loop: fugas, finitud y evidencia de entrenamiento ---
    let stats_after = arena.stats();
    let y_after = read_buffer_f32(&ctx, layer.y(), out_elems).map_err(|e| anyhow!("{e}"))?;
    let loss_after = mse_loss(&y_after, &target);
    let final_a =
        read_buffer_f32(&ctx, layer.a(), args.rank * args.dim_in).map_err(|e| anyhow!("{e}"))?;
    let final_b =
        read_buffer_f32(&ctx, layer.b(), args.dim_out * args.rank).map_err(|e| anyhow!("{e}"))?;
    let final_da = read_buffer_f32(&ctx, layer.grad_a(), args.rank * args.dim_in)
        .map_err(|e| anyhow!("{e}"))?;
    let final_db = read_buffer_f32(&ctx, layer.grad_b(), args.dim_out * args.rank)
        .map_err(|e| anyhow!("{e}"))?;

    let no_new_allocations = stats_after.allocations == stats_before.allocations;
    let no_leak = stats_after.live_bytes == stats_before.live_bytes
        && stats_after.live_buffers == stats_before.live_buffers;
    let peak_stable = stats_after.peak_bytes == stats_before.peak_bytes;
    let leak_check_ok = no_new_allocations && no_leak && peak_stable;
    let finite_ok = loss_before.is_finite()
        && loss_after.is_finite()
        && all_finite(&final_a)
        && all_finite(&final_b)
        && all_finite(&final_da)
        && all_finite(&final_db);
    let mut grad_sq = 0.0f64;
    grad_sq += final_da
        .iter()
        .map(|v| (*v as f64) * (*v as f64))
        .sum::<f64>();
    grad_sq += final_db
        .iter()
        .map(|v| (*v as f64) * (*v as f64))
        .sum::<f64>();
    let grad_l2 = grad_sq.sqrt();

    let elapsed_ms = total_secs * 1000.0;
    let ms_per_iter = elapsed_ms / args.iters as f64;
    let tokens_per_iter = tokens as f64;
    let tokens_per_s = tokens_per_iter * args.iters as f64 / total_secs;
    let peak_vram_mb = stats_after.peak_mib();
    let live_vram_mb = stats_after.live_mib();
    let budget_mb = stats_after.limit_mib();

    // --- 8) Salida ---
    if args.json {
        let out = json!({
            "tool": "ra-lora bench-h0",
            "backend": ctx.info.backend,
            "device": ctx.info.name,
            "device_type": ctx.info.device_type,
            "driver": ctx.info.driver,
            "driver_info": ctx.info.driver_info,
            "vram_total_mb": ctx.info.vram.as_ref().map(|v| human_bytes_mib(v.total_bytes)),
            "budget_mb": budget_mb,
            "budget": ctx.budget.to_string(),
            "config": {
                "dim_in": args.dim_in,
                "dim_out": args.dim_out,
                "rank": args.rank,
                "alpha": alpha,
                "scale": alpha / args.rank as f32,
                "seq_len": args.seq_len,
                "batch": args.batch,
                "tokens_per_iter": tokens,
                "iters": args.iters,
                "warmup": args.warmup,
                "sync_each_iter": args.sync_each_iter,
                "compute_dx": !args.no_dx,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "seed": args.seed,
            },
            "ms_per_iter": ms_per_iter,
            "tokens_per_s": tokens_per_s,
            "peak_vram_mb": peak_vram_mb,
            "live_vram_mb": live_vram_mb,
            "total_ms": elapsed_ms,
            "loss_before": loss_before,
            "loss_after": loss_after,
            "grad_l2_norm": grad_l2,
            "memory": {
                "buffers": stats_after.live_buffers,
                "allocations_at_init": stats_init.allocations,
                "allocations_before_loop": stats_before.allocations,
                "allocations_after_loop": stats_after.allocations,
                "live_bytes_before": stats_before.live_bytes,
                "live_bytes_after": stats_after.live_bytes,
                "peak_bytes": stats_after.peak_bytes,
                "limit_bytes": stats_after.limit_bytes,
                "no_new_allocations_in_loop": no_new_allocations,
                "no_leak": no_leak,
                "peak_stable": peak_stable,
            },
            "leak_check_ok": leak_check_ok,
            "finite_ok": finite_ok,
        });
        println!("{}", serde_json::to_string_pretty(&out)?);
    } else {
        println!("RA-LoRA · Hito 0 (bench-h0) · backend VULKAN / WGSL");
        println!();
        println!(
            "{:<13}: {} [{}, {}]",
            "device", ctx.info.name, ctx.info.device_type, ctx.info.backend
        );
        println!(
            "{:<13}: {} · {}",
            "driver", ctx.info.driver, ctx.info.driver_info
        );
        println!("{:<13}: {}", "vram budget", ctx.budget);
        println!(
            "{:<13}: dim_in={} dim_out={} rank={} alpha={} scale={:.3} | seq_len={} batch={} tokens={} | iters={} warmup={} sync_each_iter={}",
            "config",
            args.dim_in,
            args.dim_out,
            args.rank,
            alpha,
            alpha / args.rank as f32,
            args.seq_len,
            args.batch,
            tokens,
            args.iters,
            args.warmup,
            args.sync_each_iter
        );
        println!(
            "{:<13}: forward_a, forward_b, loss_grad, grad_h, grad_b, grad_a{} | adamw_inc_step, adamw_update",
            "kernels",
            if args.no_dx { "" } else { ", grad_x" }
        );
        println!(
            "{:<13}: {} buffers · live {:.3} MiB · peak {:.3} MiB · límite {:.1} MiB ({:.2}% usado)",
            "vram",
            stats_after.live_buffers,
            live_vram_mb,
            peak_vram_mb,
            budget_mb,
            if budget_mb > 0.0 { live_vram_mb / budget_mb * 100.0 } else { 0.0 }
        );
        println!(
            "{:<13}: {:.5} (antes) → {:.5} (después) · ||grad||₂ = {:.4e}",
            "loss (MSE)", loss_before, loss_after, grad_l2
        );
        println!();
        println!("{:<20}: {:.4} ms", "ms/iter", ms_per_iter);
        println!("{:<20}: {:.1}", "tokens/s", tokens_per_s);
        println!("{:<20}: {:.4} MiB", "peak_vram_mb", peak_vram_mb);
        println!();
        println!(
            "{:<13}: {} · asignaciones de arena {} → {} durante el loop ({} nuevas) · live_bytes {} → {} · peak {} → {}",
            "leak check",
            if leak_check_ok { "OK" } else { "FALLO" },
            stats_before.allocations,
            stats_after.allocations,
            stats_after.allocations - stats_before.allocations,
            stats_before.live_bytes,
            stats_after.live_bytes,
            stats_before.peak_bytes,
            stats_after.peak_bytes
        );
    }

    if !leak_check_ok {
        bail!(
            "validación de memoria fallida: allocations {}→{}, live_bytes {}→{}, peak {}→{}",
            stats_before.allocations,
            stats_after.allocations,
            stats_before.live_bytes,
            stats_after.live_bytes,
            stats_before.peak_bytes,
            stats_after.peak_bytes
        );
    }
    if !finite_ok {
        bail!("salida no finita: loss_before={loss_before}, loss_after={loss_after}");
    }
    Ok(())
}
