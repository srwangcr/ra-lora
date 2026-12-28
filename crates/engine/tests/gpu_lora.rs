//! Tests de integración **GPU** (Vulkan + WGSL).
//!
//! Ejecutan los shaders reales (`forward.wgsl`, `backward.wgsl`, `adamw.wgsl`)
//! sobre el adaptador Vulkan del sistema y comparan contra:
//!
//! * la referencia CPU en `f32` (`ra_lora_engine::reference`), y
//! * la referencia numérica por diferencias finitas en `f32` (tolerancia < 1e-4).
//!
//! Si no hay adaptador Vulkan disponible los tests se marcan como omitidos
//! (no fallan) para que `cargo test` funcione en máquinas sin GPU.

use ra_lora_engine::device::{ContextOptions, GpuContext, VramBudget};
use ra_lora_engine::error::EngineError;
use ra_lora_engine::lora::{LoraConfig, LoraLayer};
use ra_lora_engine::memory::{read_buffer_f32, VramArena};
use ra_lora_engine::optim::{AdamW, AdamWConfig};
use ra_lora_engine::reference::*;
use ra_lora_engine::rng::Rng;

/// Tolerancia exigida (< 1e-4).
const TOL: f32 = 1e-4;

/// Crea un contexto GPU Vulkan o devuelve `None` si no hay GPU (skip).
fn test_ctx(budget_mb: Option<u64>) -> Option<GpuContext> {
    let budget = budget_mb.map(|mb| VramBudget::hard_cap_mb(mb).expect("tope válido"));
    match GpuContext::new(&ContextOptions {
        budget,
        ..Default::default()
    }) {
        Ok(ctx) => Some(ctx),
        Err(EngineError::NoAdapter(_)) => {
            eprintln!("SKIP: no hay adaptador Vulkan de GPU disponible en este host");
            None
        }
        Err(e) => panic!(
            "no se pudo inicializar el contexto GPU: {}",
            e.describe_mib()
        ),
    }
}

struct Inputs {
    x: Vec<f32>,
    w: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
    target: Vec<f32>,
}

fn make_inputs(d: Dims, seed: u64) -> Inputs {
    let mut rng = Rng::new(seed);
    let mut x = vec![0.0f32; d.numel_x()];
    let mut w = vec![0.0f32; d.numel_w()];
    let mut a = vec![0.0f32; d.numel_a()];
    let mut b = vec![0.0f32; d.numel_b()];
    let mut target = vec![0.0f32; d.m * d.n];
    rng.fill_symmetric(&mut x, 0.5);
    rng.fill_symmetric(&mut w, 0.25);
    rng.fill_symmetric(&mut a, 0.2);
    rng.fill_symmetric(&mut b, 0.2);
    rng.fill_symmetric(&mut target, 0.5);
    Inputs { x, w, a, b, target }
}

fn upload(ctx: &GpuContext, layer: &LoraLayer, inp: &Inputs) {
    layer.write_x(&ctx.queue, &inp.x).unwrap();
    layer.write_w(&ctx.queue, &inp.w).unwrap();
    layer.write_a(&ctx.queue, &inp.a).unwrap();
    layer.write_b(&ctx.queue, &inp.b).unwrap();
    layer.write_target(&ctx.queue, &inp.target).unwrap();
}

fn wait(ctx: &GpuContext) {
    ctx.device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll GPU");
}

fn run_step(ctx: &GpuContext, layer: &LoraLayer) {
    let mut enc = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test.step"),
        });
    layer.encode_step(&mut enc);
    ctx.queue.submit(Some(enc.finish()));
    wait(ctx);
}

#[test]
fn gpu_step_matches_cpu_reference_for_varied_shapes() {
    let Some(ctx) = test_ctx(Some(128)) else {
        return;
    };

    // Tamaños que ejercitan: 1×1, no múltiplos de tile (32/16/8), r > 16
    // (varios workgroups en la dimensión de rango) y múltiplos exactos de tile.
    let shapes = [
        (1usize, 1usize, 1usize, 1usize),
        (5, 19, 13, 3),
        (9, 34, 40, 24),
        (32, 64, 48, 8),
        (33, 65, 33, 8),
    ];
    let scale = 2.0f32;

    for (si, &(m, n, k, r)) in shapes.iter().enumerate() {
        let d = Dims::new(m, n, k, r);
        let inp = make_inputs(d, 1000 + si as u64);

        let mut arena = VramArena::with_budget(ctx.budget, &ctx.limits);
        let cfg = LoraConfig::new(k, n, r).with_alpha(scale * r as f32);
        let layer = LoraLayer::new(&ctx, &mut arena, cfg, m).expect("init LoraLayer");
        upload(&ctx, &layer, &inp);
        run_step(&ctx, &layer);

        let gpu_h = read_buffer_f32(&ctx, layer.h(), m * r).unwrap();
        let gpu_y = read_buffer_f32(&ctx, layer.y(), m * n).unwrap();
        let gpu_dy = read_buffer_f32(&ctx, layer.dy(), m * n).unwrap();
        let gpu_dh = read_buffer_f32(&ctx, layer.dh(), m * r).unwrap();
        let gpu_da = read_buffer_f32(&ctx, layer.grad_a(), r * k).unwrap();
        let gpu_db = read_buffer_f32(&ctx, layer.grad_b(), n * r).unwrap();
        let gpu_dx = read_buffer_f32(&ctx, layer.dx().unwrap(), m * k).unwrap();

        let cpu = lora_forward_backward(&inp.x, &inp.w, &inp.a, &inp.b, &inp.target, d, scale);

        let checks: [(&str, &[f32], &[f32]); 7] = [
            ("H", &gpu_h, &cpu.h),
            ("Y", &gpu_y, &cpu.y),
            ("dY", &gpu_dy, &cpu.dy),
            ("dH", &gpu_dh, &cpu.dh),
            ("dA", &gpu_da, &cpu.da),
            ("dB", &gpu_db, &cpu.db),
            ("dX", &gpu_dx, &cpu.dx),
        ];
        let mut worst = 0.0f32;
        for (name, gpu, cpu_ref) in checks {
            let (idx, err) = argmax_abs_diff(gpu, cpu_ref);
            worst = worst.max(err);
            eprintln!(
                "shape m={m} n={n} k={k} r={r} · {name}: max|gpu-cpu| = {err:.3e} (idx {idx})"
            );
            assert!(
                err < TOL,
                "shape m={m} n={n} k={k} r={r}: {name} difiere de la referencia CPU en {err:.3e} (idx {idx}, gpu={}, cpu={})",
                gpu[idx], cpu_ref[idx]
            );
        }
        assert!(worst < TOL);
    }
}

#[test]
fn gpu_gradients_match_f32_numerical_reference() {
    let Some(ctx) = test_ctx(Some(64)) else {
        return;
    };
    let scale = 1.5f32;

    for (si, &(m, n, k, r)) in [(4usize, 8, 6, 2usize), (5, 12, 9, 3)].iter().enumerate() {
        let d = Dims::new(m, n, k, r);
        let inp = make_inputs(d, 2000 + si as u64);

        let mut arena = VramArena::with_budget(ctx.budget, &ctx.limits);
        let cfg = LoraConfig::new(k, n, r).with_alpha(scale * r as f32);
        let layer = LoraLayer::new(&ctx, &mut arena, cfg, m).expect("init LoraLayer");
        upload(&ctx, &layer, &inp);
        run_step(&ctx, &layer);

        let gpu_da = read_buffer_f32(&ctx, layer.grad_a(), r * k).unwrap();
        let gpu_db = read_buffer_f32(&ctx, layer.grad_b(), n * r).unwrap();
        let gpu_dx = read_buffer_f32(&ctx, layer.dx().unwrap(), m * k).unwrap();

        // Referencia numérica en f32 (diferencias finitas centrales, eps = 1e-3).
        let num = numerical_grads_f32(
            &inp.x,
            &inp.w,
            &inp.a,
            &inp.b,
            &inp.target,
            d,
            scale,
            FD_EPS,
        );

        let (ia, ea) = argmax_abs_diff(&gpu_da, &num.da);
        let (ib, eb) = argmax_abs_diff(&gpu_db, &num.db);
        let (ix, ex) = argmax_abs_diff(&gpu_dx, &num.dx);
        eprintln!(
            "numérico m={m} n={n} k={k} r={r}: max|dA_gpu-num|={ea:.3e} (idx {ia}), \
             max|dB_gpu-num|={eb:.3e} (idx {ib}), max|dX_gpu-num|={ex:.3e} (idx {ix})"
        );
        assert!(ea < TOL, "dA GPU vs numérico: {ea}");
        assert!(eb < TOL, "dB GPU vs numérico: {eb}");
        assert!(ex < TOL, "dX GPU vs numérico: {ex}");
    }
}

#[test]
fn gpu_without_dx_skips_dx_buffer_and_still_matches() {
    let Some(ctx) = test_ctx(Some(64)) else {
        return;
    };
    let (m, n, k, r) = (7usize, 20usize, 12usize, 4usize);
    let d = Dims::new(m, n, k, r);
    let inp = make_inputs(d, 3000);
    let scale = 2.0f32;

    let mut arena = VramArena::with_budget(ctx.budget, &ctx.limits);
    let cfg = LoraConfig::new(k, n, r)
        .with_alpha(scale * r as f32)
        .with_compute_dx(false);
    let layer = LoraLayer::new(&ctx, &mut arena, cfg, m).expect("init LoraLayer");
    assert!(layer.dx().is_none());
    upload(&ctx, &layer, &inp);
    run_step(&ctx, &layer);

    let cpu = lora_forward_backward(&inp.x, &inp.w, &inp.a, &inp.b, &inp.target, d, scale);
    let gpu_y = read_buffer_f32(&ctx, layer.y(), m * n).unwrap();
    let gpu_da = read_buffer_f32(&ctx, layer.grad_a(), r * k).unwrap();
    let gpu_db = read_buffer_f32(&ctx, layer.grad_b(), n * r).unwrap();
    assert!(max_abs_diff(&gpu_y, &cpu.y) < TOL);
    assert!(max_abs_diff(&gpu_da, &cpu.da) < TOL);
    assert!(max_abs_diff(&gpu_db, &cpu.db) < TOL);
}

#[test]
fn gpu_adamw_matches_cpu_reference_over_several_steps() {
    let Some(ctx) = test_ctx(Some(64)) else {
        return;
    };
    let (m, n, k, r) = (8usize, 12usize, 10usize, 3usize);
    let d = Dims::new(m, n, k, r);
    let scale = 2.0f32;
    let steps = 4u32;
    let adam_cfg = AdamWConfig {
        lr: 0.02,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
    };

    let inp = make_inputs(d, 4000);
    let mut arena = VramArena::with_budget(ctx.budget, &ctx.limits);
    let layer = LoraLayer::new(
        &ctx,
        &mut arena,
        LoraConfig::new(k, n, r).with_alpha(scale * r as f32),
        m,
    )
    .expect("init LoraLayer");
    let optim =
        AdamW::new(&ctx, &mut arena, adam_cfg, &layer.trainable_pairs()).expect("init AdamW");
    upload(&ctx, &layer, &inp);

    // Simulación CPU espejo.
    let mut a_cpu = inp.a.clone();
    let mut b_cpu = inp.b.clone();
    let mut ma = vec![0.0f32; d.numel_a()];
    let mut va = vec![0.0f32; d.numel_a()];
    let mut mb = vec![0.0f32; d.numel_b()];
    let mut vb = vec![0.0f32; d.numel_b()];

    for step in 1..=steps {
        // GPU: forward + loss_grad + backward + AdamW en un único command buffer.
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("test.train_step"),
            });
        layer.encode_step(&mut enc);
        optim.encode_step(&mut enc);
        ctx.queue.submit(Some(enc.finish()));
        wait(&ctx);

        // CPU: mismos gradientes (referencia) y mismo AdamW.
        let grads = lora_forward_backward(&inp.x, &inp.w, &a_cpu, &b_cpu, &inp.target, d, scale);
        adamw_step_cpu(&mut a_cpu, &grads.da, &mut ma, &mut va, step, &adam_cfg);
        adamw_step_cpu(&mut b_cpu, &grads.db, &mut mb, &mut vb, step, &adam_cfg);

        let gpu_a = read_buffer_f32(&ctx, layer.a(), d.numel_a()).unwrap();
        let gpu_b = read_buffer_f32(&ctx, layer.b(), d.numel_b()).unwrap();
        let (ia, ea) = argmax_abs_diff(&gpu_a, &a_cpu);
        let (ib, eb) = argmax_abs_diff(&gpu_b, &b_cpu);
        eprintln!("AdamW paso {step}: max|A_gpu-A_cpu|={ea:.3e} (idx {ia}), max|B_gpu-B_cpu|={eb:.3e} (idx {ib})");
        assert!(ea < TOL, "A tras paso {step}: {ea}");
        assert!(eb < TOL, "B tras paso {step}: {eb}");

        // El contador de paso vive en GPU (AdamState.step, offset 32).
        let state_bytes =
            ra_lora_engine::memory::read_buffer_bytes(&ctx, optim.state_buffer(), 48).unwrap();
        let gpu_step = u32::from_le_bytes([
            state_bytes[32],
            state_bytes[33],
            state_bytes[34],
            state_bytes[35],
        ]);
        assert_eq!(gpu_step, step, "contador de paso en GPU");
    }
}

#[test]
fn gpu_step_loop_has_zero_arena_allocations_and_no_leaks() {
    let Some(ctx) = test_ctx(Some(64)) else {
        return;
    };
    let (m, n, k, r) = (16usize, 64usize, 32usize, 8usize);
    let inp = make_inputs(Dims::new(m, n, k, r), 5000);

    let mut arena = VramArena::with_budget(ctx.budget, &ctx.limits);
    let layer =
        LoraLayer::new(&ctx, &mut arena, LoraConfig::new(k, n, r), m).expect("init LoraLayer");
    let optim = AdamW::new(
        &ctx,
        &mut arena,
        AdamWConfig::default(),
        &layer.trainable_pairs(),
    )
    .expect("init AdamW");
    upload(&ctx, &layer, &inp);

    // Un paso de calentamiento (compilación de pipelines en el driver, etc.).
    {
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        layer.encode_step(&mut enc);
        optim.encode_step(&mut enc);
        ctx.queue.submit(Some(enc.finish()));
        wait(&ctx);
    }
    let before = arena.stats();

    for _ in 0..25 {
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        layer.encode_step(&mut enc);
        optim.encode_step(&mut enc);
        ctx.queue.submit(Some(enc.finish()));
        wait(&ctx);
    }
    let after = arena.stats();

    assert_eq!(
        after.allocations, before.allocations,
        "el loop no debe asignar buffers"
    );
    assert_eq!(after.live_buffers, before.live_buffers);
    assert_eq!(after.live_bytes, before.live_bytes, "sin fugas de VRAM");
    assert_eq!(
        after.peak_bytes, before.peak_bytes,
        "el pico no debe crecer en el loop"
    );

    // El entrenamiento realmente ocurrió: pérdida finita y parámetros finitos.
    let gpu_y = read_buffer_f32(&ctx, layer.y(), m * n).unwrap();
    let loss = mse_loss(&gpu_y, &inp.target);
    let gpu_a = read_buffer_f32(&ctx, layer.a(), r * k).unwrap();
    let gpu_b = read_buffer_f32(&ctx, layer.b(), n * r).unwrap();
    assert!(loss.is_finite(), "loss no finita");
    assert!(gpu_a.iter().all(|v| v.is_finite()));
    assert!(gpu_b.iter().all(|v| v.is_finite()));
    eprintln!(
        "zero-alloc OK: allocations {} -> {}, live {:.3} MiB, peak {:.3} MiB, loss final {:.5}",
        before.allocations,
        after.allocations,
        after.live_mib(),
        after.peak_mib(),
        loss
    );
}

#[test]
fn vram_budget_is_enforced_at_init() {
    let Some(ctx) = test_ctx(Some(64)) else {
        return;
    };
    let (m, n, k, r) = (16usize, 32usize, 24usize, 8usize);
    let cfg = LoraConfig::new(k, n, r);

    // 1) Medimos cuánto necesita exactamente la capa.
    let mut probe = VramArena::new(64 * 1024 * 1024, &ctx.limits);
    let probe_layer = LoraLayer::new(&ctx, &mut probe, cfg, m).expect("init con holgura");
    let needed = probe.stats().live_bytes;
    assert!(needed > 0);
    drop(probe_layer);

    // 2) Con 1 byte menos que lo necesario → error en init(), sin pánico.
    let mut tight = VramArena::new(needed - 1, &ctx.limits);
    let err = match LoraLayer::new(&ctx, &mut tight, cfg, m) {
        Ok(_) => panic!("init debió fallar por presupuesto de VRAM"),
        Err(e) => e,
    };
    assert!(err.is_vram_budget_exceeded(), "error inesperado: {err}");
    match err {
        EngineError::VramBudgetExceeded { limit, .. } => assert_eq!(limit, needed - 1),
        _ => unreachable!(),
    }
    eprintln!(
        "presupuesto insuficiente detectado en init(): {}",
        err.describe_mib()
    );

    // 3) Con el tamaño exacto → entra justo (peak == live == needed).
    let mut exact = VramArena::new(needed, &ctx.limits);
    let layer = LoraLayer::new(&ctx, &mut exact, cfg, m).expect("init con presupuesto exacto");
    let stats = exact.stats();
    assert_eq!(stats.live_bytes, needed);
    assert_eq!(stats.peak_bytes, needed);
    assert!(stats.live_bytes <= stats.limit_bytes);
    assert!(layer.grad_a().size() > 0 && layer.grad_b().size() > 0);
}

#[test]
fn vram_budget_with_adamw_fails_cleanly_when_too_small() {
    let Some(ctx) = test_ctx(Some(64)) else {
        return;
    };
    let (m, n, k, r) = (8usize, 16usize, 12usize, 4usize);
    let mut arena = VramArena::new(64 * 1024 * 1024, &ctx.limits);
    let layer = LoraLayer::new(&ctx, &mut arena, LoraConfig::new(k, n, r), m).unwrap();
    let before = arena.stats().live_bytes;
    // AdamW necesita 4 tensores del tamaño de A/B (m, v) + estado; con 1 byte
    // más que la capa debe fallar en la primera asignación de AdamW.
    let mut too_small = VramArena::new(before + 8, &ctx.limits);
    let _ = LoraLayer::new(&ctx, &mut too_small, LoraConfig::new(k, n, r), m).unwrap();
    let err = match AdamW::new(
        &ctx,
        &mut too_small,
        AdamWConfig::default(),
        &layer.trainable_pairs(),
    ) {
        Ok(_) => panic!("AdamW debió fallar por presupuesto"),
        Err(e) => e,
    };
    assert!(err.is_vram_budget_exceeded(), "error inesperado: {err}");
}
