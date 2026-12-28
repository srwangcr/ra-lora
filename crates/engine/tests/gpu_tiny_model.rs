//! Tests GPU de integración del `TinyModel` completo:
//!
//! * forward (logits y cross-entropy) contra la referencia CPU `f32` (< 1e-4),
//! * gradientes LoRA (A y B en varias capas y `lm_head`) contra diferencias
//!   finitas de la pérdida,
//! * un paso de AdamW y descenso de la pérdida,
//! * round-trip de checkpoint (pesos + estado del optimizador + `extra`).
//!
//! Se omiten si no hay adaptador Vulkan (`EngineError::NoAdapter`).

use ra_lora_engine::checkpoint::{
    load_checkpoint, read_checkpoint_header, save_checkpoint, CheckpointHeader,
};
use ra_lora_engine::device::{ContextOptions, GpuContext, VramBudget};
use ra_lora_engine::error::EngineError;
use ra_lora_engine::memory::{read_buffer_f32, VramArena};
use ra_lora_engine::optim::{AdamW, AdamWConfig};
use ra_lora_engine::reference_transformer::{random_cpu_weights, tiny_forward, CpuTinyWeights};
use ra_lora_engine::rng::Rng;
use ra_lora_engine::tiny_model::{TinyModel, TinyModelConfig};

const TOL: f32 = 1e-4;

fn test_ctx(budget_mb: u64) -> Option<GpuContext> {
    match GpuContext::new(&ContextOptions {
        budget: Some(VramBudget::hard_cap_mb(budget_mb).expect("tope válido")),
        ..Default::default()
    }) {
        Ok(ctx) => Some(ctx),
        Err(EngineError::NoAdapter(_)) => {
            eprintln!("SKIP: no hay adaptador Vulkan de GPU disponible en este host");
            None
        }
        Err(e) => panic!("no se pudo inicializar el contexto GPU: {}", e.describe_mib()),
    }
}

fn tiny_cfg() -> TinyModelConfig {
    TinyModelConfig {
        vocab_size: 48,
        d_model: 16,
        n_layers: 2,
        n_heads: 2,
        seq_len: 8,
        lora_rank: 4,
        lora_alpha: 8.0,
        rms_eps: 1e-5,
        rope_theta: 10_000.0,
        full_ft: false,
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// Pesos con B no nulo (para que ∂L/∂A sea distinto de cero).
fn weights_with_nonzero_b(cfg: &TinyModelConfig, seed: u64) -> CpuTinyWeights {
    let mut w = random_cpu_weights(cfg, seed);
    let mut rng = Rng::new(seed ^ 0x9E37_79B9);
    let mut fill = |v: &mut Vec<f32>| {
        for x in v.iter_mut() {
            *x = rng.uniform(-0.12, 0.12);
        }
    };
    for l in &mut w.layers {
        fill(&mut l.bq);
        fill(&mut l.bk);
        fill(&mut l.bv);
        fill(&mut l.bo);
        fill(&mut l.b_up);
        fill(&mut l.b_down);
    }
    fill(&mut w.lm_b);
    w
}

fn gpu_forward(ctx: &GpuContext, model: &TinyModel, input: &[u32], targets: &[u32]) -> (Vec<f32>, f32) {
    model.write_input_ids(&ctx.queue, input).unwrap();
    model.write_target_ids(&ctx.queue, targets).unwrap();
    let mut enc = ctx.begin_commands();
    model.encode_forward(&mut enc);
    ctx.submit(enc).unwrap();
    let cfg = model.config();
    let logits = read_buffer_f32(ctx, model.logits_buffer(), cfg.seq_len * cfg.vocab_size).unwrap();
    let loss = read_buffer_f32(ctx, model.loss_buffer(), 1).unwrap()[0];
    (logits, loss)
}

fn find_grad<'a>(
    grads: &'a [(String, Vec<f32>, Vec<f32>)],
    name: &str,
) -> &'a (String, Vec<f32>, Vec<f32>) {
    grads
        .iter()
        .find(|(n, _, _)| n == name)
        .unwrap_or_else(|| panic!("gradiente '{name}' no encontrado"))
}

#[test]
fn gpu_tiny_forward_matches_cpu_reference() {
    let Some(ctx) = test_ctx(256) else { return };
    let cfg = tiny_cfg();
    let seed = 42;
    let w = weights_with_nonzero_b(&cfg, seed);
    let input: Vec<u32> = (0..cfg.seq_len as u32).map(|i| (i * 5 + 1) % cfg.vocab_size as u32).collect();
    let targets: Vec<u32> = (0..cfg.seq_len as u32)
        .map(|i| ((i + 1) * 7 + 2) % cfg.vocab_size as u32)
        .collect();
    // Una posición ignorada para ejercitar el enmascarado.
    let mut targets_masked = targets.clone();
    targets_masked[3] = u32::MAX;

    let (logits_ref, loss_ref) = tiny_forward(&cfg, &w, &input, Some(&targets));
    let (_logits_ref_m, loss_ref_m) = tiny_forward(&cfg, &w, &input, Some(&targets_masked));

    let mut arena = VramArena::with_budget(ctx.budget, &ctx.limits);
    let model = TinyModel::new(&ctx, &mut arena, cfg.clone()).expect("TinyModel::new");
    model.write_weights(&ctx.queue, &w).unwrap();

    let (logits_gpu, loss_gpu) = gpu_forward(&ctx, &model, &input, &targets);
    assert!(
        max_abs_diff(&logits_gpu, &logits_ref) < TOL,
        "logits diff {}",
        max_abs_diff(&logits_gpu, &logits_ref)
    );
    assert!(
        (loss_gpu - loss_ref.unwrap()).abs() < TOL,
        "loss gpu {loss_gpu} vs cpu {:?}",
        loss_ref.unwrap()
    );

    let (_, loss_gpu_m) = gpu_forward(&ctx, &model, &input, &targets_masked);
    assert!(
        (loss_gpu_m - loss_ref_m.unwrap()).abs() < TOL,
        "loss enmascarada gpu {loss_gpu_m} vs cpu {:?}",
        loss_ref_m.unwrap()
    );

    // Round-trip CPU -> GPU -> CPU de todos los pesos.
    let w_back = model.read_weights(&ctx).unwrap();
    assert!(max_abs_diff(&w_back.tok_emb, &w.tok_emb) < TOL);
    assert!(max_abs_diff(&w_back.lm_b, &w.lm_b) < TOL);
    for (a, b) in w_back.layers.iter().zip(&w.layers) {
        assert!(max_abs_diff(&a.wq, &b.wq) < TOL);
        assert!(max_abs_diff(&a.a_down, &b.a_down) < TOL);
        assert!(max_abs_diff(&a.b_up, &b.b_up) < TOL);
    }
}

#[test]
fn gpu_tiny_lora_gradients_match_finite_differences() {
    let Some(ctx) = test_ctx(256) else { return };
    let cfg = tiny_cfg();
    let seed = 7;
    let w = weights_with_nonzero_b(&cfg, seed);
    let input: Vec<u32> = (0..cfg.seq_len as u32).map(|i| (i * 3 + 2) % cfg.vocab_size as u32).collect();
    let targets: Vec<u32> = (0..cfg.seq_len as u32)
        .map(|i| ((i + 2) * 5 + 1) % cfg.vocab_size as u32)
        .collect();

    let mut arena = VramArena::with_budget(ctx.budget, &ctx.limits);
    let model = TinyModel::new(&ctx, &mut arena, cfg.clone()).expect("TinyModel::new");
    model.write_weights(&ctx.queue, &w).unwrap();
    model.write_input_ids(&ctx.queue, &input).unwrap();
    model.write_target_ids(&ctx.queue, &targets).unwrap();

    let mut enc = ctx.begin_commands();
    model.encode_step(&mut enc);
    ctx.submit(enc).unwrap();

    let grads = model.read_lora_grads(&ctx).unwrap();
    for (name, ga, gb) in &grads {
        assert!(ga.iter().all(|v| v.is_finite()), "{name}.a no finito");
        assert!(gb.iter().all(|v| v.is_finite()), "{name}.b no finito");
        assert!(
            ga.iter().any(|v| v.abs() > 1e-8),
            "{name}.a gradiente nulo inesperado"
        );
        assert!(
            gb.iter().any(|v| v.abs() > 1e-8),
            "{name}.b gradiente nulo inesperado"
        );
    }

    // (nombre, tensor "a"/"b", índice) — capas y proyecciones variadas.
    let checks: [(&str, char, usize); 7] = [
        ("layers.0.attn.wq", 'a', 3),
        ("layers.0.attn.wq", 'b', 5),
        ("layers.0.attn.wv", 'b', 9),
        ("layers.0.mlp.up", 'a', 17),
        ("layers.1.attn.wo", 'b', 11),
        ("layers.1.mlp.down", 'a', 2),
        ("lm_head", 'b', 13),
    ];

    for (name, which, idx) in checks {
        let entry = find_grad(&grads, name);
        let analytic = if which == 'a' { entry.1[idx] } else { entry.2[idx] };

        let mut wp = w.clone();
        let mut wm = w.clone();
        let (ga, gb) = if which == 'a' { (&mut wp, &mut wm) } else { (&mut wp, &mut wm) };
        let _ = (ga, gb);
        let apply = |w: &mut CpuTinyWeights, delta: f32| {
            if name == "lm_head" {
                let v = if which == 'a' { &mut w.lm_a } else { &mut w.lm_b };
                v[idx] += delta;
                return;
            }
            let rest = name.strip_prefix("layers.").unwrap();
            let (l_str, suffix) = rest.split_once('.').unwrap();
            let l: usize = l_str.parse().unwrap();
            let lw = &mut w.layers[l];
            macro_rules! pick {
                ($a:ident, $b:ident) => {
                    if which == 'a' { &mut lw.$a } else { &mut lw.$b }
                };
            }
            let v = match suffix {
                "attn.wq" => pick!(aq, bq),
                "attn.wk" => pick!(ak, bk),
                "attn.wv" => pick!(av, bv),
                "attn.wo" => pick!(ao, bo),
                "mlp.up" => pick!(a_up, b_up),
                "mlp.down" => pick!(a_down, b_down),
                other => panic!("sufijo desconocido {other}"),
            };
            v[idx] += delta;
        };
        let h = 1e-2f32;
        apply(&mut wp, h);
        apply(&mut wm, -h);
        let (_, lp) = tiny_forward(&cfg, &wp, &input, Some(&targets));
        let (_, lm) = tiny_forward(&cfg, &wm, &input, Some(&targets));
        let numeric = (lp.unwrap() - lm.unwrap()) / (2.0 * h);
        let err = (analytic - numeric).abs();
        let tol = 2e-3 + 0.05 * numeric.abs();
        assert!(
            err < tol,
            "{name}.{which}[{idx}]: analítico {analytic} vs numérico {numeric} (err {err}, tol {tol})"
        );
    }
}

#[test]
fn gpu_tiny_adamw_step_reduces_loss_and_checkpoint_roundtrips() {
    let Some(ctx) = test_ctx(256) else { return };
    let cfg = tiny_cfg();
    let mut arena = VramArena::with_budget(ctx.budget, &ctx.limits);
    let model = TinyModel::new(&ctx, &mut arena, cfg.clone()).expect("TinyModel::new");
    model.init_random(&ctx.queue, 1234);

    let input: Vec<u32> = (0..cfg.seq_len as u32)
        .map(|i| (i * 3 + 2) % cfg.vocab_size as u32)
        .collect();
    let targets: Vec<u32> = (0..cfg.seq_len as u32)
        .map(|i| ((i + 2) * 5 + 1) % cfg.vocab_size as u32)
        .collect();
    model.write_input_ids(&ctx.queue, &input).unwrap();
    model.write_target_ids(&ctx.queue, &targets).unwrap();

    let adam_cfg = AdamWConfig {
        lr: 1e-2,
        ..AdamWConfig::default()
    };
    let optim = AdamW::new(&ctx, &mut arena, adam_cfg, &model.trainable_pairs()).expect("AdamW::new");
    let stats_before = arena.stats();

    let (_, loss0) = gpu_forward(&ctx, &model, &input, &targets);
    for _ in 0..40 {
        let mut enc = ctx.begin_commands();
        model.encode_forward(&mut enc);
        model.encode_backward(&mut enc);
        optim.encode_step(&mut enc);
        ctx.submit(enc).unwrap();
    }
    let (_, loss1) = gpu_forward(&ctx, &model, &input, &targets);
    assert!(
        loss1 < loss0 * 0.85,
        "la pérdida no bajó lo suficiente: {loss0} -> {loss1}"
    );

    // Cero asignaciones de arena en el loop.
    let stats_after = arena.stats();
    assert_eq!(stats_before.allocations, stats_after.allocations);
    assert_eq!(stats_before.live_bytes, stats_after.live_bytes);

    // Checkpoint con pesos + estado AdamW + extra.
    let extra = serde_json::json!({"vocab": ["<pad>", "<unk>", "<eos>"], "nota": 7});
    let path = std::env::temp_dir().join(format!(
        "ra_lora_tiny_ckpt_{}.bin",
        std::process::id()
    ));
    save_checkpoint(&ctx, &model, Some(&optim), extra.clone(), &path).expect("save");

    let header: CheckpointHeader = read_checkpoint_header(&path).expect("header");
    assert_eq!(header.config, cfg);
    let adam_meta = header.adam.as_ref().expect("adam meta");
    assert_eq!(adam_meta.step, 40);
    assert_eq!(header.extra, extra);
    assert!(header.tensor("layers.0.attn.wq.a").is_some());
    assert!(header.tensor("adam.m.lm_head.b").is_some());
    assert!(header.tensor("adam.v.layers.1.mlp.down.a").is_some());

    let snap_before = optim.snapshot_state(&ctx).unwrap();
    let weights_before = model.read_weights(&ctx).unwrap();
    let (logits_before, _) = gpu_forward(&ctx, &model, &input, &targets);

    let mut arena2 = VramArena::with_budget(ctx.budget, &ctx.limits);
    let loaded = load_checkpoint(&ctx, &mut arena2, &path, true).expect("load");
    assert_eq!(loaded.config, cfg);
    assert_eq!(loaded.header.extra, extra);
    let loaded_opt = loaded.optimizer.as_ref().expect("optimizer cargado");
    let snap_after = loaded_opt.snapshot_state(&ctx).unwrap();
    assert_eq!(snap_after.step, 40);
    assert_eq!(snap_after.config.lr, snap_before.config.lr);
    for i in 0..snap_before.m.len() {
        assert!(max_abs_diff(&snap_after.m[i], &snap_before.m[i]) < 1e-7);
        assert!(max_abs_diff(&snap_after.v[i], &snap_before.v[i]) < 1e-7);
    }
    let weights_after = loaded.model.read_weights(&ctx).unwrap();
    assert!(max_abs_diff(&weights_before.lm_b, &weights_after.lm_b) < 1e-7);
    assert!(max_abs_diff(&weights_before.layers[0].wq, &weights_after.layers[0].wq) < 1e-7);

    let (logits_after, loss_after) = gpu_forward(&ctx, &loaded.model, &input, &targets);
    let (_, loss_before) = gpu_forward(&ctx, &model, &input, &targets);
    assert!(max_abs_diff(&logits_before, &logits_after) < 1e-4);
    assert!((loss_before - loss_after).abs() < 1e-4);

    let _ = std::fs::remove_file(&path);
}

#[test]
fn gpu_tiny_full_ft_base_gradients_match_finite_differences() {
    let Some(ctx) = test_ctx(256) else { return };
    let cfg = TinyModelConfig {
        full_ft: true,
        ..tiny_cfg()
    };
    let seed = 11;
    let w = weights_with_nonzero_b(&cfg, seed);
    let input: Vec<u32> = (0..cfg.seq_len as u32)
        .map(|i| (i * 3 + 2) % cfg.vocab_size as u32)
        .collect();
    let targets: Vec<u32> = (0..cfg.seq_len as u32)
        .map(|i| ((i + 2) * 5 + 1) % cfg.vocab_size as u32)
        .collect();

    let mut arena = VramArena::with_budget(ctx.budget, &ctx.limits);
    let model = TinyModel::new(&ctx, &mut arena, cfg.clone()).expect("TinyModel::new");
    model.write_weights(&ctx.queue, &w).unwrap();
    model.write_input_ids(&ctx.queue, &input).unwrap();
    model.write_target_ids(&ctx.queue, &targets).unwrap();

    let mut enc = ctx.begin_commands();
    model.encode_step(&mut enc);
    ctx.submit(enc).unwrap();
    let grads = model.read_trainable_grads(&ctx).unwrap();
    assert_eq!(grads.len(), model.trainable_names().len());

    let checks: [(&str, usize); 6] = [
        ("tok_emb", 3 * cfg.d_model + 5),
        ("layers.0.norm1.gamma", 4),
        ("layers.0.attn.wq.w", 17),
        ("layers.1.mlp.down.w", 9),
        ("norm_f.gamma", 7),
        ("lm_head.w", 13),
    ];
    let apply = |w: &mut CpuTinyWeights, name: &str, idx: usize, delta: f32| {
        match name {
            "tok_emb" => w.tok_emb[idx] += delta,
            "norm_f.gamma" => w.norm_f[idx] += delta,
            "lm_head.w" => w.lm_w[idx] += delta,
            _ => {
                let rest = name.strip_prefix("layers.").unwrap();
                let (l_str, suffix) = rest.split_once('.').unwrap();
                let l: usize = l_str.parse().unwrap();
                let lw = &mut w.layers[l];
                match suffix {
                    "norm1.gamma" => lw.norm1[idx] += delta,
                    "norm2.gamma" => lw.norm2[idx] += delta,
                    "attn.wq.w" => lw.wq[idx] += delta,
                    "attn.wk.w" => lw.wk[idx] += delta,
                    "attn.wv.w" => lw.wv[idx] += delta,
                    "attn.wo.w" => lw.wo[idx] += delta,
                    "mlp.up.w" => lw.w_up[idx] += delta,
                    "mlp.down.w" => lw.w_down[idx] += delta,
                    other => panic!("sufijo desconocido {other}"),
                }
            }
        }
    };
    for (name, idx) in checks {
        let analytic = grads
            .iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("gradiente '{name}' no encontrado"))
            .1[idx];
        let h = 1e-2f32;
        let mut wp = w.clone();
        let mut wm = w.clone();
        apply(&mut wp, name, idx, h);
        apply(&mut wm, name, idx, -h);
        let (_, lp) = tiny_forward(&cfg, &wp, &input, Some(&targets));
        let (_, lm) = tiny_forward(&cfg, &wm, &input, Some(&targets));
        let numeric = (lp.unwrap() - lm.unwrap()) / (2.0 * h);
        let err = (analytic - numeric).abs();
        let tol = 2e-3 + 0.05 * numeric.abs();
        assert!(
            err < tol,
            "{name}[{idx}]: analítico {analytic} vs numérico {numeric} (err {err}, tol {tol})"
        );
    }
}

#[test]
fn gpu_tiny_full_ft_trains_zero_alloc_and_checkpoint_roundtrips() {
    let Some(ctx) = test_ctx(256) else { return };
    let cfg = TinyModelConfig {
        full_ft: true,
        ..tiny_cfg()
    };
    let mut arena = VramArena::with_budget(ctx.budget, &ctx.limits);
    let model = TinyModel::new(&ctx, &mut arena, cfg.clone()).expect("TinyModel::new full_ft");
    model.init_random(&ctx.queue, 1234);

    let input: Vec<u32> = (0..cfg.seq_len as u32)
        .map(|i| (i * 3 + 2) % cfg.vocab_size as u32)
        .collect();
    let targets: Vec<u32> = (0..cfg.seq_len as u32)
        .map(|i| ((i + 2) * 5 + 1) % cfg.vocab_size as u32)
        .collect();
    model.write_input_ids(&ctx.queue, &input).unwrap();
    model.write_target_ids(&ctx.queue, &targets).unwrap();

    let adam_cfg = AdamWConfig {
        lr: 1e-2,
        ..AdamWConfig::default()
    };
    let optim = AdamW::new(&ctx, &mut arena, adam_cfg, &model.trainable_pairs())
        .expect("AdamW::new full_ft");
    assert_eq!(
        optim.num_tensors(),
        model.trainable_names().len(),
        "AdamW debe gestionar todos los tensores entrenables"
    );
    let stats_before = arena.stats();
    let weights_before = model.read_weights(&ctx).unwrap();
    let (_, loss0) = gpu_forward(&ctx, &model, &input, &targets);

    for _ in 0..40 {
        let mut enc = ctx.begin_commands();
        model.encode_forward(&mut enc);
        model.encode_backward(&mut enc);
        optim.encode_step(&mut enc);
        ctx.submit(enc).unwrap();
    }
    let (_, loss1) = gpu_forward(&ctx, &model, &input, &targets);
    assert!(
        loss1 < loss0 * 0.85,
        "la pérdida full-ft no bajó lo suficiente: {loss0} -> {loss1}"
    );

    // Cero asignaciones de arena en el loop.
    let stats_after = arena.stats();
    assert_eq!(stats_before.allocations, stats_after.allocations);
    assert_eq!(stats_before.live_bytes, stats_after.live_bytes);

    // Se actualizaron pesos base, embeddings y γ (no sólo LoRA).
    let weights_after_train = model.read_weights(&ctx).unwrap();
    assert!(max_abs_diff(&weights_before.tok_emb, &weights_after_train.tok_emb) > 1e-6);
    assert!(max_abs_diff(&weights_before.lm_w, &weights_after_train.lm_w) > 1e-6);
    assert!(max_abs_diff(&weights_before.norm_f, &weights_after_train.norm_f) > 1e-6);
    assert!(max_abs_diff(&weights_before.layers[0].wq, &weights_after_train.layers[0].wq) > 1e-6);
    assert!(max_abs_diff(&weights_before.layers[0].norm1, &weights_after_train.layers[0].norm1) > 1e-6);

    // Checkpoint con pesos + estado AdamW de todos los tensores.
    let extra = serde_json::json!({"vocab": ["<pad>", "<unk>", "<eos>"], "full_ft": true});
    let path = std::env::temp_dir().join(format!(
        "ra_lora_tiny_full_ft_ckpt_{}.bin",
        std::process::id()
    ));
    save_checkpoint(&ctx, &model, Some(&optim), extra.clone(), &path).expect("save");
    let header: CheckpointHeader = read_checkpoint_header(&path).expect("header");
    assert_eq!(header.config, cfg);
    assert!(header.config.full_ft);
    assert_eq!(header.adam.as_ref().unwrap().step, 40);
    assert!(header.tensor("adam.m.tok_emb").is_some());
    assert!(header.tensor("adam.m.layers.0.attn.wq.w").is_some());
    assert!(header.tensor("adam.m.norm_f.gamma").is_some());
    assert!(header.tensor("adam.m.lm_head.w").is_some());
    assert!(header.tensor("adam.v.layers.1.norm2.gamma").is_some());

    let snap_before = optim.snapshot_state(&ctx).unwrap();
    let (logits_before, loss_before) = gpu_forward(&ctx, &model, &input, &targets);

    let mut arena2 = VramArena::with_budget(ctx.budget, &ctx.limits);
    let loaded = load_checkpoint(&ctx, &mut arena2, &path, true).expect("load");
    assert_eq!(loaded.config, cfg);
    let loaded_opt = loaded.optimizer.as_ref().expect("optimizer cargado");
    let snap_after = loaded_opt.snapshot_state(&ctx).unwrap();
    assert_eq!(snap_after.step, 40);
    for i in 0..snap_before.m.len() {
        assert!(max_abs_diff(&snap_after.m[i], &snap_before.m[i]) < 1e-7);
        assert!(max_abs_diff(&snap_after.v[i], &snap_before.v[i]) < 1e-7);
    }
    let weights_loaded = loaded.model.read_weights(&ctx).unwrap();
    assert!(max_abs_diff(&weights_loaded.tok_emb, &weights_after_train.tok_emb) < 1e-7);
    assert!(max_abs_diff(&weights_loaded.lm_w, &weights_after_train.lm_w) < 1e-7);
    assert!(max_abs_diff(&weights_loaded.layers[0].wq, &weights_after_train.layers[0].wq) < 1e-7);
    assert!(max_abs_diff(&weights_loaded.norm_f, &weights_after_train.norm_f) < 1e-7);

    let (logits_after, loss_after) = gpu_forward(&ctx, &loaded.model, &input, &targets);
    assert!(max_abs_diff(&logits_before, &logits_after) < 1e-4);
    assert!((loss_before - loss_after).abs() < 1e-4);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn gpu_tiny_kv_cache_matches_forward_and_decode_is_zero_alloc() {
    let Some(ctx) = test_ctx(256) else { return };
    let cfg = tiny_cfg();
    let seed = 42;
    let w = weights_with_nonzero_b(&cfg, seed);
    let prompt_len = 5usize;
    assert!(prompt_len < cfg.seq_len);
    let input: Vec<u32> = (0..cfg.seq_len as u32)
        .map(|i| (i * 5 + 3) % cfg.vocab_size as u32)
        .collect();
    let targets: Vec<u32> = (0..cfg.seq_len as u32)
        .map(|i| ((i + 3) * 7 + 1) % cfg.vocab_size as u32)
        .collect();

    let mut arena = VramArena::with_budget(ctx.budget, &ctx.limits);
    let model = TinyModel::new_inference(&ctx, &mut arena, cfg.clone()).expect("TinyModel::new_inference");
    assert!(model.has_kv_cache());
    assert_eq!(
        model.kv_cache_bytes(),
        (cfg.n_layers * 2 * cfg.seq_len * cfg.d_model * 4) as u64
    );
    model.write_weights(&ctx.queue, &w).unwrap();

    // Referencia: forward completo sin caché sobre la secuencia completa.
    let (full_logits, _) = gpu_forward(&ctx, &model, &input, &targets);
    let stats_init = arena.stats();

    // Prefill del prompt: logits de la última posición del prompt.
    let pre_logits = model.prefill(&ctx, &input[..prompt_len]).unwrap();
    let v = cfg.vocab_size;
    let ref_row = &full_logits[(prompt_len - 1) * v..prompt_len * v];
    let diff = max_abs_diff(&pre_logits, ref_row);
    assert!(diff < 1e-3, "prefill diff {diff}");
    let stats_after_prefill = arena.stats();
    assert_eq!(stats_after_prefill.allocations, stats_init.allocations);
    assert_eq!(stats_after_prefill.live_bytes, stats_init.live_bytes);

    // Decode token a token: cada paso atiende al caché y coincide con forward.
    for pos in prompt_len..cfg.seq_len {
        let row = model.decode_step(&ctx, input[pos], pos).unwrap();
        let stats = arena.stats();
        assert_eq!(
            stats.allocations, stats_after_prefill.allocations,
            "decode_step pos {pos} asignó buffers en la arena"
        );
        assert_eq!(stats.live_bytes, stats_after_prefill.live_bytes);
        let ref_row = &full_logits[pos * v..(pos + 1) * v];
        let diff = max_abs_diff(&row, ref_row);
        assert!(diff < 1e-3, "decode pos {pos}: diff {diff}");
    }

    // En modo entrenamiento no se asigna KV-cache.
    let mut train_arena = VramArena::with_budget(ctx.budget, &ctx.limits);
    let train_model = TinyModel::new(&ctx, &mut train_arena, cfg.clone()).expect("TinyModel::new");
    assert!(!train_model.has_kv_cache());
    assert_eq!(train_model.kv_cache_bytes(), 0);
}
