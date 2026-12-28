//! Tests GPU de los kernels nuevos (`rmsnorm`, `attention`, `elementwise`,
//! `loss`) contra la referencia CPU `f32`.
//!
//! Se omiten si no hay adaptador Vulkan (`EngineError::NoAdapter`).

use crate::memory::read_buffer_f32;
use crate::rng::Rng;
use crate::tiny_model::{self, test_env, AttnParams, LossParams, RmsParams, RopeParams};

const TOL: f32 = 1e-4;

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn upload(env: &mut tiny_model::TestEnv, label: &str, data: &[f32]) -> wgpu::Buffer {
    let buf = env
        .arena
        .alloc_f32(
            &env.ctx.device,
            label,
            data.len(),
            wgpu::BufferUsages::COPY_DST,
        )
        .unwrap();
    env.ctx
        .queue
        .write_buffer(&buf, 0, bytemuck::cast_slice(data));
    buf
}

fn upload_u32(env: &mut tiny_model::TestEnv, label: &str, data: &[u32]) -> wgpu::Buffer {
    let buf = env
        .arena
        .alloc(
            &env.ctx.device,
            label,
            (data.len() as u64) * 4,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        )
        .unwrap();
    env.ctx
        .queue
        .write_buffer(&buf, 0, bytemuck::cast_slice(data));
    buf
}

fn upload_struct<T: bytemuck::Pod>(env: &mut tiny_model::TestEnv, label: &str, v: &T) -> wgpu::Buffer {
    let buf = env
        .arena
        .alloc(
            &env.ctx.device,
            label,
            std::mem::size_of::<T>() as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        )
        .unwrap();
    env.ctx
        .queue
        .write_buffer(&buf, 0, bytemuck::bytes_of(v));
    buf
}

fn scratch(env: &mut tiny_model::TestEnv, label: &str, n: usize) -> wgpu::Buffer {
    env.arena
        .alloc_f32(&env.ctx.device, label, n, wgpu::BufferUsages::empty())
        .unwrap()
}

#[test]
fn gpu_rmsnorm_fwd_bwd_matches_reference() {
    let Some(mut env) = test_env() else { return };
    let (rows, dim, eps) = (5usize, 96usize, 1e-5f32);
    let mut rng = Rng::new(7);
    let x: Vec<f32> = (0..rows * dim).map(|_| rng.uniform(-1.5, 1.5)).collect();
    let gamma: Vec<f32> = (0..dim).map(|_| rng.uniform(0.5, 1.5)).collect();
    let dy: Vec<f32> = (0..rows * dim).map(|_| rng.uniform(-1.0, 1.0)).collect();

    let (y_ref, inv_ref) =
        crate::reference_transformer::rmsnorm_fwd(&x, &gamma, rows, dim, eps);
    let dx_ref = crate::reference_transformer::rmsnorm_bwd_dx(&x, &gamma, &dy, &inv_ref, rows, dim);
    let dg_ref = crate::reference_transformer::rmsnorm_bwd_dgamma(&x, &dy, &inv_ref, rows, dim);

    let bx = upload(&mut env, "x", &x);
    let bg = upload(&mut env, "g", &gamma);
    let bdy = upload(&mut env, "dy", &dy);
    let by = scratch(&mut env, "y", rows * dim);
    let binv = scratch(&mut env, "inv", rows);
    let bdx = scratch(&mut env, "dx", rows * dim);
    let bdg = scratch(&mut env, "dg", dim);
    let params = upload_struct(
        &mut env,
        "p",
        &RmsParams {
            rows: rows as u32,
            dim: dim as u32,
            eps,
            pad: 0,
        },
    );

    let fwd = tiny_model::call_rms_fwd(&mut env, &bx, &bg, &by, &binv, &params, rows);
    let bwd = tiny_model::call_rms_bwd(&env, &bx, &bg, &bdy, &binv, &bdx, &params, rows);
    let dg = tiny_model::call_rms_dgamma(&env, &bx, &bdy, &binv, &bdg, &params, dim);
    tiny_model::run_calls(&env.ctx, &[&fwd, &bwd, &dg]);

    let y = read_buffer_f32(&env.ctx, &by, rows * dim).unwrap();
    let inv = read_buffer_f32(&env.ctx, &binv, rows).unwrap();
    let dx = read_buffer_f32(&env.ctx, &bdx, rows * dim).unwrap();
    let dgv = read_buffer_f32(&env.ctx, &bdg, dim).unwrap();

    assert!(max_abs_diff(&y, &y_ref) < TOL, "y diff {}", max_abs_diff(&y, &y_ref));
    assert!(max_abs_diff(&inv, &inv_ref) < TOL);
    assert!(max_abs_diff(&dx, &dx_ref) < TOL, "dx diff {}", max_abs_diff(&dx, &dx_ref));
    assert!(max_abs_diff(&dgv, &dg_ref) < TOL, "dg diff {}", max_abs_diff(&dgv, &dg_ref));
}

#[test]
fn gpu_rope_attention_and_gelu_match_reference() {
    let Some(mut env) = test_env() else { return };
    let (t, heads, hd) = (9usize, 2usize, 8usize);
    let d = heads * hd;
    let mut rng = Rng::new(11);
    let mk = |rng: &mut Rng, n: usize, s: f32| -> Vec<f32> {
        (0..n).map(|_| rng.uniform(-s, s)).collect()
    };
    let q0 = mk(&mut rng, t * d, 0.8);
    let k0 = mk(&mut rng, t * d, 0.8);
    let v0 = mk(&mut rng, t * d, 0.8);
    let d_o = mk(&mut rng, t * d, 0.8);

    let (cos, sin) = crate::reference_transformer::rope_tables(t, hd, 10_000.0);
    let mut q_ref = q0.clone();
    let mut k_ref = k0.clone();
    crate::reference_transformer::rope_apply_inplace(&mut q_ref, t, heads, hd, &cos, &sin, false);
    crate::reference_transformer::rope_apply_inplace(&mut k_ref, t, heads, hd, &cos, &sin, false);
    let (o_ref, p_ref) = crate::reference_transformer::attention_fwd(&q_ref, &k_ref, &v0, t, heads, hd);
    let (dq_rot_ref, dk_rot_ref, dv_ref) =
        crate::reference_transformer::attention_bwd(&q_ref, &k_ref, &v0, &d_o, &p_ref, t, heads, hd);
    let mut dq_ref = dq_rot_ref.clone();
    let mut dk_ref = dk_rot_ref.clone();
    crate::reference_transformer::rope_apply_inplace(&mut dq_ref, t, heads, hd, &cos, &sin, true);
    crate::reference_transformer::rope_apply_inplace(&mut dk_ref, t, heads, hd, &cos, &sin, true);

    let bq = upload(&mut env, "q", &q0);
    let bk = upload(&mut env, "k", &k0);
    let bv = upload(&mut env, "v", &v0);
    let bcos = upload(&mut env, "cos", &cos);
    let bsin = upload(&mut env, "sin", &sin);
    let bp = scratch(&mut env, "p", heads * t * t);
    let bo = scratch(&mut env, "o", t * d);
    let bdo = upload(&mut env, "do", &d_o);
    let bds = scratch(&mut env, "ds", heads * t * t);
    let bdq = scratch(&mut env, "dq", t * d);
    let bdk = scratch(&mut env, "dk", t * d);
    let bdv = scratch(&mut env, "dv", t * d);

    let rope_p = upload_struct(
        &mut env,
        "rope_p",
        &RopeParams {
            rows: t as u32,
            n_heads: heads as u32,
            head_dim: hd as u32,
            half: (hd / 2) as u32,
            pos_offset: 0,
        },
    );
    let attn_p = upload_struct(
        &mut env,
        "attn_p",
        &AttnParams {
            t: t as u32,
            n_heads: heads as u32,
            head_dim: hd as u32,
            scale: 1.0 / (hd as f32).sqrt(),
            pos_offset: 0,
        },
    );

    let pairs = t * heads * (hd / 2);
    let rope_q = tiny_model::call_rope(&env, true, &bq, &bcos, &bsin, &rope_p, pairs);
    let rope_k = tiny_model::call_rope(&env, true, &bk, &bcos, &bsin, &rope_p, pairs);
    let af = tiny_model::call_attn_fwd(&env, &bq, &bk, &bv, &bp, &bo, &attn_p, t, heads);
    tiny_model::run_calls(&env.ctx, &[&rope_q, &rope_k, &af]);

    let q_gpu = read_buffer_f32(&env.ctx, &bq, t * d).unwrap();
    let k_gpu = read_buffer_f32(&env.ctx, &bk, t * d).unwrap();
    let o_gpu = read_buffer_f32(&env.ctx, &bo, t * d).unwrap();
    let p_gpu = read_buffer_f32(&env.ctx, &bp, heads * t * t).unwrap();
    assert!(max_abs_diff(&q_gpu, &q_ref) < TOL, "q diff {}", max_abs_diff(&q_gpu, &q_ref));
    assert!(max_abs_diff(&k_gpu, &k_ref) < TOL, "k diff {}", max_abs_diff(&k_gpu, &k_ref));
    assert!(max_abs_diff(&o_gpu, &o_ref) < TOL, "o diff {}", max_abs_diff(&o_gpu, &o_ref));
    assert!(max_abs_diff(&p_gpu, &p_ref) < TOL, "p diff {}", max_abs_diff(&p_gpu, &p_ref));

    let dq = tiny_model::call_attn_dq(&env, &bdo, &bk, &bv, &bp, &bds, &bdq, &attn_p, t, heads);
    let dkv = tiny_model::call_attn_dkv(&env, &bq, &bdo, &bp, &bds, &bdk, &bdv, &attn_p, t, heads);
    let rq = tiny_model::call_rope(&env, false, &bdq, &bcos, &bsin, &rope_p, pairs);
    let rk = tiny_model::call_rope(&env, false, &bdk, &bcos, &bsin, &rope_p, pairs);
    tiny_model::run_calls(&env.ctx, &[&dq, &dkv, &rq, &rk]);

    let dq_gpu = read_buffer_f32(&env.ctx, &bdq, t * d).unwrap();
    let dk_gpu = read_buffer_f32(&env.ctx, &bdk, t * d).unwrap();
    let dv_gpu = read_buffer_f32(&env.ctx, &bdv, t * d).unwrap();
    assert!(max_abs_diff(&dq_gpu, &dq_ref) < TOL, "dq diff {}", max_abs_diff(&dq_gpu, &dq_ref));
    assert!(max_abs_diff(&dk_gpu, &dk_ref) < TOL, "dk diff {}", max_abs_diff(&dk_gpu, &dk_ref));
    assert!(max_abs_diff(&dv_gpu, &dv_ref) < TOL, "dv diff {}", max_abs_diff(&dv_gpu, &dv_ref));

    // GELU fwd/bwd y elementwise.
    let x = mk(&mut rng, 130, 2.0);
    let dyv = mk(&mut rng, 130, 1.0);
    let gelu_ref = crate::reference_transformer::gelu_fwd(&x);
    let gelu_dx_ref = crate::reference_transformer::gelu_bwd(&x, &dyv);
    let bx = upload(&mut env, "gx", &x);
    let bdyv = upload(&mut env, "gdy", &dyv);
    let bgy = scratch(&mut env, "gy", x.len());
    let bgdx = scratch(&mut env, "gdx", x.len());
    let gf = tiny_model::call_gelu_fwd(&mut env, &bx, &bgy, x.len());
    let gb = tiny_model::call_gelu_bwd(&mut env, &bx, &bdyv, &bgdx, x.len());
    tiny_model::run_calls(&env.ctx, &[&gf, &gb]);
    let gy = read_buffer_f32(&env.ctx, &bgy, x.len()).unwrap();
    let gdx = read_buffer_f32(&env.ctx, &bgdx, x.len()).unwrap();
    assert!(max_abs_diff(&gy, &gelu_ref) < TOL, "gelu diff {}", max_abs_diff(&gy, &gelu_ref));
    assert!(max_abs_diff(&gdx, &gelu_dx_ref) < TOL, "gelu dx diff {}", max_abs_diff(&gdx, &gelu_dx_ref));

    let a = mk(&mut rng, 130, 1.0);
    let b = mk(&mut rng, 130, 1.0);
    let ba = upload(&mut env, "a", &a);
    let bb = upload(&mut env, "b", &b);
    let bsum = scratch(&mut env, "sum", 130);
    let bdst = upload(&mut env, "dst", &a);
    let bcp = scratch(&mut env, "cp", 130);
    let c_add = tiny_model::call_add(&mut env, &ba, &bb, &bsum, 130);
    let c_aa = tiny_model::call_add_assign(&mut env, &bb, &bdst, 130);
    let c_cp = tiny_model::call_copy(&mut env, &ba, &bcp, 130);
    tiny_model::run_calls(&env.ctx, &[&c_add, &c_aa, &c_cp]);
    let sum = read_buffer_f32(&env.ctx, &bsum, 130).unwrap();
    let dst = read_buffer_f32(&env.ctx, &bdst, 130).unwrap();
    let cp = read_buffer_f32(&env.ctx, &bcp, 130).unwrap();
    for i in 0..130 {
        assert!((sum[i] - (a[i] + b[i])).abs() < TOL);
        assert!((dst[i] - (a[i] + b[i])).abs() < TOL);
        assert!((cp[i] - a[i]).abs() < TOL);
    }
}

#[test]
fn gpu_cross_entropy_matches_reference() {
    let Some(mut env) = test_env() else { return };
    let (tokens, vocab) = (7usize, 130usize);
    let mut rng = Rng::new(19);
    let logits: Vec<f32> = (0..tokens * vocab).map(|_| rng.uniform(-2.0, 2.0)).collect();
    let targets: Vec<u32> = vec![3, 129, u32::MAX, 0, 77, 12, 64];

    let (per_ref, mean_ref) =
        crate::reference_transformer::cross_entropy_fwd(&logits, &targets, tokens, vocab);
    let d_ref = crate::reference_transformer::cross_entropy_bwd(&logits, &targets, tokens, vocab);

    let bl = upload(&mut env, "logits", &logits);
    let bt = upload_u32(&mut env, "targets", &targets);
    let bper = scratch(&mut env, "per", tokens);
    let bmean = scratch(&mut env, "mean", 1);
    let bd = scratch(&mut env, "dlogits", tokens * vocab);
    let params = upload_struct(
        &mut env,
        "p",
        &LossParams {
            tokens: tokens as u32,
            vocab: vocab as u32,
            inv_tokens: 1.0 / tokens as f32,
            pad: 0,
        },
    );
    let cf = tiny_model::call_ce_fwd(&env, &bl, &bt, &bper, &params, tokens);
    let lr = tiny_model::call_loss_reduce(&env, &bper, &bmean, &params);
    let cb = tiny_model::call_ce_bwd(&env, &bl, &bt, &bd, &params, tokens);
    tiny_model::run_calls(&env.ctx, &[&cf, &lr, &cb]);

    let per = read_buffer_f32(&env.ctx, &bper, tokens).unwrap();
    let mean = read_buffer_f32(&env.ctx, &bmean, 1).unwrap()[0];
    let d = read_buffer_f32(&env.ctx, &bd, tokens * vocab).unwrap();
    assert!(max_abs_diff(&per, &per_ref) < TOL, "per diff {}", max_abs_diff(&per, &per_ref));
    assert!((mean - mean_ref).abs() < TOL, "mean {mean} vs {mean_ref}");
    assert!(max_abs_diff(&d, &d_ref) < TOL, "dlogits diff {}", max_abs_diff(&d, &d_ref));
}
