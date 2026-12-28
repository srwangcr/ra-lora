//! Referencia CPU en `f32` de los kernels del Transformer mínimo y forward
//! completo de [`crate::tiny_model::TinyModel`].
//!
//! Cada función espeja la matemática de los shaders WGSL nuevos
//! (`rmsnorm.wgsl`, `attention.wgsl`, `elementwise.wgsl`, `loss.wgsl`). Se usa
//! en tests de CPU (diferencias finitas) y en tests GPU (comparación < 1e-4).

use crate::rng::Rng;
use crate::tiny_model::TinyModelConfig;

// ---------------------------------------------------------------------------
// RMSNorm
// ---------------------------------------------------------------------------

/// `y[t,i] = x[t,i] * inv_rms[t] * gamma[i]`, `inv_rms = 1/sqrt(mean(x²)+eps)`.
pub fn rmsnorm_fwd(
    x: &[f32],
    gamma: &[f32],
    rows: usize,
    dim: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    assert_eq!(x.len(), rows * dim);
    assert_eq!(gamma.len(), dim);
    let mut y = vec![0.0f32; rows * dim];
    let mut inv = vec![0.0f32; rows];
    for t in 0..rows {
        let row = &x[t * dim..(t + 1) * dim];
        let mean_sq = row.iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let inv_rms = 1.0 / (mean_sq + eps).sqrt();
        inv[t] = inv_rms;
        for i in 0..dim {
            y[t * dim + i] = row[i] * inv_rms * gamma[i];
        }
    }
    (y, inv)
}

/// Gradiente respecto a `x` de RMSNorm (γ congelado).
pub fn rmsnorm_bwd_dx(
    x: &[f32],
    gamma: &[f32],
    dy: &[f32],
    inv_rms: &[f32],
    rows: usize,
    dim: usize,
) -> Vec<f32> {
    assert_eq!(x.len(), rows * dim);
    assert_eq!(dy.len(), rows * dim);
    let mut dx = vec![0.0f32; rows * dim];
    for t in 0..rows {
        let inv = inv_rms[t];
        let xr = &x[t * dim..(t + 1) * dim];
        let dyr = &dy[t * dim..(t + 1) * dim];
        let mut dot = 0.0f32;
        for i in 0..dim {
            dot += gamma[i] * dyr[i] * xr[i];
        }
        let coeff = inv * inv * inv * dot / dim as f32;
        for i in 0..dim {
            dx[t * dim + i] = inv * gamma[i] * dyr[i] - coeff * xr[i];
        }
    }
    dx
}

/// Gradiente respecto a `gamma` de RMSNorm.
pub fn rmsnorm_bwd_dgamma(
    x: &[f32],
    dy: &[f32],
    inv_rms: &[f32],
    rows: usize,
    dim: usize,
) -> Vec<f32> {
    let mut dg = vec![0.0f32; dim];
    for t in 0..rows {
        let inv = inv_rms[t];
        for i in 0..dim {
            dg[i] += dy[t * dim + i] * x[t * dim + i] * inv;
        }
    }
    dg
}

// ---------------------------------------------------------------------------
// RoPE
// ---------------------------------------------------------------------------

/// Tabla `cos`/`sin` de forma `[seq_len, head_dim/2]`.
pub fn rope_tables(seq_len: usize, head_dim: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    assert!(head_dim % 2 == 0, "head_dim debe ser par para RoPE");
    let half = head_dim / 2;
    let mut cos = vec![0.0f32; seq_len * half];
    let mut sin = vec![0.0f32; seq_len * half];
    for pos in 0..seq_len {
        for i in 0..half {
            let freq = theta.powf(-2.0 * i as f32 / head_dim as f32);
            let angle = pos as f32 * freq;
            cos[pos * half + i] = angle.cos();
            sin[pos * half + i] = angle.sin();
        }
    }
    (cos, sin)
}

/// Aplica (o invierte, `inverse = true`) RoPE in-place sobre `[rows, n_heads*head_dim]`.
pub fn rope_apply_inplace(
    x: &mut [f32],
    rows: usize,
    n_heads: usize,
    head_dim: usize,
    cos: &[f32],
    sin: &[f32],
    inverse: bool,
) {
    let half = head_dim / 2;
    assert_eq!(x.len(), rows * n_heads * head_dim);
    assert_eq!(cos.len(), rows * half);
    for pos in 0..rows {
        for h in 0..n_heads {
            let base = (pos * n_heads + h) * head_dim;
            for i in 0..half {
                let c = cos[pos * half + i];
                let s = sin[pos * half + i];
                let x0 = x[base + i];
                let x1 = x[base + i + half];
                if inverse {
                    x[base + i] = x0 * c + x1 * s;
                    x[base + i + half] = -x0 * s + x1 * c;
                } else {
                    x[base + i] = x0 * c - x1 * s;
                    x[base + i + half] = x0 * s + x1 * c;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Atención causal
// ---------------------------------------------------------------------------

fn head_offset(t: usize, n_heads: usize, head_dim: usize, h: usize, d: usize) -> usize {
    t * n_heads * head_dim + h * head_dim + d
}

/// Atención causal multi-cabeza. `q,k,v,o` tienen forma `[T, n_heads*head_dim]`;
/// `p` tiene forma `[n_heads, T, T]`.
pub fn attention_fwd(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    t: usize,
    n_heads: usize,
    head_dim: usize,
) -> (Vec<f32>, Vec<f32>) {
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut o = vec![0.0f32; t * n_heads * head_dim];
    let mut p = vec![0.0f32; n_heads * t * t];
    let mut scores = vec![0.0f32; t];
    for h in 0..n_heads {
        for i in 0..t {
            // scores[j] para j <= i; resto -inf.
            let mut max = f32::NEG_INFINITY;
            for j in 0..t {
                if j <= i {
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q[head_offset(i, n_heads, head_dim, h, d)]
                            * k[head_offset(j, n_heads, head_dim, h, d)];
                    }
                    scores[j] = dot * scale;
                    max = max.max(scores[j]);
                } else {
                    scores[j] = f32::NEG_INFINITY;
                }
            }
            let mut sum = 0.0f32;
            for j in 0..=i {
                let e = (scores[j] - max).exp();
                scores[j] = e;
                sum += e;
            }
            let inv = 1.0 / sum;
            for j in 0..t {
                let prob = if j <= i { scores[j] * inv } else { 0.0 };
                p[(h * t + i) * t + j] = prob;
                if j <= i {
                    for d in 0..head_dim {
                        o[head_offset(i, n_heads, head_dim, h, d)] +=
                            prob * v[head_offset(j, n_heads, head_dim, h, d)];
                    }
                }
            }
        }
    }
    (o, p)
}

/// Backward de la atención causal. Devuelve `(dq, dk, dv)`.
pub fn attention_bwd(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    d_o: &[f32],
    p: &[f32],
    t: usize,
    n_heads: usize,
    head_dim: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut dq = vec![0.0f32; t * n_heads * head_dim];
    let mut dk = vec![0.0f32; t * n_heads * head_dim];
    let mut dv = vec![0.0f32; t * n_heads * head_dim];
    let mut dp = vec![0.0f32; t];
    let mut ds = vec![0.0f32; t];
    for h in 0..n_heads {
        // dV[j] = sum_i P[i,j] dO[i]
        for j in 0..t {
            for i in j..t {
                let prob = p[(h * t + i) * t + j];
                for d in 0..head_dim {
                    dv[head_offset(j, n_heads, head_dim, h, d)] +=
                        prob * d_o[head_offset(i, n_heads, head_dim, h, d)];
                }
            }
        }
        // Por fila i: dS[i,j] y dQ[i].
        for i in 0..t {
            let mut row_dot = 0.0f32;
            for j in 0..=i {
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += d_o[head_offset(i, n_heads, head_dim, h, d)]
                        * v[head_offset(j, n_heads, head_dim, h, d)];
                }
                dp[j] = dot;
                row_dot += p[(h * t + i) * t + j] * dot;
            }
            for j in 0..t {
                ds[j] = if j <= i {
                    p[(h * t + i) * t + j] * (dp[j] - row_dot)
                } else {
                    0.0
                };
            }
            for j in 0..=i {
                for d in 0..head_dim {
                    dq[head_offset(i, n_heads, head_dim, h, d)] +=
                        ds[j] * scale * k[head_offset(j, n_heads, head_dim, h, d)];
                    dk[head_offset(j, n_heads, head_dim, h, d)] +=
                        ds[j] * scale * q[head_offset(i, n_heads, head_dim, h, d)];
                }
            }
        }
    }
    (dq, dk, dv)
}

// ---------------------------------------------------------------------------
// GELU (aproximación tanh)
// ---------------------------------------------------------------------------

const GELU_C: f32 = 0.797_884_6; // sqrt(2/pi)
const GELU_K: f32 = 0.044_715;

pub fn gelu_fwd(x: &[f32]) -> Vec<f32> {
    x.iter()
        .map(|&v| {
            let u = GELU_C * (v + GELU_K * v * v * v);
            0.5 * v * (1.0 + u.tanh())
        })
        .collect()
}

pub fn gelu_bwd(x: &[f32], dy: &[f32]) -> Vec<f32> {
    x.iter()
        .zip(dy.iter())
        .map(|(&v, &g)| {
            let u = GELU_C * (v + GELU_K * v * v * v);
            let t = u.tanh();
            let du = GELU_C * (1.0 + 3.0 * GELU_K * v * v);
            g * (0.5 * (1.0 + t) + 0.5 * v * (1.0 - t * t) * du)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Cross-entropy
// ---------------------------------------------------------------------------

/// `targets[t] == u32::MAX` marca posición ignorada (pérdida 0).
pub const IGNORE_TARGET: u32 = u32::MAX;

/// Pérdida por token y pérdida media (media sobre `tokens`, ignorados = 0).
pub fn cross_entropy_fwd(logits: &[f32], targets: &[u32], tokens: usize, vocab: usize) -> (Vec<f32>, f32) {
    assert_eq!(logits.len(), tokens * vocab);
    assert_eq!(targets.len(), tokens);
    let mut per_token = vec![0.0f32; tokens];
    let mut sum = 0.0f32;
    for t in 0..tokens {
        let target = targets[t];
        if target == IGNORE_TARGET {
            continue;
        }
        let row = &logits[t * vocab..(t + 1) * vocab];
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum_exp: f32 = row.iter().map(|v| (v - max).exp()).sum();
        let loss = (max + sum_exp.ln()) - row[(target as usize).min(vocab - 1)];
        let loss = if (target as usize) < vocab { loss } else { 0.0 };
        per_token[t] = loss;
        sum += loss;
    }
    (per_token, sum / tokens as f32)
}

/// `dLogits[t,v] = (softmax(logits[t])[v] - [v == target[t]]) / tokens`.
pub fn cross_entropy_bwd(logits: &[f32], targets: &[u32], tokens: usize, vocab: usize) -> Vec<f32> {
    assert_eq!(logits.len(), tokens * vocab);
    let inv_tokens = 1.0 / tokens as f32;
    let mut d = vec![0.0f32; tokens * vocab];
    for t in 0..tokens {
        let target = targets[t];
        if target == IGNORE_TARGET || target as usize >= vocab {
            continue;
        }
        let row = &logits[t * vocab..(t + 1) * vocab];
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum_exp: f32 = row.iter().map(|v| (v - max).exp()).sum();
        let inv_sum = 1.0 / sum_exp;
        for v in 0..vocab {
            let p = (row[v] - max).exp() * inv_sum;
            let onehot = if v == target as usize { 1.0 } else { 0.0 };
            d[t * vocab + v] = (p - onehot) * inv_tokens;
        }
    }
    d
}

// ---------------------------------------------------------------------------
// Forward completo de TinyModel en CPU (para tests GPU)
// ---------------------------------------------------------------------------

/// Pesos en CPU con la misma disposición que los buffers de `TinyModel`.
#[derive(Debug, Clone)]
pub struct CpuLayerWeights {
    pub norm1: Vec<f32>,
    pub norm2: Vec<f32>,
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    pub aq: Vec<f32>,
    pub ak: Vec<f32>,
    pub av: Vec<f32>,
    pub ao: Vec<f32>,
    pub bq: Vec<f32>,
    pub bk: Vec<f32>,
    pub bv: Vec<f32>,
    pub bo: Vec<f32>,
    pub w_up: Vec<f32>,
    pub w_down: Vec<f32>,
    pub a_up: Vec<f32>,
    pub b_up: Vec<f32>,
    pub a_down: Vec<f32>,
    pub b_down: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct CpuTinyWeights {
    pub tok_emb: Vec<f32>,
    pub layers: Vec<CpuLayerWeights>,
    pub norm_f: Vec<f32>,
    pub lm_w: Vec<f32>,
    pub lm_a: Vec<f32>,
    pub lm_b: Vec<f32>,
}

fn linear_ref(x: &[f32], w: &[f32], a: &[f32], b: &[f32], rows: usize, n: usize, k: usize, r: usize, scale: f32) -> Vec<f32> {
    let dims = crate::reference::Dims::new(rows, n, k, r);
    let h = crate::reference::forward_h(x, a, dims);
    crate::reference::forward_y(x, w, &h, b, dims, scale)
}

/// Forward + loss cross-entropy completos en CPU.
pub fn tiny_forward(
    cfg: &TinyModelConfig,
    weights: &CpuTinyWeights,
    input_ids: &[u32],
    targets: Option<&[u32]>,
) -> (Vec<f32>, Option<f32>) {
    let t = cfg.seq_len;
    let d = cfg.d_model;
    let h = cfg.n_heads;
    let hd = cfg.head_dim();
    let r = cfg.lora_rank;
    let scale = cfg.lora_scale();
    let d_ff = cfg.d_ff();
    let vocab = cfg.vocab_size;
    assert_eq!(input_ids.len(), t);
    assert_eq!(weights.tok_emb.len(), vocab * d);

    let mut x = vec![0.0f32; t * d];
    for pos in 0..t {
        let id = input_ids[pos] as usize;
        if id < vocab {
            x[pos * d..(pos + 1) * d].copy_from_slice(&weights.tok_emb[id * d..(id + 1) * d]);
        }
    }
    let (cos, sin) = rope_tables(t, hd, cfg.rope_theta);

    for l in 0..cfg.n_layers {
        let lw = &weights.layers[l];
        let (n1, inv1) = rmsnorm_fwd(&x, &lw.norm1, t, d, cfg.rms_eps);
        let mut q = linear_ref(&n1, &lw.wq, &lw.aq, &lw.bq, t, d, d, r, scale);
        let mut k = linear_ref(&n1, &lw.wk, &lw.ak, &lw.bk, t, d, d, r, scale);
        let v = linear_ref(&n1, &lw.wv, &lw.av, &lw.bv, t, d, d, r, scale);
        rope_apply_inplace(&mut q, t, h, hd, &cos, &sin, false);
        rope_apply_inplace(&mut k, t, h, hd, &cos, &sin, false);
        let (o, _p) = attention_fwd(&q, &k, &v, t, h, hd);
        let wo = linear_ref(&o, &lw.wo, &lw.ao, &lw.bo, t, d, d, r, scale);
        let x2: Vec<f32> = x.iter().zip(wo.iter()).map(|(a, b)| a + b).collect();
        let (n2, _) = rmsnorm_fwd(&x2, &lw.norm2, t, d, cfg.rms_eps);
        let up = linear_ref(&n2, &lw.w_up, &lw.a_up, &lw.b_up, t, d_ff, d, r, scale);
        let act = gelu_fwd(&up);
        let down = linear_ref(&act, &lw.w_down, &lw.a_down, &lw.b_down, t, d, d_ff, r, scale);
        x = x2.iter().zip(down.iter()).map(|(a, b)| a + b).collect();
        let _ = inv1;
    }

    let (xf, _) = rmsnorm_fwd(&x, &weights.norm_f, t, d, cfg.rms_eps);
    let logits = linear_ref(&xf, &weights.lm_w, &weights.lm_a, &weights.lm_b, t, vocab, d, r, scale);
    let loss = targets.map(|tg| cross_entropy_fwd(&logits, tg, t, vocab).1);
    (logits, loss)
}

/// Inicializa pesos CPU de forma determinista con la misma política que
/// `TinyModel::init_random` (útil para tests de forward).
pub fn random_cpu_weights(cfg: &TinyModelConfig, seed: u64) -> CpuTinyWeights {
    let mut rng = Rng::new(seed);
    let normal = |rng: &mut Rng, n: usize, std: f32| -> Vec<f32> {
        (0..n).map(|_| rng.next_normal() * std).collect()
    };
    let d = cfg.d_model;
    let r = cfg.lora_rank;
    let d_ff = cfg.d_ff();
    let mut layers = Vec::with_capacity(cfg.n_layers);
    for _ in 0..cfg.n_layers {
        layers.push(CpuLayerWeights {
            norm1: vec![1.0; d],
            norm2: vec![1.0; d],
            wq: normal(&mut rng, d * d, 0.02),
            wk: normal(&mut rng, d * d, 0.02),
            wv: normal(&mut rng, d * d, 0.02),
            wo: normal(&mut rng, d * d, 0.02),
            aq: normal(&mut rng, r * d, 1.0 / (d as f32).sqrt()),
            ak: normal(&mut rng, r * d, 1.0 / (d as f32).sqrt()),
            av: normal(&mut rng, r * d, 1.0 / (d as f32).sqrt()),
            ao: normal(&mut rng, r * d, 1.0 / (d as f32).sqrt()),
            bq: vec![0.0; d * r],
            bk: vec![0.0; d * r],
            bv: vec![0.0; d * r],
            bo: vec![0.0; d * r],
            w_up: normal(&mut rng, d_ff * d, 0.02),
            w_down: normal(&mut rng, d * d_ff, 0.02),
            a_up: normal(&mut rng, r * d, 1.0 / (d as f32).sqrt()),
            b_up: vec![0.0; d_ff * r],
            a_down: normal(&mut rng, r * d_ff, 1.0 / (d_ff as f32).sqrt()),
            b_down: vec![0.0; d * r],
        });
    }
    CpuTinyWeights {
        tok_emb: normal(&mut rng, cfg.vocab_size * d, 0.02),
        layers,
        norm_f: vec![1.0; d],
        lm_w: normal(&mut rng, cfg.vocab_size * d, 0.02),
        lm_a: normal(&mut rng, r * d, 1.0 / (d as f32).sqrt()),
        lm_b: vec![0.0; cfg.vocab_size * r],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
    }

    const TOL: f32 = 1e-4;

    #[test]
    fn rmsnorm_backward_matches_finite_differences() {
        let (rows, dim, eps) = (3usize, 7usize, 1e-5f32);
        let mut rng = Rng::new(3);
        let x: Vec<f32> = (0..rows * dim).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let gamma: Vec<f32> = (0..dim).map(|_| rng.uniform(0.5, 1.5)).collect();
        let dy: Vec<f32> = (0..rows * dim).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let (_, inv) = rmsnorm_fwd(&x, &gamma, rows, dim, eps);
        let dx = rmsnorm_bwd_dx(&x, &gamma, &dy, &inv, rows, dim);
        let dg = rmsnorm_bwd_dgamma(&x, &dy, &inv, rows, dim);
        let eps_fd = 1e-2f32;
        for idx in 0..x.len() {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[idx] += eps_fd;
            xm[idx] -= eps_fd;
            let (yp, _) = rmsnorm_fwd(&xp, &gamma, rows, dim, eps);
            let (ym, _) = rmsnorm_fwd(&xm, &gamma, rows, dim, eps);
            let num: f32 = yp.iter().zip(&ym).zip(&dy).map(|((p, m), g)| (p - m) * g).sum::<f32>() / (2.0 * eps_fd);
            assert!((dx[idx] - num).abs() < 2e-3, "dx[{idx}] {} vs {num}", dx[idx]);
        }
        for i in 0..dim {
            let mut gp = gamma.clone();
            let mut gm = gamma.clone();
            gp[i] += eps_fd;
            gm[i] -= eps_fd;
            let (yp, _) = rmsnorm_fwd(&x, &gp, rows, dim, eps);
            let (ym, _) = rmsnorm_fwd(&x, &gm, rows, dim, eps);
            let num: f32 = yp.iter().zip(&ym).zip(&dy).map(|((p, m), g)| (p - m) * g).sum::<f32>() / (2.0 * eps_fd);
            assert!((dg[i] - num).abs() < 2e-3, "dgamma[{i}] {} vs {num}", dg[i]);
        }
    }

    #[test]
    fn rope_inverse_roundtrip_is_exact() {
        let (rows, heads, hd) = (4usize, 2usize, 8usize);
        let (cos, sin) = rope_tables(rows, hd, 10000.0);
        let mut rng = Rng::new(9);
        let orig: Vec<f32> = (0..rows * heads * hd).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let mut x = orig.clone();
        rope_apply_inplace(&mut x, rows, heads, hd, &cos, &sin, false);
        // Comprueba la fórmula de rotación en un par.
        let c0 = cos[0];
        let s0 = sin[0];
        let x0 = orig[0];
        let x1 = orig[hd / 2];
        assert!((x[0] - (x0 * c0 - x1 * s0)).abs() < TOL);
        assert!((x[hd / 2] - (x0 * s0 + x1 * c0)).abs() < TOL);
        rope_apply_inplace(&mut x, rows, heads, hd, &cos, &sin, true);
        assert!(max_abs_diff(&x, &orig) < 1e-5);
    }

    #[test]
    fn attention_fwd_and_bwd_match_finite_differences() {
        let (t, heads, hd) = (5usize, 2usize, 4usize);
        let mut rng = Rng::new(11);
        let d = heads * hd;
        let mk = |rng: &mut Rng| -> Vec<f32> { (0..t * d).map(|_| rng.uniform(-0.7, 0.7)).collect() };
        let q = mk(&mut rng);
        let k = mk(&mut rng);
        let v = mk(&mut rng);
        let (_o, p) = attention_fwd(&q, &k, &v, t, heads, hd);
        // Causa: O[0] solo depende de la posición 0.
        let do_ = mk(&mut rng);
        let (dq, dk, dv) = attention_bwd(&q, &k, &v, &do_, &p, t, heads, hd);
        let eps = 1e-2f32;
        let loss_of = |q: &[f32], k: &[f32], v: &[f32]| -> f32 {
            let (o, _) = attention_fwd(q, k, v, t, heads, hd);
            o.iter().zip(&do_).map(|(a, b)| a * b).sum()
        };
        for idx in [0usize, 3, 17, q.len() - 1] {
            for (vec, grad, name) in [(&q, &dq, "dq"), (&k, &dk, "dk"), (&v, &dv, "dv")] {
                let mut vp = vec.clone();
                let mut vm = vec.clone();
                vp[idx] += eps;
                vm[idx] -= eps;
                let num = match name {
                    "dq" => (loss_of(&vp, &k, &v) - loss_of(&vm, &k, &v)) / (2.0 * eps),
                    "dk" => (loss_of(&q, &vp, &v) - loss_of(&q, &vm, &v)) / (2.0 * eps),
                    _ => (loss_of(&q, &k, &vp) - loss_of(&q, &k, &vm)) / (2.0 * eps),
                };
                assert!((grad[idx] - num).abs() < 3e-3, "{name}[{idx}] {} vs {num}", grad[idx]);
            }
        }
    }

    #[test]
    fn gelu_and_cross_entropy_backward_match_finite_differences() {
        let mut rng = Rng::new(13);
        let x: Vec<f32> = (0..12).map(|_| rng.uniform(-2.0, 2.0)).collect();
        let dy: Vec<f32> = (0..12).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let dx = gelu_bwd(&x, &dy);
        let eps = 1e-2f32;
        for idx in [0usize, 5, 11] {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[idx] += eps;
            xm[idx] -= eps;
            let (yp, ym) = (gelu_fwd(&xp), gelu_fwd(&xm));
            let num: f32 = yp.iter().zip(&ym).zip(&dy).map(|((p, m), g)| (p - m) * g).sum::<f32>() / (2.0 * eps);
            assert!((dx[idx] - num).abs() < 2e-3, "gelu dx[{idx}] {} vs {num}", dx[idx]);
        }
        let (t, vocab) = (3usize, 7usize);
        let logits: Vec<f32> = (0..t * vocab).map(|_| rng.uniform(-1.5, 1.5)).collect();
        let targets = [2u32, IGNORE_TARGET, 6u32];
        let dlogits = cross_entropy_bwd(&logits, &targets, t, vocab);
        for idx in [0usize, 3, 8, 20] {
            let mut lp = logits.clone();
            let mut lm = logits.clone();
            lp[idx] += eps;
            lm[idx] -= eps;
            let (_, loss_p) = cross_entropy_fwd(&lp, &targets, t, vocab);
            let (_, loss_m) = cross_entropy_fwd(&lm, &targets, t, vocab);
            let num = (loss_p - loss_m) / (2.0 * eps);
            assert!((dlogits[idx] - num).abs() < 2e-3, "ce dlogits[{idx}] {} vs {num}", dlogits[idx]);
        }
    }
}
