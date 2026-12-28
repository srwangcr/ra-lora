//! Referencia CPU en `f32` que **espeja línea a línea la matemática de los
//! shaders WGSL** (`forward.wgsl`, `backward.wgsl`, `adamw.wgsl`).
//!
//! Se usa para:
//!
//! 1. Tests unitarios de CPU (sin GPU): los gradientes analíticos que implementa
//!    WGSL se comparan contra una referencia numérica por diferencias finitas
//!    centrales en `f32` (tolerancia < 1e-4).
//! 2. Tests de integración GPU (`tests/gpu_lora.rs`): la salida real de los
//!    shaders se compara contra estas funciones.
//!
//! Todas las funciones asumen tensores row-major `f32`.

use crate::optim::AdamWConfig;

/// Dimensiones de un paso LoRA.
/// `m` = tokens del batch (batch × seq_len), `n` = dim_out, `k` = dim_in, `r` = rango.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Dims {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub r: usize,
}

impl Dims {
    pub fn new(m: usize, n: usize, k: usize, r: usize) -> Self {
        assert!(m > 0 && n > 0 && k > 0 && r > 0, "dims deben ser > 0");
        Self { m, n, k, r }
    }
    pub fn total_out(&self) -> usize {
        self.m * self.n
    }
    pub fn numel_a(&self) -> usize {
        self.r * self.k
    }
    pub fn numel_b(&self) -> usize {
        self.n * self.r
    }
    pub fn numel_x(&self) -> usize {
        self.m * self.k
    }
    pub fn numel_w(&self) -> usize {
        self.n * self.k
    }
}

/// Paso de diferencias finitas por defecto para la referencia numérica en f32.
pub const FD_EPS: f32 = 1e-3;

/// Pérdida MSE media: `mean((y - target)^2)`.
pub fn mse_loss(y: &[f32], target: &[f32]) -> f32 {
    assert_eq!(y.len(), target.len());
    let mut sum = 0.0f32;
    for (a, b) in y.iter().zip(target.iter()) {
        let d = a - b;
        sum += d * d;
    }
    sum / y.len() as f32
}

/// `H = X · Aᵀ` — espejo de `forward_a` en `forward.wgsl`.
pub fn forward_h(x: &[f32], a: &[f32], d: Dims) -> Vec<f32> {
    assert_eq!(x.len(), d.m * d.k);
    assert_eq!(a.len(), d.r * d.k);
    let mut h = vec![0.0f32; d.m * d.r];
    for m in 0..d.m {
        for j in 0..d.r {
            let mut acc = 0.0f32;
            for k in 0..d.k {
                acc += x[m * d.k + k] * a[j * d.k + k];
            }
            h[m * d.r + j] = acc;
        }
    }
    h
}

/// `Y = X · Wᵀ + scale · H · Bᵀ` — espejo de `forward_b` en `forward.wgsl`.
pub fn forward_y(x: &[f32], w: &[f32], h: &[f32], b: &[f32], d: Dims, scale: f32) -> Vec<f32> {
    assert_eq!(x.len(), d.m * d.k);
    assert_eq!(w.len(), d.n * d.k);
    assert_eq!(h.len(), d.m * d.r);
    assert_eq!(b.len(), d.n * d.r);
    let mut y = vec![0.0f32; d.m * d.n];
    for m in 0..d.m {
        for n in 0..d.n {
            let mut acc = 0.0f32;
            for k in 0..d.k {
                acc += x[m * d.k + k] * w[n * d.k + k];
            }
            let mut lora = 0.0f32;
            for j in 0..d.r {
                lora += h[m * d.r + j] * b[n * d.r + j];
            }
            y[m * d.n + n] = acc + lora * scale;
        }
    }
    y
}

/// `dY = 2/(m·n) · (Y - target)` — espejo de `loss_grad`.
pub fn loss_grad(y: &[f32], target: &[f32], d: Dims) -> Vec<f32> {
    assert_eq!(y.len(), d.m * d.n);
    assert_eq!(target.len(), d.m * d.n);
    let loss_scale = 2.0f32 / (d.m * d.n) as f32;
    y.iter()
        .zip(target.iter())
        .map(|(a, b)| (a - b) * loss_scale)
        .collect()
}

/// `dH = scale · dY · B` — espejo de `grad_h`.
pub fn grad_h(dy: &[f32], b: &[f32], d: Dims, scale: f32) -> Vec<f32> {
    assert_eq!(dy.len(), d.m * d.n);
    assert_eq!(b.len(), d.n * d.r);
    let mut dh = vec![0.0f32; d.m * d.r];
    for m in 0..d.m {
        for j in 0..d.r {
            let mut acc = 0.0f32;
            for n in 0..d.n {
                acc += dy[m * d.n + n] * b[n * d.r + j];
            }
            dh[m * d.r + j] = acc * scale;
        }
    }
    dh
}

/// `dB = scale · dYᵀ · H` — espejo de `grad_b`.
pub fn grad_b(dy: &[f32], h: &[f32], d: Dims, scale: f32) -> Vec<f32> {
    assert_eq!(dy.len(), d.m * d.n);
    assert_eq!(h.len(), d.m * d.r);
    let mut db = vec![0.0f32; d.n * d.r];
    for n in 0..d.n {
        for j in 0..d.r {
            let mut acc = 0.0f32;
            for m in 0..d.m {
                acc += dy[m * d.n + n] * h[m * d.r + j];
            }
            db[n * d.r + j] = acc * scale;
        }
    }
    db
}

/// `dA = dHᵀ · X` — espejo de `grad_a`.
pub fn grad_a(dh: &[f32], x: &[f32], d: Dims) -> Vec<f32> {
    assert_eq!(dh.len(), d.m * d.r);
    assert_eq!(x.len(), d.m * d.k);
    let mut da = vec![0.0f32; d.r * d.k];
    for j in 0..d.r {
        for k in 0..d.k {
            let mut acc = 0.0f32;
            for m in 0..d.m {
                acc += dh[m * d.r + j] * x[m * d.k + k];
            }
            da[j * d.k + k] = acc;
        }
    }
    da
}

/// `dX = dY · W + dH · A` — espejo de `grad_x`.
pub fn grad_x(dy: &[f32], w: &[f32], dh: &[f32], a: &[f32], d: Dims) -> Vec<f32> {
    assert_eq!(dy.len(), d.m * d.n);
    assert_eq!(w.len(), d.n * d.k);
    assert_eq!(dh.len(), d.m * d.r);
    assert_eq!(a.len(), d.r * d.k);
    let mut dx = vec![0.0f32; d.m * d.k];
    for m in 0..d.m {
        for k in 0..d.k {
            let mut acc = 0.0f32;
            for n in 0..d.n {
                acc += dy[m * d.n + n] * w[n * d.k + k];
            }
            for j in 0..d.r {
                acc += dh[m * d.r + j] * a[j * d.k + k];
            }
            dx[m * d.k + k] = acc;
        }
    }
    dx
}

/// Todas las salidas de un paso forward+backward LoRA (sin optimizador).
#[derive(Debug, Clone)]
pub struct ReferenceGrads {
    pub h: Vec<f32>,
    pub y: Vec<f32>,
    pub dy: Vec<f32>,
    pub dh: Vec<f32>,
    pub da: Vec<f32>,
    pub db: Vec<f32>,
    pub dx: Vec<f32>,
    pub loss: f32,
}

/// Forward + loss + backward completos en CPU.
#[allow(clippy::too_many_arguments)]
pub fn lora_forward_backward(
    x: &[f32],
    w: &[f32],
    a: &[f32],
    b: &[f32],
    target: &[f32],
    d: Dims,
    scale: f32,
) -> ReferenceGrads {
    let h = forward_h(x, a, d);
    let y = forward_y(x, w, &h, b, d, scale);
    let loss = mse_loss(&y, target);
    let dy = loss_grad(&y, target, d);
    let dh = grad_h(&dy, b, d, scale);
    let db = grad_b(&dy, &h, d, scale);
    let da = grad_a(&dh, x, d);
    let dx = grad_x(&dy, w, &dh, a, d);
    ReferenceGrads {
        h,
        y,
        dy,
        dh,
        da,
        db,
        dx,
        loss,
    }
}

/// Gradientes numéricos (diferencias finitas centrales) en `f32`.
#[derive(Debug, Clone)]
pub struct NumericalGrads {
    pub loss: f32,
    /// ∂L/∂A con el layout de `A` [r, k].
    pub da: Vec<f32>,
    /// ∂L/∂B con el layout de `B` [n, r].
    pub db: Vec<f32>,
    /// ∂L/∂X con el layout de `X` [m, k].
    pub dx: Vec<f32>,
}

fn loss_for(
    x: &[f32],
    w: &[f32],
    a: &[f32],
    b: &[f32],
    target: &[f32],
    d: Dims,
    scale: f32,
) -> f32 {
    let h = forward_h(x, a, d);
    let y = forward_y(x, w, &h, b, d, scale);
    mse_loss(&y, target)
}

fn numerical_grad_of(base: &[f32], eps: f32, mut loss_with: impl FnMut(&[f32]) -> f32) -> Vec<f32> {
    let mut grad = vec![0.0f32; base.len()];
    let mut buf = base.to_vec();
    for i in 0..base.len() {
        let original = buf[i];
        buf[i] = original + eps;
        let l_plus = loss_with(&buf);
        buf[i] = original - eps;
        let l_minus = loss_with(&buf);
        buf[i] = original;
        grad[i] = (l_plus - l_minus) / (2.0 * eps);
    }
    grad
}

/// Referencia numérica en `f32` de ∂L/∂A, ∂L/∂B y ∂L/∂X mediante diferencias
/// finitas centrales de la pérdida MSE (`eps` típico `1e-3`).
#[allow(clippy::too_many_arguments)]
pub fn numerical_grads_f32(
    x: &[f32],
    w: &[f32],
    a: &[f32],
    b: &[f32],
    target: &[f32],
    d: Dims,
    scale: f32,
    eps: f32,
) -> NumericalGrads {
    let loss = loss_for(x, w, a, b, target, d, scale);

    let da = numerical_grad_of(a, eps, |a_try| loss_for(x, w, a_try, b, target, d, scale));
    let db = numerical_grad_of(b, eps, |b_try| loss_for(x, w, a, b_try, target, d, scale));
    let dx = numerical_grad_of(x, eps, |x_try| loss_for(x_try, w, a, b, target, d, scale));

    NumericalGrads { loss, da, db, dx }
}

/// Paso AdamW en CPU (misma fórmula que `adamw_update` en `adamw.wgsl`).
///
/// `step` es el contador 1-based tras incrementar (igual que en la GPU).
pub fn adamw_step_cpu(
    param: &mut [f32],
    grad: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    step: u32,
    cfg: &AdamWConfig,
) {
    assert_eq!(param.len(), grad.len());
    assert_eq!(param.len(), m.len());
    assert_eq!(param.len(), v.len());
    let t = step as f32;
    let bc1 = 1.0 - cfg.beta1.powf(t);
    let bc2 = 1.0 - cfg.beta2.powf(t);
    for i in 0..param.len() {
        let g = grad[i];
        let m_new = cfg.beta1 * m[i] + (1.0 - cfg.beta1) * g;
        let v_new = cfg.beta2 * v[i] + (1.0 - cfg.beta2) * g * g;
        m[i] = m_new;
        v[i] = v_new;
        let m_hat = m_new / bc1;
        let v_hat = v_new / bc2;
        let p = param[i];
        let decayed = p * (1.0 - cfg.lr * cfg.weight_decay);
        param[i] = decayed - cfg.lr * m_hat / (v_hat.sqrt() + cfg.eps);
    }
}

/// Máxima diferencia absoluta entre dos slices (para asserts de tolerancia).
pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "max_abs_diff: longitudes distintas");
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// Índice y valor del máximo error absoluto entre dos slices.
pub fn argmax_abs_diff(a: &[f32], b: &[f32]) -> (usize, f32) {
    assert_eq!(a.len(), b.len(), "argmax_abs_diff: longitudes distintas");
    let mut best = (0usize, 0.0f32);
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        let e = (x - y).abs();
        if e > best.1 {
            best = (i, e);
        }
    }
    best
}
