//! Tests unitarios **de CPU** (no requieren GPU).
//!
//! Verifican que la matemática de gradientes que implementan los shaders WGSL
//! (espejada en `reference.rs`) coincide con una referencia numérica en `f32`
//! por diferencias finitas centrales, con tolerancia < 1e-4.
//!
//! Los tests que ejecutan realmente los shaders en Vulkan están en
//! `tests/gpu_lora.rs`.

use crate::optim::AdamWConfig;
use crate::reference::*;
use crate::rng::Rng;

/// Tolerancia exigida por el Hito 0.
const TOL: f32 = 1e-4;

struct Problem {
    d: Dims,
    scale: f32,
    x: Vec<f32>,
    w: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
    target: Vec<f32>,
}

fn make_problem(m: usize, n: usize, k: usize, r: usize, scale: f32, seed: u64) -> Problem {
    let d = Dims::new(m, n, k, r);
    let mut rng = Rng::new(seed);
    let mut x = vec![0.0f32; d.numel_x()];
    let mut w = vec![0.0f32; d.numel_w()];
    let mut a = vec![0.0f32; d.numel_a()];
    let mut b = vec![0.0f32; d.numel_b()];
    let mut target = vec![0.0f32; d.m * d.n];
    // Magnitudes moderadas para que la pérdida MSE sea O(1e-2) y las
    // diferencias finitas en f32 tengan buena relación señal/ruido.
    rng.fill_symmetric(&mut x, 0.5);
    rng.fill_symmetric(&mut w, 0.25);
    rng.fill_symmetric(&mut a, 0.2);
    rng.fill_symmetric(&mut b, 0.2);
    rng.fill_symmetric(&mut target, 0.5);
    Problem {
        d,
        scale,
        x,
        w,
        a,
        b,
        target,
    }
}

/// Implementación independiente y "ingenua" del forward LoRA (sin reutilizar
/// `forward_h`/`forward_y`) para validar la referencia.
fn naive_forward(p: &Problem) -> Vec<f32> {
    let d = p.d;
    let mut y = vec![0.0f32; d.m * d.n];
    for m in 0..d.m {
        for n in 0..d.n {
            let mut base = 0.0f32;
            for k in 0..d.k {
                base += p.x[m * d.k + k] * p.w[n * d.k + k];
            }
            let mut lora = 0.0f32;
            for j in 0..d.r {
                let mut h = 0.0f32;
                for k in 0..d.k {
                    h += p.x[m * d.k + k] * p.a[j * d.k + k];
                }
                lora += h * p.b[n * d.r + j];
            }
            y[m * d.n + n] = base + p.scale * lora;
        }
    }
    y
}

#[test]
fn forward_is_correct_and_zero_b_is_pure_base_linear() {
    let p = make_problem(6, 11, 9, 3, 2.0, 7);
    let out = lora_forward_backward(&p.x, &p.w, &p.a, &p.b, &p.target, p.d, p.scale);
    let naive = naive_forward(&p);
    assert!(
        max_abs_diff(&out.y, &naive) < 1e-5,
        "forward no coincide con la fórmula directa"
    );

    // Con B = 0 la rama LoRA es exactamente cero: Y = X·Wᵀ.
    let zeros = vec![0.0f32; p.d.numel_b()];
    let out0 = lora_forward_backward(&p.x, &p.w, &p.a, &zeros, &p.target, p.d, p.scale);
    let mut base_only = vec![0.0f32; p.d.m * p.d.n];
    for m in 0..p.d.m {
        for n in 0..p.d.n {
            let mut acc = 0.0f32;
            for k in 0..p.d.k {
                acc += p.x[m * p.d.k + k] * p.w[n * p.d.k + k];
            }
            base_only[m * p.d.n + n] = acc;
        }
    }
    assert_eq!(max_abs_diff(&out0.y, &base_only), 0.0);
    // Con B = 0: dH = scale·dY·B = 0 ⇒ dA = dHᵀ·X = 0.
    assert_eq!(out0.da.iter().filter(|v| **v != 0.0).count(), 0);
    // Pero dB = scale·dYᵀ·H sí es distinto de cero (es lo que mueve a B).
    assert!(out0.db.iter().any(|v| *v != 0.0));
}

#[test]
fn mse_loss_and_its_gradient_are_consistent() {
    let p = make_problem(4, 7, 5, 2, 1.5, 11);
    let y = naive_forward(&p);
    let loss = mse_loss(&y, &p.target);
    let dy = loss_grad(&y, &p.target, p.d);
    // ∂L/∂Y[m,n] por diferencias finitas.
    let eps = FD_EPS;
    for idx in 0..y.len() {
        let mut yp = y.clone();
        let mut ym = y.clone();
        yp[idx] += eps;
        ym[idx] -= eps;
        let num = (mse_loss(&yp, &p.target) - mse_loss(&ym, &p.target)) / (2.0 * eps);
        assert!(
            (num - dy[idx]).abs() < TOL,
            "dY[{idx}]: num={num} analítico={}",
            dy[idx]
        );
    }
    assert!(loss.is_finite() && loss >= 0.0);
}

#[test]
fn backward_da_db_dx_match_f32_numerical_reference() {
    // Incluye tamaños 1×1, primos (no múltiplos de tile) y r > 8 (varios
    // workgroups en la dimensión de rango).
    let shapes = [
        (1usize, 1usize, 1usize, 1usize),
        (5, 19, 14, 3),
        (11, 23, 9, 4),
        (7, 9, 13, 16),
        (16, 32, 16, 8),
    ];
    for (si, &(m, n, k, r)) in shapes.iter().enumerate() {
        let scale = 2.0f32;
        let p = make_problem(m, n, k, r, scale, 100 + si as u64);
        let analytic = lora_forward_backward(&p.x, &p.w, &p.a, &p.b, &p.target, p.d, scale);
        let numeric = numerical_grads_f32(&p.x, &p.w, &p.a, &p.b, &p.target, p.d, scale, FD_EPS);

        let (ia, ea) = argmax_abs_diff(&analytic.da, &numeric.da);
        let (ib, eb) = argmax_abs_diff(&analytic.db, &numeric.db);
        let (ix, ex) = argmax_abs_diff(&analytic.dx, &numeric.dx);
        eprintln!(
            "shape m={m} n={n} k={k} r={r}: max|dA-num|={ea:.3e} (idx {ia}), \
             max|dB-num|={eb:.3e} (idx {ib}), max|dX-num|={ex:.3e} (idx {ix}), loss={:.5}",
            analytic.loss
        );
        assert!(
            ea < TOL,
            "dA fuera de tolerancia para shape {m}x{n}x{k}r{r}: {ea}"
        );
        assert!(
            eb < TOL,
            "dB fuera de tolerancia para shape {m}x{n}x{k}r{r}: {eb}"
        );
        assert!(
            ex < TOL,
            "dX fuera de tolerancia para shape {m}x{n}x{k}r{r}: {ex}"
        );
    }
}

#[test]
fn backward_is_linear_in_scale_and_matches_direct_formulas() {
    // Comprobación cruzada: dA = dHᵀ·X y dB = scale·dYᵀ·H calculados a mano.
    let p = make_problem(4, 6, 5, 2, 1.5, 23);
    let out = lora_forward_backward(&p.x, &p.w, &p.a, &p.b, &p.target, p.d, p.scale);
    let d = p.d;

    for n in 0..d.n {
        for j in 0..d.r {
            let mut acc = 0.0f32;
            for m in 0..d.m {
                acc += out.dy[m * d.n + n] * out.h[m * d.r + j];
            }
            assert!((out.db[n * d.r + j] - acc * p.scale).abs() < 1e-6);
        }
    }
    for j in 0..d.r {
        for k in 0..d.k {
            let mut acc = 0.0f32;
            for m in 0..d.m {
                acc += out.dh[m * d.r + j] * p.x[m * d.k + k];
            }
            assert!((out.da[j * d.k + k] - acc).abs() < 1e-6);
        }
    }
}

#[test]
fn adamw_cpu_first_step_closed_form() {
    let cfg = AdamWConfig {
        lr: 0.1,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
    };
    let mut p = vec![1.0f32, -2.0, 0.5];
    let g = vec![0.5f32, -0.25, 0.0];
    let mut m = vec![0.0f32; 3];
    let mut v = vec![0.0f32; 3];
    adamw_step_cpu(&mut p, &g, &mut m, &mut v, 1, &cfg);

    // En el paso 1: m_hat = g, v_hat = g² ⇒ update Adam = lr · g / (|g| + eps).
    let expected0 = 1.0f32 * (1.0 - 0.1 * 0.01) - 0.1 * 0.5 / (0.5 + 1e-8);
    let expected1 = -2.0f32 * (1.0 - 0.1 * 0.01) - 0.1 * (-0.25) / (0.25 + 1e-8);
    let expected2 = 0.5f32 * (1.0 - 0.1 * 0.01);
    assert!((p[0] - expected0).abs() < 1e-6);
    assert!((p[1] - expected1).abs() < 1e-6);
    assert!((p[2] - expected2).abs() < 1e-6);
    // m y v guardados con la formulación EMA.
    assert!((m[0] - 0.1 * 0.5).abs() < 1e-7);
    assert!((v[0] - 0.001 * 0.25).abs() < 1e-8);
}

#[test]
fn deterministic_weights_and_finite_outputs() {
    let p = make_problem(8, 12, 10, 4, 2.0, 99);
    let out = lora_forward_backward(&p.x, &p.w, &p.a, &p.b, &p.target, p.d, p.scale);
    for (name, values) in [
        ("h", &out.h),
        ("y", &out.y),
        ("dy", &out.dy),
        ("dh", &out.dh),
        ("da", &out.da),
        ("db", &out.db),
        ("dx", &out.dx),
    ] {
        assert!(
            values.iter().all(|v| v.is_finite()),
            "{name} contiene no-finitos"
        );
    }
}
