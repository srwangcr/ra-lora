// RA-LoRA · rmsnorm.wgsl
// RMSNorm por fila (token) con γ opcionalmente congelado:
//
//   rmsnorm_fwd         : y[t,i] = x[t,i] * inv_rms[t] * gamma[i]
//   rmsnorm_bwd_dx      : dx[t,i] = inv*gamma[i]*dy[t,i] - (inv³/d)·x[t,i]·Σ_j gamma[j]·dy[t,j]·x[t,j]
//   rmsnorm_bwd_dgamma  : dgamma[i] = Σ_t dy[t,i]·x[t,i]·inv_rms[t]
//
// Layouts row-major. Un workgroup de 64 hilos por fila en fwd/bwd_dx.
// Sólo f32, sin atomics.

struct RmsParams {
    rows: u32,
    dim: u32,
    eps: f32,
    pad: u32,
};

const RN_THREADS: u32 = 64u;

// ---------------------------------------------------------------------------
// rmsnorm_fwd — workgroup por fila
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> rnf_x: array<f32>;
@group(0) @binding(1) var<storage, read> rnf_gamma: array<f32>;
@group(0) @binding(2) var<storage, read_write> rnf_y: array<f32>;
@group(0) @binding(3) var<storage, read_write> rnf_inv: array<f32>;
@group(0) @binding(4) var<storage, read> rnf_params: RmsParams;

var<workgroup> rnf_red: array<f32, 64>;

@compute @workgroup_size(64)
fn rmsnorm_fwd(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let rows = rnf_params.rows;
    let dim = rnf_params.dim;
    let t = wid.x;
    if (t >= rows) {
        return;
    }
    let base = t * dim;
    var partial: f32 = 0.0;
    for (var i: u32 = lid.x; i < dim; i = i + RN_THREADS) {
        let v = rnf_x[base + i];
        partial = partial + v * v;
    }
    rnf_red[lid.x] = partial;
    workgroupBarrier();
    var s: u32 = 32u;
    loop {
        if (s == 0u) {
            break;
        }
        if (lid.x < s) {
            rnf_red[lid.x] = rnf_red[lid.x] + rnf_red[lid.x + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    let mean_sq = rnf_red[0] / f32(dim);
    let inv_rms = inverseSqrt(mean_sq + rnf_params.eps);
    if (lid.x == 0u) {
        rnf_inv[t] = inv_rms;
    }
    for (var i: u32 = lid.x; i < dim; i = i + RN_THREADS) {
        rnf_y[base + i] = rnf_x[base + i] * inv_rms * rnf_gamma[i];
    }
}

// ---------------------------------------------------------------------------
// rmsnorm_bwd_dx — workgroup por fila
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> rnd_x: array<f32>;
@group(0) @binding(1) var<storage, read> rnd_gamma: array<f32>;
@group(0) @binding(2) var<storage, read> rnd_dy: array<f32>;
@group(0) @binding(3) var<storage, read> rnd_inv: array<f32>;
@group(0) @binding(4) var<storage, read_write> rnd_dx: array<f32>;
@group(0) @binding(5) var<storage, read> rnd_params: RmsParams;

var<workgroup> rnd_red: array<f32, 64>;

@compute @workgroup_size(64)
fn rmsnorm_bwd_dx(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let rows = rnd_params.rows;
    let dim = rnd_params.dim;
    let t = wid.x;
    if (t >= rows) {
        return;
    }
    let base = t * dim;
    let inv = rnd_inv[t];
    var partial: f32 = 0.0;
    for (var i: u32 = lid.x; i < dim; i = i + RN_THREADS) {
        partial = partial + rnd_gamma[i] * rnd_dy[base + i] * rnd_x[base + i];
    }
    rnd_red[lid.x] = partial;
    workgroupBarrier();
    var s: u32 = 32u;
    loop {
        if (s == 0u) {
            break;
        }
        if (lid.x < s) {
            rnd_red[lid.x] = rnd_red[lid.x] + rnd_red[lid.x + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    let coeff = inv * inv * inv * rnd_red[0] / f32(dim);
    for (var i: u32 = lid.x; i < dim; i = i + RN_THREADS) {
        rnd_dx[base + i] = inv * rnd_gamma[i] * rnd_dy[base + i] - coeff * rnd_x[base + i];
    }
}

// ---------------------------------------------------------------------------
// rmsnorm_bwd_dgamma — un hilo por dimensión (diagnóstico/tests)
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> rng_x: array<f32>;
@group(0) @binding(1) var<storage, read> rng_dy: array<f32>;
@group(0) @binding(2) var<storage, read> rng_inv: array<f32>;
@group(0) @binding(3) var<storage, read_write> rng_dgamma: array<f32>;
@group(0) @binding(4) var<storage, read> rng_params: RmsParams;

@compute @workgroup_size(64)
fn rmsnorm_bwd_dgamma(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let dim = rng_params.dim;
    let rows = rng_params.rows;
    let i = (wid.y * nwg.x + wid.x) * 64u + lid.x;
    if (i >= dim) {
        return;
    }
    var acc: f32 = 0.0;
    for (var t: u32 = 0u; t < rows; t = t + 1u) {
        let idx = t * dim + i;
        acc = acc + rng_dy[idx] * rng_x[idx] * rng_inv[t];
    }
    rng_dgamma[i] = acc;
}
