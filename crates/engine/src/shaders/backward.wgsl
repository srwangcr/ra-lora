// RA-LoRA · backward.wgsl
// Backward de la capa LoRA. Dada la pérdida MSE L = mean((Y - T)²):
//
//   loss_grad : dY[m,n] = loss_scale · (Y[m,n] - T[m,n])       loss_scale = 2/(m·n)
//   grad_h    : dH[m,j] = scale · Σ_n dY[m,n] · B[n,j]          [m, r]
//   grad_b    : dB[n,j] = scale · Σ_m dY[m,n] · H[m,j]          [n, r]   (∂L/∂B)
//   grad_a    : dA[j,k] = Σ_m dH[m,j] · X[m,k]                  [r, k]   (∂L/∂A)
//   grad_x    : dX[m,k] = Σ_n dY[m,n] · W[n,k] + Σ_j dH[m,j] · A[j,k]  [m, k]
//
// Los gradientes dA y dB se ESCRIBEN (sobrescriben), no se acumulan: cada paso
// de entrenamiento con un solo micro-batch no necesita zeroing.
//
// Layouts row-major f32 idénticos a forward.wgsl.

struct Params {
    m: u32,
    n: u32,
    k: u32,
    r: u32,
    scale: f32,
    loss_scale: f32,
    pad0: u32,
    pad1: u32,
};

// ---------------------------------------------------------------------------
// loss_grad: dY = loss_scale * (Y - target)
// Indexación lineal en 2D (hasta max_wg² workgroups) usando num_workgroups.
// Dispatch: workgroups (min(ceil(m*n/64), max_wg), ceil(m*n/(64*wg_x)), 1).
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> lg_y: array<f32>;
@group(0) @binding(1) var<storage, read> lg_target: array<f32>;
@group(0) @binding(2) var<storage, read_write> lg_dy: array<f32>;
@group(0) @binding(3) var<storage, read> lg_params: Params;

@compute @workgroup_size(64)
fn loss_grad(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let total = lg_params.m * lg_params.n;
    let idx = (wid.y * nwg.x + wid.x) * 64u + lid.x;
    if (idx >= total) {
        return;
    }
    lg_dy[idx] = (lg_y[idx] - lg_target[idx]) * lg_params.loss_scale;
}

// ---------------------------------------------------------------------------
// grad_h: dH[m, j] = scale · Σ_n dY[m, n] · B[n, j]
// Un hilo por (j, m). Dispatch: workgroups (ceil(r/8), ceil(m/8), 1).
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> gh_dy: array<f32>;
@group(0) @binding(1) var<storage, read> gh_b: array<f32>;
@group(0) @binding(2) var<storage, read_write> gh_dh: array<f32>;
@group(0) @binding(3) var<storage, read> gh_params: Params;

@compute @workgroup_size(8, 8)
fn grad_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    let m = gid.y;
    let mm = gh_params.m;
    let nn = gh_params.n;
    let rr = gh_params.r;
    if (m >= mm || j >= rr) {
        return;
    }
    let dy_row = m * nn;
    var acc: f32 = 0.0;
    for (var n: u32 = 0u; n < nn; n = n + 1u) {
        acc = acc + gh_dy[dy_row + n] * gh_b[n * rr + j];
    }
    gh_dh[m * rr + j] = acc * gh_params.scale;
}

// ---------------------------------------------------------------------------
// grad_b: dB[n, j] = scale · Σ_m dY[m, n] · H[m, j]
// Un hilo por (j, n). Dispatch: workgroups (ceil(r/8), ceil(n/8), 1).
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> gb_dy: array<f32>;
@group(0) @binding(1) var<storage, read> gb_h: array<f32>;
@group(0) @binding(2) var<storage, read_write> gb_db: array<f32>;
@group(0) @binding(3) var<storage, read> gb_params: Params;

@compute @workgroup_size(8, 8)
fn grad_b(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    let n = gid.y;
    let mm = gb_params.m;
    let nn = gb_params.n;
    let rr = gb_params.r;
    if (n >= nn || j >= rr) {
        return;
    }
    var acc: f32 = 0.0;
    for (var m: u32 = 0u; m < mm; m = m + 1u) {
        acc = acc + gb_dy[m * nn + n] * gb_h[m * rr + j];
    }
    gb_db[n * rr + j] = acc * gb_params.scale;
}

// ---------------------------------------------------------------------------
// grad_a: dA[j, k] = Σ_m dH[m, j] · X[m, k]
// Un hilo por (k, j); lecturas de X coalescidas a lo largo de k.
// Dispatch: workgroups (ceil(k/64), r, 1).
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> ga_dh: array<f32>;
@group(0) @binding(1) var<storage, read> ga_x: array<f32>;
@group(0) @binding(2) var<storage, read_write> ga_da: array<f32>;
@group(0) @binding(3) var<storage, read> ga_params: Params;

@compute @workgroup_size(64)
fn grad_a(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    let j = gid.y;
    let mm = ga_params.m;
    let kk = ga_params.k;
    let rr = ga_params.r;
    if (j >= rr || k >= kk) {
        return;
    }
    var acc: f32 = 0.0;
    for (var m: u32 = 0u; m < mm; m = m + 1u) {
        acc = acc + ga_dh[m * rr + j] * ga_x[m * kk + k];
    }
    ga_da[j * kk + k] = acc;
}

// ---------------------------------------------------------------------------
// grad_w: dW[n, k] = Σ_m dY[m, n] · X[m, k]   (full fine-tuning de W)
// Un hilo por elemento (n, k); dispatch lineal (2D si excede max_wg).
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> gw_dy: array<f32>;
@group(0) @binding(1) var<storage, read> gw_x: array<f32>;
@group(0) @binding(2) var<storage, read_write> gw_dw: array<f32>;
@group(0) @binding(3) var<storage, read> gw_params: Params;

@compute @workgroup_size(64)
fn grad_w(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let mm = gw_params.m;
    let nn = gw_params.n;
    let kk = gw_params.k;
    let idx = (wid.y * nwg.x + wid.x) * 64u + lid.x;
    if (idx >= nn * kk) {
        return;
    }
    let n = idx / kk;
    let k = idx % kk;
    var acc: f32 = 0.0;
    for (var m: u32 = 0u; m < mm; m = m + 1u) {
        acc = acc + gw_dy[m * nn + n] * gw_x[m * kk + k];
    }
    gw_dw[idx] = acc;
}

// ---------------------------------------------------------------------------
// grad_x: dX[m, k] = Σ_n dY[m, n] · W[n, k] + Σ_j dH[m, j] · A[j, k]
// Tile 32(m)×32(k) por workgroup (16×16 hilos, 2×2 salidas), reducción BK=16.
// Dispatch: workgroups (ceil(k/32), ceil(m/32), 1).
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> gx_dy: array<f32>;
@group(0) @binding(1) var<storage, read> gx_w: array<f32>;
@group(0) @binding(2) var<storage, read> gx_dh: array<f32>;
@group(0) @binding(3) var<storage, read> gx_a: array<f32>;
@group(0) @binding(4) var<storage, read_write> gx_dx: array<f32>;
@group(0) @binding(5) var<storage, read> gx_params: Params;

const GX_BM: u32 = 32u;
const GX_BK: u32 = 32u;
const GX_BN: u32 = 16u;
const GX_THREADS: u32 = 256u; // 16 × 16

// Tiles en LDS con layout n-major y stride 33 (padding de 1 f32) para lecturas
// contiguas por p y sin conflictos de bancos en el bucle interno:
//   gx_xs[n_local * 33 + m_local] : tile de dY [32, 16]
//   gx_ws[n_local * 33 + k_local] : tile de W  [16, 32]
var<workgroup> gx_xs: array<f32, 528>;
var<workgroup> gx_ws: array<f32, 528>;

fn gx_lora(gm: u32, gk: u32, rr: u32, kk: u32) -> f32 {
    var s: f32 = 0.0;
    for (var j: u32 = 0u; j < rr; j = j + 1u) {
        s = s + gx_dh[gm * rr + j] * gx_a[j * kk + gk];
    }
    return s;
}

@compute @workgroup_size(16, 16)
fn grad_x(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let mm = gx_params.m;
    let nn = gx_params.n;
    let kk = gx_params.k;
    let rr = gx_params.r;

    let m0 = wid.y * GX_BM;
    let k0 = wid.x * GX_BK;
    let tx = lid.x;
    let ty = lid.y;
    let tid = ty * 16u + tx;

    var acc00: f32 = 0.0; // (ty,      tx     )
    var acc01: f32 = 0.0; // (ty,      tx + 16)
    var acc10: f32 = 0.0; // (ty + 16, tx     )
    var acc11: f32 = 0.0; // (ty + 16, tx + 16)

    let num_n_tiles = (nn + GX_BN - 1u) / GX_BN;
    for (var t: u32 = 0u; t < num_n_tiles; t = t + 1u) {
        let n0 = t * GX_BN;

        for (var l: u32 = 0u; l < 2u; l = l + 1u) {
            let idx = tid + l * GX_THREADS;

            // Tile de dY: 32 filas (m) × 16 columnas (n)
            let ml = idx / GX_BN;
            let nl = idx % GX_BN;
            let gm = m0 + ml;
            let gn = n0 + nl;
            var vdy: f32 = 0.0;
            if (gm < mm && gn < nn) {
                vdy = gx_dy[gm * nn + gn];
            }
            gx_xs[nl * 33u + ml] = vdy;

            // Tile de W: 16 filas (n) × 32 columnas (k)
            let nw = idx / GX_BK;
            let kw = idx % GX_BK;
            let gnw = n0 + nw;
            let gkw = k0 + kw;
            var vw: f32 = 0.0;
            if (gnw < nn && gkw < kk) {
                vw = gx_w[gnw * kk + gkw];
            }
            gx_ws[nw * 33u + kw] = vw;
        }
        workgroupBarrier();

        for (var p: u32 = 0u; p < GX_BN; p = p + 1u) {
            let x0 = gx_xs[p * 33u + ty];
            let x1 = gx_xs[p * 33u + ty + 16u];
            let w0 = gx_ws[p * 33u + tx];
            let w1 = gx_ws[p * 33u + tx + 16u];
            acc00 = acc00 + x0 * w0;
            acc01 = acc01 + x0 * w1;
            acc10 = acc10 + x1 * w0;
            acc11 = acc11 + x1 * w1;
        }
        workgroupBarrier();
    }

    // Epílogo: contribución LoRA (dH · A) y escritura con guardas.
    let gm0 = m0 + ty;
    let gm1 = m0 + ty + 16u;
    let gk0 = k0 + tx;
    let gk1 = k0 + tx + 16u;

    if (gm0 < mm) {
        if (gk0 < kk) {
            gx_dx[gm0 * kk + gk0] = acc00 + gx_lora(gm0, gk0, rr, kk);
        }
        if (gk1 < kk) {
            gx_dx[gm0 * kk + gk1] = acc01 + gx_lora(gm0, gk1, rr, kk);
        }
    }
    if (gm1 < mm) {
        if (gk0 < kk) {
            gx_dx[gm1 * kk + gk0] = acc10 + gx_lora(gm1, gk0, rr, kk);
        }
        if (gk1 < kk) {
            gx_dx[gm1 * kk + gk1] = acc11 + gx_lora(gm1, gk1, rr, kk);
        }
    }
}
