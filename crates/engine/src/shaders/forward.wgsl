// RA-LoRA · forward.wgsl
// Capa lineal con pesos congelados W y adaptadores LoRA A, B:
//
//   H = X · Aᵀ                          (entry point: forward_a)
//   Y = X · Wᵀ + scale · H · Bᵀ         (entry point: forward_b)
//
// Layouts (row-major, f32):
//   X [m, k]   W [n, k]   A [r, k]   B [n, r]   H [m, r]   Y [m, n]
//   scale = alpha / r
//
// forward_b es un SGEMM por tiles 32×32 con reducción en bloques de 16 sobre k.
// El epílogo suma la contribución LoRA (rango r, típicamente 8) en registros.
//
// Restricciones: sólo f32, sin extensiones, sin atomics, sin features opcionales.
// Pensado para GPUs Vulkan legacy (Polaris / Maxwell, workgroup 256, LDS 4 KiB).

struct Params {
    m: u32,          // tokens (filas de X, H, Y)
    n: u32,          // dim_out (filas de W y B; columnas de Y)
    k: u32,          // dim_in (columnas de X, W y A)
    r: u32,          // rango LoRA (columnas de A y H; filas de B)
    scale: f32,      // alpha / r
    loss_scale: f32, // 2 / (m * n) para la pérdida MSE
    pad0: u32,
    pad1: u32,
};

// ---------------------------------------------------------------------------
// forward_a: H[m, j] = Σ_k X[m, k] · A[j, k]
// Un hilo por elemento (m, j). coste O(m·r·k), despreciable frente al SGEMM.
// Dispatch: workgroups (ceil(r/16), ceil(m/16), 1), workgroup 16×16.
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> fa_x: array<f32>;
@group(0) @binding(1) var<storage, read> fa_a: array<f32>;
@group(0) @binding(2) var<storage, read_write> fa_h: array<f32>;
@group(0) @binding(3) var<storage, read> fa_params: Params;

@compute @workgroup_size(16, 16)
fn forward_a(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    let m = gid.y;
    let mm = fa_params.m;
    let kk = fa_params.k;
    let rr = fa_params.r;
    if (j >= rr || m >= mm) {
        return;
    }
    let x_row = m * kk;
    let a_row = j * kk;

    var acc: f32 = 0.0;
    var t: u32 = 0u;
    // Bucle principal vectorizado a mano de 4 en 4 (buena ILP en GCN).
    for (; t + 4u <= kk; t = t + 4u) {
        acc = acc + fa_x[x_row + t] * fa_a[a_row + t];
        acc = acc + fa_x[x_row + t + 1u] * fa_a[a_row + t + 1u];
        acc = acc + fa_x[x_row + t + 2u] * fa_a[a_row + t + 2u];
        acc = acc + fa_x[x_row + t + 3u] * fa_a[a_row + t + 3u];
    }
    for (; t < kk; t = t + 1u) {
        acc = acc + fa_x[x_row + t] * fa_a[a_row + t];
    }
    fa_h[m * rr + j] = acc;
}

// ---------------------------------------------------------------------------
// forward_b: Y[m, n] = Σ_k X[m, k] · W[n, k] + scale · Σ_j H[m, j] · B[n, j]
// Tile 32×32 por workgroup (16×16 hilos, 2×2 salidas por hilo), BK = 16.
// Dispatch: workgroups (ceil(n/32), ceil(m/32), 1).
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> fb_x: array<f32>;
@group(0) @binding(1) var<storage, read> fb_w: array<f32>;
@group(0) @binding(2) var<storage, read> fb_h: array<f32>;
@group(0) @binding(3) var<storage, read> fb_b: array<f32>;
@group(0) @binding(4) var<storage, read_write> fb_y: array<f32>;
@group(0) @binding(5) var<storage, read> fb_params: Params;

const FB_BM: u32 = 32u;
const FB_BN: u32 = 32u;
const FB_BK: u32 = 16u;
const FB_THREADS: u32 = 256u; // 16 × 16

// Tiles en LDS con layout k-major y stride 33 (padding de 1 f32) para que las
// lecturas del bucle interno sean contiguas por p y libres de conflictos de
// bancos (en GCN un wavefront de 64 hilos barre 4 filas × 16 columnas):
//   fb_xs[k_local * 33 + m_local] : tile de X [32, 16]
//   fb_ws[k_local * 33 + n_local] : tile de W [32, 16]
var<workgroup> fb_xs: array<f32, 528>;
var<workgroup> fb_ws: array<f32, 528>;

fn fb_lora(gm: u32, gn: u32, rr: u32) -> f32 {
    var s: f32 = 0.0;
    for (var j: u32 = 0u; j < rr; j = j + 1u) {
        s = s + fb_h[gm * rr + j] * fb_b[gn * rr + j];
    }
    return s * fb_params.scale;
}

@compute @workgroup_size(16, 16)
fn forward_b(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let mm = fb_params.m;
    let nn = fb_params.n;
    let kk = fb_params.k;
    let rr = fb_params.r;

    let m0 = wid.y * FB_BM;
    let n0 = wid.x * FB_BN;
    let tx = lid.x;
    let ty = lid.y;
    let tid = ty * 16u + tx;

    var acc00: f32 = 0.0; // (ty,      tx     )
    var acc01: f32 = 0.0; // (ty,      tx + 16)
    var acc10: f32 = 0.0; // (ty + 16, tx     )
    var acc11: f32 = 0.0; // (ty + 16, tx + 16)

    let num_k_tiles = (kk + FB_BK - 1u) / FB_BK;
    for (var t: u32 = 0u; t < num_k_tiles; t = t + 1u) {
        let k0 = t * FB_BK;

        // Carga cooperativa de los tiles (512 elementos = 2 por hilo).
        for (var l: u32 = 0u; l < 2u; l = l + 1u) {
            let idx = tid + l * FB_THREADS;
            let row = idx / FB_BK;
            let col = idx % FB_BK;
            let gm = m0 + row;
            let gn = n0 + row;
            let gk = k0 + col;

            var vx: f32 = 0.0;
            if (gm < mm && gk < kk) {
                vx = fb_x[gm * kk + gk];
            }
            fb_xs[col * 33u + row] = vx;

            var vw: f32 = 0.0;
            if (gn < nn && gk < kk) {
                vw = fb_w[gn * kk + gk];
            }
            fb_ws[col * 33u + row] = vw;
        }
        workgroupBarrier();

        for (var p: u32 = 0u; p < FB_BK; p = p + 1u) {
            let x0 = fb_xs[p * 33u + ty];
            let x1 = fb_xs[p * 33u + ty + 16u];
            let w0 = fb_ws[p * 33u + tx];
            let w1 = fb_ws[p * 33u + tx + 16u];
            acc00 = acc00 + x0 * w0;
            acc01 = acc01 + x0 * w1;
            acc10 = acc10 + x1 * w0;
            acc11 = acc11 + x1 * w1;
        }
        workgroupBarrier();
    }

    // Epílogo: suma LoRA y escritura con guardas para dimensiones no múltiplos.
    let gm0 = m0 + ty;
    let gm1 = m0 + ty + 16u;
    let gn0 = n0 + tx;
    let gn1 = n0 + tx + 16u;

    if (gm0 < mm) {
        if (gn0 < nn) {
            fb_y[gm0 * nn + gn0] = acc00 + fb_lora(gm0, gn0, rr);
        }
        if (gn1 < nn) {
            fb_y[gm0 * nn + gn1] = acc01 + fb_lora(gm0, gn1, rr);
        }
    }
    if (gm1 < mm) {
        if (gn0 < nn) {
            fb_y[gm1 * nn + gn0] = acc10 + fb_lora(gm1, gn0, rr);
        }
        if (gn1 < nn) {
            fb_y[gm1 * nn + gn1] = acc11 + fb_lora(gm1, gn1, rr);
        }
    }
}
