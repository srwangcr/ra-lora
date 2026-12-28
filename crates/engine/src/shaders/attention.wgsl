// RA-LoRA · attention.wgsl
// RoPE + atención causal multi-cabeza para secuencias cortas (T <= 512).
//
//   rope_fwd        : rota Q/K in-place con la tabla cos/sin precalculada
//   rope_bwd        : rotación inversa in-place sobre dQ/dK
//   attn_fwd        : O = causal_softmax(scale · Q Kᵀ) V ; guarda P [H,T,T]
//   attn_bwd_dq     : dS [H,T,T] y dQ a partir de dO, K, V, P
//   attn_bwd_dkv    : dK y dV a partir de Q, dO, P, dS
//
// Layout Q/K/V/O/dO/dQ/dK/dV: [T, H*D] (cabezas entrelazadas por fila).
// P y dS: [H, T, T]. Sólo f32, sin atomics. Un workgroup de 64 hilos por
// (posición, cabeza). LDS: 512 f32 (2 KiB) + 64 f32 de reducción.

struct RopeParams {
    rows: u32,
    n_heads: u32,
    head_dim: u32,
    half: u32,
    pos_offset: u32,
}

struct AttnParams {
    t: u32,
    n_heads: u32,
    head_dim: u32,
    scale: f32,
    pos_offset: u32,
}

const ATTN_THREADS: u32 = 64u;

// ---------------------------------------------------------------------------
// RoPE (in-place)
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read_write> rp_x: array<f32>;
@group(0) @binding(1) var<storage, read> rp_cos: array<f32>;
@group(0) @binding(2) var<storage, read> rp_sin: array<f32>;
@group(0) @binding(3) var<storage, read> rp_params: RopeParams;

@compute @workgroup_size(64)
fn rope_fwd(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let half = rp_params.half;
    let n_heads = rp_params.n_heads;
    let head_dim = rp_params.head_dim;
    let total = rp_params.rows * n_heads * half;
    let idx = (wid.y * nwg.x + wid.x) * 64u + lid.x;
    if (idx >= total) {
        return;
    }
    let pos = idx / (n_heads * half);
    let rem = idx % (n_heads * half);
    let h = rem / half;
    let i = rem % half;
    let base = (pos * n_heads + h) * head_dim;
    let abs_pos = pos + rp_params.pos_offset;
    let c = rp_cos[abs_pos * half + i];
    let s = rp_sin[abs_pos * half + i];
    let x0 = rp_x[base + i];
    let x1 = rp_x[base + i + half];
    rp_x[base + i] = x0 * c - x1 * s;
    rp_x[base + i + half] = x0 * s + x1 * c;
}

@compute @workgroup_size(64)
fn rope_bwd(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let half = rp_params.half;
    let n_heads = rp_params.n_heads;
    let head_dim = rp_params.head_dim;
    let total = rp_params.rows * n_heads * half;
    let idx = (wid.y * nwg.x + wid.x) * 64u + lid.x;
    if (idx >= total) {
        return;
    }
    let pos = idx / (n_heads * half);
    let rem = idx % (n_heads * half);
    let h = rem / half;
    let i = rem % half;
    let base = (pos * n_heads + h) * head_dim;
    let abs_pos = pos + rp_params.pos_offset;
    let c = rp_cos[abs_pos * half + i];
    let s = rp_sin[abs_pos * half + i];
    let x0 = rp_x[base + i];
    let x1 = rp_x[base + i + half];
    rp_x[base + i] = x0 * c + x1 * s;
    rp_x[base + i + half] = -x0 * s + x1 * c;
}

// ---------------------------------------------------------------------------
// attn_fwd
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> af_q: array<f32>;
@group(0) @binding(1) var<storage, read> af_k: array<f32>;
@group(0) @binding(2) var<storage, read> af_v: array<f32>;
@group(0) @binding(3) var<storage, read_write> af_p: array<f32>;
@group(0) @binding(4) var<storage, read_write> af_o: array<f32>;
@group(0) @binding(5) var<storage, read> af_params: AttnParams;

var<workgroup> af_scores: array<f32, 512>;
var<workgroup> af_red: array<f32, 64>;

@compute @workgroup_size(64)
fn attn_fwd(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let t = af_params.t;
    let n_heads = af_params.n_heads;
    let head_dim = af_params.head_dim;
    let scale = af_params.scale;
    let i = wid.x;
    let h = wid.y;
    if (i >= t || h >= n_heads) {
        return;
    }
    let base_i = (i * n_heads + h) * head_dim;

    // 1) scores[j] = scale · Q_i · K_j para j <= i; -1e30 en el futuro.
    for (var j: u32 = lid.x; j < t; j = j + ATTN_THREADS) {
        var s: f32 = -1.0e30;
        if (j <= i) {
            let base_j = (j * n_heads + h) * head_dim;
            var dot: f32 = 0.0;
            for (var d: u32 = 0u; d < head_dim; d = d + 1u) {
                dot = dot + af_q[base_i + d] * af_k[base_j + d];
            }
            s = dot * scale;
        }
        af_scores[j] = s;
    }
    workgroupBarrier();

    // 2) max por fila.
    var local_max: f32 = -1.0e30;
    for (var j: u32 = lid.x; j < t; j = j + ATTN_THREADS) {
        local_max = max(local_max, af_scores[j]);
    }
    af_red[lid.x] = local_max;
    workgroupBarrier();
    var s: u32 = 32u;
    loop {
        if (s == 0u) {
            break;
        }
        if (lid.x < s) {
            af_red[lid.x] = max(af_red[lid.x], af_red[lid.x + s]);
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    let row_max = af_red[0];
    workgroupBarrier();

    // 3) exp(score - max) y suma.
    var local_sum: f32 = 0.0;
    for (var j: u32 = lid.x; j < t; j = j + ATTN_THREADS) {
        if (j <= i) {
            let e = exp(af_scores[j] - row_max);
            af_scores[j] = e;
            local_sum = local_sum + e;
        } else {
            af_scores[j] = 0.0;
        }
    }
    af_red[lid.x] = local_sum;
    workgroupBarrier();
    s = 32u;
    loop {
        if (s == 0u) {
            break;
        }
        if (lid.x < s) {
            af_red[lid.x] = af_red[lid.x] + af_red[lid.x + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    let inv_sum = 1.0 / af_red[0];
    workgroupBarrier();

    // 4) probabilidades P y salida O.
    let p_base = (h * t + i) * t;
    for (var j: u32 = lid.x; j < t; j = j + ATTN_THREADS) {
        af_p[p_base + j] = af_scores[j] * inv_sum;
    }
    for (var d: u32 = lid.x; d < head_dim; d = d + ATTN_THREADS) {
        var acc: f32 = 0.0;
        for (var j: u32 = 0u; j <= i; j = j + 1u) {
            let base_j = (j * n_heads + h) * head_dim;
            acc = acc + af_scores[j] * inv_sum * af_v[base_j + d];
        }
        af_o[base_i + d] = acc;
    }
}

// ---------------------------------------------------------------------------
// attn_cached: atención causal de 1 token contra el KV-cache
//   Q/O: [1, H*D] (sólo fila 0)
//   K/V: [seq_len, H*D] (layout [pos, H*D])
//   La consulta está en la posición absoluta `pos_offset` y atiende a 0..=pos.
// ---------------------------------------------------------------------------
struct StoreParams {
    count: u32,
    src_offset: u32,
    dst_offset: u32,
    pad: u32,
}

@group(0) @binding(0) var<storage, read> ac_q: array<f32>;
@group(0) @binding(1) var<storage, read> ac_k: array<f32>;
@group(0) @binding(2) var<storage, read> ac_v: array<f32>;
@group(0) @binding(3) var<storage, read_write> ac_o: array<f32>;
@group(0) @binding(4) var<storage, read> ac_params: AttnParams;

var<workgroup> ac_scores: array<f32, 512>;
var<workgroup> ac_red: array<f32, 64>;

@compute @workgroup_size(64)
fn attn_cached(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = wid.y;
    let n_heads = ac_params.n_heads;
    let head_dim = ac_params.head_dim;
    let scale = ac_params.scale;
    let pos = ac_params.pos_offset;
    let kv_len = pos + 1u;
    if (h >= n_heads) {
        return;
    }
    let base_q = h * head_dim;

    // 1) scores[j] = scale · Q · K_j para j <= pos.
    for (var j: u32 = lid.x; j < kv_len; j = j + ATTN_THREADS) {
        let base_j = (j * n_heads + h) * head_dim;
        var dot: f32 = 0.0;
        for (var d: u32 = 0u; d < head_dim; d = d + 1u) {
            dot = dot + ac_q[base_q + d] * ac_k[base_j + d];
        }
        ac_scores[j] = dot * scale;
    }
    workgroupBarrier();

    // 2) max por fila.
    var local_max: f32 = -1.0e30;
    for (var j: u32 = lid.x; j < kv_len; j = j + ATTN_THREADS) {
        local_max = max(local_max, ac_scores[j]);
    }
    ac_red[lid.x] = local_max;
    workgroupBarrier();
    var s: u32 = 32u;
    loop {
        if (s == 0u) {
            break;
        }
        if (lid.x < s) {
            ac_red[lid.x] = max(ac_red[lid.x], ac_red[lid.x + s]);
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    let row_max = ac_red[0];
    workgroupBarrier();

    // 3) exp(score - max) y suma.
    var local_sum: f32 = 0.0;
    for (var j: u32 = lid.x; j < kv_len; j = j + ATTN_THREADS) {
        let e = exp(ac_scores[j] - row_max);
        ac_scores[j] = e;
        local_sum = local_sum + e;
    }
    ac_red[lid.x] = local_sum;
    workgroupBarrier();
    s = 32u;
    loop {
        if (s == 0u) {
            break;
        }
        if (lid.x < s) {
            ac_red[lid.x] = ac_red[lid.x] + ac_red[lid.x + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    let inv_sum = 1.0 / ac_red[0];
    workgroupBarrier();

    // 4) salida O = softmax(scores) · V_cache.
    for (var d: u32 = lid.x; d < head_dim; d = d + ATTN_THREADS) {
        var acc: f32 = 0.0;
        for (var j: u32 = 0u; j < kv_len; j = j + 1u) {
            let base_j = (j * n_heads + h) * head_dim;
            acc = acc + ac_scores[j] * inv_sum * ac_v[base_j + d];
        }
        ac_o[base_q + d] = acc;
    }
}

// ---------------------------------------------------------------------------
// kv_store: escribe la fila 0 de K/V (ya rotadas) en el slot `pos` del caché.
// Layout de bindings compatible con l_rms_fwd: (r,r,w,w,r).
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> ks_src_k: array<f32>;
@group(0) @binding(1) var<storage, read> ks_src_v: array<f32>;
@group(0) @binding(2) var<storage, read_write> ks_dst_k: array<f32>;
@group(0) @binding(3) var<storage, read_write> ks_dst_v: array<f32>;
@group(0) @binding(4) var<storage, read> ks_params: StoreParams;

@compute @workgroup_size(64)
fn kv_store(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let count = ks_params.count;
    let idx = (wid.y * nwg.x + wid.x) * 64u + lid.x;
    if (idx >= count) {
        return;
    }
    let src = ks_params.src_offset + idx;
    let dst = ks_params.dst_offset + idx;
    ks_dst_k[dst] = ks_src_k[src];
    ks_dst_v[dst] = ks_src_v[src];
}

// ---------------------------------------------------------------------------
// attn_bwd_dq: dS[i,j] y dQ[i]
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> ad_do: array<f32>;
@group(0) @binding(1) var<storage, read> ad_k: array<f32>;
@group(0) @binding(2) var<storage, read> ad_v: array<f32>;
@group(0) @binding(3) var<storage, read> ad_p: array<f32>;
@group(0) @binding(4) var<storage, read_write> ad_ds: array<f32>;
@group(0) @binding(5) var<storage, read_write> ad_dq: array<f32>;
@group(0) @binding(6) var<storage, read> ad_params: AttnParams;

var<workgroup> ad_buf: array<f32, 512>;
var<workgroup> ad_red: array<f32, 64>;

@compute @workgroup_size(64)
fn attn_bwd_dq(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let t = ad_params.t;
    let n_heads = ad_params.n_heads;
    let head_dim = ad_params.head_dim;
    let scale = ad_params.scale;
    let i = wid.x;
    let h = wid.y;
    if (i >= t || h >= n_heads) {
        return;
    }
    let base_i = (i * n_heads + h) * head_dim;
    let p_base = (h * t + i) * t;

    // 1) dP[i,j] = dO_i · V_j (j <= i)
    for (var j: u32 = lid.x; j < t; j = j + ATTN_THREADS) {
        var dp: f32 = 0.0;
        if (j <= i) {
            let base_j = (j * n_heads + h) * head_dim;
            for (var d: u32 = 0u; d < head_dim; d = d + 1u) {
                dp = dp + ad_do[base_i + d] * ad_v[base_j + d];
            }
        }
        ad_buf[j] = dp;
    }
    workgroupBarrier();

    // 2) row_dot = Σ_j P[i,j] · dP[i,j]
    var local_dot: f32 = 0.0;
    for (var j: u32 = lid.x; j < t; j = j + ATTN_THREADS) {
        if (j <= i) {
            local_dot = local_dot + ad_p[p_base + j] * ad_buf[j];
        }
    }
    ad_red[lid.x] = local_dot;
    workgroupBarrier();
    var s: u32 = 32u;
    loop {
        if (s == 0u) {
            break;
        }
        if (lid.x < s) {
            ad_red[lid.x] = ad_red[lid.x] + ad_red[lid.x + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    let row_dot = ad_red[0];
    workgroupBarrier();

    // 3) dS[i,j] = P[i,j] · (dP[i,j] - row_dot)
    for (var j: u32 = lid.x; j < t; j = j + ATTN_THREADS) {
        var ds: f32 = 0.0;
        if (j <= i) {
            ds = ad_p[p_base + j] * (ad_buf[j] - row_dot);
        }
        ad_buf[j] = ds;
        ad_ds[p_base + j] = ds;
    }
    workgroupBarrier();

    // 4) dQ[i] = scale · Σ_j dS[i,j] K_j
    for (var d: u32 = lid.x; d < head_dim; d = d + ATTN_THREADS) {
        var acc: f32 = 0.0;
        for (var j: u32 = 0u; j <= i; j = j + 1u) {
            let base_j = (j * n_heads + h) * head_dim;
            acc = acc + ad_buf[j] * ad_k[base_j + d];
        }
        ad_dq[base_i + d] = acc * scale;
    }
}

// ---------------------------------------------------------------------------
// attn_bwd_dkv: dK[j] y dV[j]
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> ak_q: array<f32>;
@group(0) @binding(1) var<storage, read> ak_do: array<f32>;
@group(0) @binding(2) var<storage, read> ak_p: array<f32>;
@group(0) @binding(3) var<storage, read> ak_ds: array<f32>;
@group(0) @binding(4) var<storage, read_write> ak_dk: array<f32>;
@group(0) @binding(5) var<storage, read_write> ak_dv: array<f32>;
@group(0) @binding(6) var<storage, read> ak_params: AttnParams;

@compute @workgroup_size(64)
fn attn_bwd_dkv(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let t = ak_params.t;
    let n_heads = ak_params.n_heads;
    let head_dim = ak_params.head_dim;
    let scale = ak_params.scale;
    let j = wid.x;
    let h = wid.y;
    if (j >= t || h >= n_heads) {
        return;
    }
    let base_j = (j * n_heads + h) * head_dim;
    for (var d: u32 = lid.x; d < head_dim; d = d + ATTN_THREADS) {
        var acc_k: f32 = 0.0;
        var acc_v: f32 = 0.0;
        for (var i: u32 = j; i < t; i = i + 1u) {
            let base_i = (i * n_heads + h) * head_dim;
            let idx = (h * t + i) * t + j;
            acc_k = acc_k + ak_ds[idx] * ak_q[base_i + d];
            acc_v = acc_v + ak_p[idx] * ak_do[base_i + d];
        }
        ak_dk[base_j + d] = acc_k * scale;
        ak_dv[base_j + d] = acc_v;
    }
}
