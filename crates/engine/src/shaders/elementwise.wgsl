// RA-LoRA · elementwise.wgsl
// Kernels auxiliares del Transformer mínimo (todos f32, sin atomics):
//   embedding_gather : out[t,:] = table[ids[t],:]
//   ew_add           : out = a + b
//   ew_add_assign    : dst += src
//   ew_copy          : out = src
//   gelu_fwd         : GELU(x) con aproximación tanh
//   gelu_bwd         : dx = dy * GELU'(x)

struct EmbParams {
    tokens: u32,
    dim: u32,
    vocab: u32,
    pad: u32,
}

struct EwParams {
    n: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

// ---------------------------------------------------------------------------
// embedding_gather
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> emb_ids: array<u32>;
@group(0) @binding(1) var<storage, read> emb_table: array<f32>;
@group(0) @binding(2) var<storage, read_write> emb_out: array<f32>;
@group(0) @binding(3) var<storage, read> emb_params: EmbParams;

@compute @workgroup_size(64)
fn embedding_gather(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let dim = emb_params.dim;
    let total = emb_params.tokens * dim;
    let idx = (wid.y * nwg.x + wid.x) * 64u + lid.x;
    if (idx >= total) {
        return;
    }
    let t = idx / dim;
    let i = idx % dim;
    let id = emb_ids[t];
    if (id >= emb_params.vocab) {
        emb_out[idx] = 0.0;
    } else {
        emb_out[idx] = emb_table[id * dim + i];
    }
}

// ---------------------------------------------------------------------------
// embedding_bwd: dTable[v, i] = Σ_{t: ids[t] == v} dX[t, i]
// Un hilo por elemento (v, i); dispatch lineal (2D si excede max_wg).
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> eb_ids: array<u32>;
@group(0) @binding(1) var<storage, read> eb_dx: array<f32>;
@group(0) @binding(2) var<storage, read_write> eb_dtable: array<f32>;
@group(0) @binding(3) var<storage, read> eb_params: EmbParams;

@compute @workgroup_size(64)
fn embedding_bwd(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let dim = eb_params.dim;
    let tokens = eb_params.tokens;
    let vocab = eb_params.vocab;
    let idx = (wid.y * nwg.x + wid.x) * 64u + lid.x;
    if (idx >= vocab * dim) {
        return;
    }
    let v = idx / dim;
    let i = idx % dim;
    var acc: f32 = 0.0;
    for (var t: u32 = 0u; t < tokens; t = t + 1u) {
        if (eb_ids[t] == v) {
            acc = acc + eb_dx[t * dim + i];
        }
    }
    eb_dtable[idx] = acc;
}

// ---------------------------------------------------------------------------
// ew_add: out = a + b
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> add_a: array<f32>;
@group(0) @binding(1) var<storage, read> add_b: array<f32>;
@group(0) @binding(2) var<storage, read_write> add_out: array<f32>;
@group(0) @binding(3) var<storage, read> add_params: EwParams;

@compute @workgroup_size(64)
fn ew_add(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let idx = (wid.y * nwg.x + wid.x) * 64u + lid.x;
    if (idx >= add_params.n) {
        return;
    }
    add_out[idx] = add_a[idx] + add_b[idx];
}

// ---------------------------------------------------------------------------
// ew_add_assign: dst += src
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> aa_src: array<f32>;
@group(0) @binding(1) var<storage, read_write> aa_dst: array<f32>;
@group(0) @binding(2) var<storage, read> aa_params: EwParams;

@compute @workgroup_size(64)
fn ew_add_assign(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let idx = (wid.y * nwg.x + wid.x) * 64u + lid.x;
    if (idx >= aa_params.n) {
        return;
    }
    aa_dst[idx] = aa_dst[idx] + aa_src[idx];
}

// ---------------------------------------------------------------------------
// ew_copy: out = src
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> cp_src: array<f32>;
@group(0) @binding(1) var<storage, read_write> cp_dst: array<f32>;
@group(0) @binding(2) var<storage, read> cp_params: EwParams;

@compute @workgroup_size(64)
fn ew_copy(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let idx = (wid.y * nwg.x + wid.x) * 64u + lid.x;
    if (idx >= cp_params.n) {
        return;
    }
    cp_dst[idx] = cp_src[idx];
}

// ---------------------------------------------------------------------------
// gelu_fwd: y = 0.5 x (1 + tanh(c (x + 0.044715 x³)))
// ---------------------------------------------------------------------------
const GELU_C: f32 = 0.7978845608;

@group(0) @binding(0) var<storage, read> gf_x: array<f32>;
@group(0) @binding(1) var<storage, read_write> gf_y: array<f32>;
@group(0) @binding(2) var<storage, read> gf_params: EwParams;

@compute @workgroup_size(64)
fn gelu_fwd(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let idx = (wid.y * nwg.x + wid.x) * 64u + lid.x;
    if (idx >= gf_params.n) {
        return;
    }
    let x = gf_x[idx];
    let u = GELU_C * (x + 0.044715 * x * x * x);
    gf_y[idx] = 0.5 * x * (1.0 + tanh(u));
}

// ---------------------------------------------------------------------------
// gelu_bwd: dx = dy * d/dx GELU(x)
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> gb_x: array<f32>;
@group(0) @binding(1) var<storage, read> gb_dy: array<f32>;
@group(0) @binding(2) var<storage, read_write> gb_dx: array<f32>;
@group(0) @binding(3) var<storage, read> gb_params: EwParams;

@compute @workgroup_size(64)
fn gelu_bwd(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let idx = (wid.y * nwg.x + wid.x) * 64u + lid.x;
    if (idx >= gb_params.n) {
        return;
    }
    let x = gb_x[idx];
    let u = GELU_C * (x + 0.044715 * x * x * x);
    let t = tanh(u);
    let du = GELU_C * (1.0 + 3.0 * 0.044715 * x * x);
    let grad = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du;
    gb_dx[idx] = gb_dy[idx] * grad;
}
