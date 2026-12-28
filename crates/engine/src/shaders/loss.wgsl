// RA-LoRA · loss.wgsl
// Cross-entropy media sobre tokens con logits [T, V]:
//
//   cross_entropy_fwd : loss[t] = -log softmax(logits[t])[target[t]]
//   loss_reduce       : loss_mean = (Σ_t loss[t]) / T        (1 workgroup)
//   cross_entropy_bwd : dLogits[t,v] = (softmax(logits[t])[v] - onehot) / T
//
// target >= vocab se ignora (loss 0, dLogits 0). Sólo f32, sin atomics.

struct LossParams {
    tokens: u32,
    vocab: u32,
    inv_tokens: f32,
    pad: u32,
}

const CE_THREADS: u32 = 64u;

// ---------------------------------------------------------------------------
// cross_entropy_fwd — workgroup por token
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> cf_logits: array<f32>;
@group(0) @binding(1) var<storage, read> cf_targets: array<u32>;
@group(0) @binding(2) var<storage, read_write> cf_loss: array<f32>;
@group(0) @binding(3) var<storage, read> cf_params: LossParams;

var<workgroup> cf_red: array<f32, 64>;

@compute @workgroup_size(64)
fn cross_entropy_fwd(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tokens = cf_params.tokens;
    let vocab = cf_params.vocab;
    let t = wid.x;
    if (t >= tokens) {
        return;
    }
    let tgt = cf_targets[t];
    if (tgt >= vocab) {
        if (lid.x == 0u) {
            cf_loss[t] = 0.0;
        }
        return;
    }
    let base = t * vocab;
    var local_max: f32 = -1.0e30;
    for (var v: u32 = lid.x; v < vocab; v = v + CE_THREADS) {
        local_max = max(local_max, cf_logits[base + v]);
    }
    cf_red[lid.x] = local_max;
    workgroupBarrier();
    var s: u32 = 32u;
    loop {
        if (s == 0u) {
            break;
        }
        if (lid.x < s) {
            cf_red[lid.x] = max(cf_red[lid.x], cf_red[lid.x + s]);
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    let row_max = cf_red[0];
    workgroupBarrier();

    var local_sum: f32 = 0.0;
    for (var v: u32 = lid.x; v < vocab; v = v + CE_THREADS) {
        local_sum = local_sum + exp(cf_logits[base + v] - row_max);
    }
    cf_red[lid.x] = local_sum;
    workgroupBarrier();
    s = 32u;
    loop {
        if (s == 0u) {
            break;
        }
        if (lid.x < s) {
            cf_red[lid.x] = cf_red[lid.x] + cf_red[lid.x + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    if (lid.x == 0u) {
        let log_z = row_max + log(cf_red[0]);
        cf_loss[t] = log_z - cf_logits[base + tgt];
    }
}

// ---------------------------------------------------------------------------
// cross_entropy_bwd — workgroup por token, sobrescribe dLogits
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> cb_logits: array<f32>;
@group(0) @binding(1) var<storage, read> cb_targets: array<u32>;
@group(0) @binding(2) var<storage, read_write> cb_dlogits: array<f32>;
@group(0) @binding(3) var<storage, read> cb_params: LossParams;

var<workgroup> cb_red: array<f32, 64>;

@compute @workgroup_size(64)
fn cross_entropy_bwd(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tokens = cb_params.tokens;
    let vocab = cb_params.vocab;
    let inv_tokens = cb_params.inv_tokens;
    let t = wid.x;
    if (t >= tokens) {
        return;
    }
    let tgt = cb_targets[t];
    let base = t * vocab;
    if (tgt >= vocab) {
        for (var v: u32 = lid.x; v < vocab; v = v + CE_THREADS) {
            cb_dlogits[base + v] = 0.0;
        }
        return;
    }
    var local_max: f32 = -1.0e30;
    for (var v: u32 = lid.x; v < vocab; v = v + CE_THREADS) {
        local_max = max(local_max, cb_logits[base + v]);
    }
    cb_red[lid.x] = local_max;
    workgroupBarrier();
    var s: u32 = 32u;
    loop {
        if (s == 0u) {
            break;
        }
        if (lid.x < s) {
            cb_red[lid.x] = max(cb_red[lid.x], cb_red[lid.x + s]);
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    let row_max = cb_red[0];
    workgroupBarrier();

    var local_sum: f32 = 0.0;
    for (var v: u32 = lid.x; v < vocab; v = v + CE_THREADS) {
        local_sum = local_sum + exp(cb_logits[base + v] - row_max);
    }
    cb_red[lid.x] = local_sum;
    workgroupBarrier();
    s = 32u;
    loop {
        if (s == 0u) {
            break;
        }
        if (lid.x < s) {
            cb_red[lid.x] = cb_red[lid.x] + cb_red[lid.x + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    let inv_sum = 1.0 / cb_red[0];
    for (var v: u32 = lid.x; v < vocab; v = v + CE_THREADS) {
        let p = exp(cb_logits[base + v] - row_max) * inv_sum;
        var onehot: f32 = 0.0;
        if (v == tgt) {
            onehot = 1.0;
        }
        cb_dlogits[base + v] = (p - onehot) * inv_tokens;
    }
}

// ---------------------------------------------------------------------------
// loss_reduce — 1 workgroup de 64 hilos sobre loss_per_token[0..tokens)
// ---------------------------------------------------------------------------
@group(0) @binding(0) var<storage, read> lr_losses: array<f32>;
@group(0) @binding(1) var<storage, read_write> lr_out: array<f32>;
@group(0) @binding(2) var<storage, read> lr_params: LossParams;

var<workgroup> lr_red: array<f32, 64>;

@compute @workgroup_size(64)
fn loss_reduce(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tokens = lr_params.tokens;
    var acc: f32 = 0.0;
    for (var t: u32 = lid.x; t < tokens; t = t + CE_THREADS) {
        acc = acc + lr_losses[t];
    }
    lr_red[lid.x] = acc;
    workgroupBarrier();
    var s: u32 = 32u;
    loop {
        if (s == 0u) {
            break;
        }
        if (lid.x < s) {
            lr_red[lid.x] = lr_red[lid.x] + lr_red[lid.x + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    if (lid.x == 0u) {
        lr_out[0] = lr_red[0] * lr_params.inv_tokens;
    }
}
