// RA-LoRA · adamw.wgsl
// AdamW minimalista sobre los adaptadores LoRA (A, B) y cualquier otro tensor
// de parámetros con gradiente. Todo el estado vive en GPU:
//
//   adamw_inc_step : state.step += 1        (1 hilo, 1 workgroup)
//   adamw_update   : actualización AdamW desacoplada (weight decay decoupled)
//
// El contador de paso se incrementa en GPU para que el hot path no requiera
// ninguna escritura host→GPU (queue.write_buffer) por iteración.
//
// Dispatch de adamw_inc_step  : (1, 1, 1)
// Dispatch de adamw_update    : (min(ceil(numel/64), max_wg),
//                                 ceil(numel / (64 * wg_x)), 1)

struct AdamState {
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
    step: u32,
    pad3: u32,
    pad4: u32,
    pad5: u32,
};

@group(0) @binding(0) var<storage, read_write> aw_state: AdamState;
@group(0) @binding(1) var<storage, read_write> aw_param: array<f32>;
@group(0) @binding(2) var<storage, read> aw_grad: array<f32>;
@group(0) @binding(3) var<storage, read_write> aw_m: array<f32>;
@group(0) @binding(4) var<storage, read_write> aw_v: array<f32>;

@compute @workgroup_size(1)
fn adamw_inc_step() {
    aw_state.step = aw_state.step + 1u;
}

@compute @workgroup_size(64)
fn adamw_update(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let numel = arrayLength(&aw_param);
    let idx = (wid.y * nwg.x + wid.x) * 64u + lid.x;
    if (idx >= numel) {
        return;
    }

    let lr = aw_state.lr;
    let b1 = aw_state.beta1;
    let b2 = aw_state.beta2;
    let t = f32(aw_state.step);

    let g = aw_grad[idx];
    let m = b1 * aw_m[idx] + (1.0 - b1) * g;
    let v = b2 * aw_v[idx] + (1.0 - b2) * g * g;
    aw_m[idx] = m;
    aw_v[idx] = v;

    // Corrección de sesgo (pow con exponente entero convertido a f32).
    let m_hat = m / (1.0 - pow(b1, t));
    let v_hat = v / (1.0 - pow(b2, t));

    let p = aw_param[idx];
    // Weight decay desacoplado (AdamW): p *= (1 - lr·wd); luego paso Adam.
    let decayed = p * (1.0 - lr * aw_state.weight_decay);
    aw_param[idx] = decayed - lr * m_hat / (sqrt(v_hat) + aw_state.eps);
}
