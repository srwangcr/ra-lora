//! Transformer decoder mínimo (`TinyModel`) sobre WGSL/Vulkan.
//!
//! Arquitectura (pre-norm, sin biases, GELU tanh, RoPE):
//!
//! ```text
//! x = embedding[input_ids]                     (congelado)
//! por capa: x = x + Wo · attn(rope(Q), rope(K), V)
//!           x = x + Wdown · gelu(Wup · rmsnorm(x))
//! logits = lm_head(rmsnorm_final(x)) · Wᵀ + LoRA
//! ```
//!
//! Todas las lineales (Q, K, V, O, up, down y `lm_head`) llevan adaptadores
//! LoRA y reutilizan **sin cambios** `forward.wgsl` y `backward.wgsl`. Los
//! kernels nuevos (`rmsnorm.wgsl`, `attention.wgsl`, `elementwise.wgsl`,
//! `loss.wgsl`) implementan el resto del bloque y la pérdida cross-entropy.
//!
//! ## Contrato de memoria
//!
//! `TinyModel::new` es el **único** punto de asignación: todos los buffers,
//! pipelines y bind groups se crean dentro de la [`VramArena`]. `encode_*` no
//! asigna nada (ni VRAM ni bind groups); sólo codifica dispatches sobre un
//! `CommandEncoder` ya existente. `write_input_ids`/`write_target_ids`
//! escriben sobre buffers preasignados.

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::device::{create_shader_module_checked, GpuContext};
use crate::error::{EngineError, Result};
use crate::memory::VramArena;
use crate::pipeline::{
    bind_group, checked_workgroups, compute_pipeline, linear_grid, storage_layout,
};
use crate::reference_transformer::{random_cpu_weights, rope_tables, CpuTinyWeights};

const FORWARD_WGSL: &str = include_str!("shaders/forward.wgsl");
const BACKWARD_WGSL: &str = include_str!("shaders/backward.wgsl");
const RMSNORM_WGSL: &str = include_str!("shaders/rmsnorm.wgsl");
const ELEMENTWISE_WGSL: &str = include_str!("shaders/elementwise.wgsl");
const ATTENTION_WGSL: &str = include_str!("shaders/attention.wgsl");
const LOSS_WGSL: &str = include_str!("shaders/loss.wgsl");

/// Longitud máxima de secuencia soportada por los kernels de atención.
pub const MAX_SEQ_LEN: usize = 512;

// ---------------------------------------------------------------------------
// Configuración
// ---------------------------------------------------------------------------

/// Configuración del `TinyModel`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TinyModelConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub seq_len: usize,
    pub lora_rank: usize,
    /// Alpha de LoRA (todos los adaptadores comparten `scale = alpha / rank`).
    pub lora_alpha: f32,
    pub rms_eps: f32,
    pub rope_theta: f32,
    /// Entrenar todos los parámetros base (embeddings, pesos lineales y γ de
    /// RMSNorm) además de los adaptadores LoRA.
    #[serde(default)]
    pub full_ft: bool,
}

impl Default for TinyModelConfig {
    fn default() -> Self {
        Self {
            vocab_size: 4096,
            d_model: 256,
            n_layers: 4,
            n_heads: 4,
            seq_len: 256,
            lora_rank: 8,
            lora_alpha: 16.0,
            rms_eps: 1e-5,
            rope_theta: 10_000.0,
            full_ft: false,
        }
    }
}

impl TinyModelConfig {
    /// Dimensión oculta del MLP (`4 · d_model`).
    pub fn d_ff(&self) -> usize {
        4 * self.d_model
    }

    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    pub fn lora_scale(&self) -> f32 {
        self.lora_alpha / self.lora_rank as f32
    }

    /// Parámetros congelados (embeddings, pesos base, γ de RMSNorm).
    pub fn num_base_params(&self) -> usize {
        let d = self.d_model;
        let d_ff = self.d_ff();
        let per_layer = 2 * d // rmsnorm γ
            + 4 * d * d // q,k,v,o
            + 2 * d * d_ff; // up, down
        self.vocab_size * d + self.n_layers * per_layer + d + self.vocab_size * d
    }

    /// Total de parámetros entrenables según el modo (`full_ft` entrena base +
    /// LoRA; el modo por defecto sólo LoRA).
    pub fn num_trainable_params(&self) -> usize {
        if self.full_ft {
            self.num_base_params() + self.num_lora_params()
        } else {
            self.num_lora_params()
        }
    }

    /// Parámetros LoRA entrenables (A y B de todas las lineales, incluido lm_head).
    pub fn num_lora_params(&self) -> usize {
        let d = self.d_model;
        let d_ff = self.d_ff();
        let r = self.lora_rank;
        let per_layer = 4 * (r * d + d * r) // q,k,v,o
            + (r * d + d_ff * r) // up
            + (r * d_ff + d * r); // down
        self.n_layers * per_layer + (r * d + self.vocab_size * r)
    }

    pub fn validate(&self) -> Result<()> {
        let bad = |msg: String| Err(EngineError::InvalidConfig(msg));
        if self.vocab_size < 2 {
            return bad(format!("vocab_size debe ser >= 2 (recibido {})", self.vocab_size));
        }
        if self.d_model == 0 || self.n_layers == 0 || self.n_heads == 0 || self.seq_len == 0 {
            return bad("d_model, n_layers, n_heads y seq_len deben ser > 0".into());
        }
        if self.lora_rank == 0 {
            return bad("lora_rank debe ser > 0".into());
        }
        if self.d_model % self.n_heads != 0 {
            return bad(format!(
                "d_model={} no es múltiplo de n_heads={}",
                self.d_model, self.n_heads
            ));
        }
        if self.head_dim() % 2 != 0 {
            return bad(format!(
                "head_dim={} debe ser par para RoPE",
                self.head_dim()
            ));
        }
        if self.seq_len > MAX_SEQ_LEN {
            return bad(format!(
                "seq_len={} supera el máximo soportado ({MAX_SEQ_LEN})",
                self.seq_len
            ));
        }
        if self.seq_len < 2 {
            return bad("seq_len debe ser >= 2".into());
        }
        if !self.lora_alpha.is_finite() || self.lora_alpha == 0.0 {
            return bad(format!("lora_alpha inválido: {}", self.lora_alpha));
        }
        if !self.rms_eps.is_finite() || self.rms_eps <= 0.0 {
            return bad(format!("rms_eps inválido: {}", self.rms_eps));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return bad(format!("rope_theta inválido: {}", self.rope_theta));
        }
        let t = self.seq_len as u64;
        let d = self.d_model as u64;
        let v = self.vocab_size as u64;
        for (name, elems) in [
            ("T·V (logits)", t * v),
            ("T·d_model", t * d),
            ("H·T·T (atención)", self.n_heads as u64 * t * t),
            ("T·d_ff", t * self.d_ff() as u64),
        ] {
            if elems > u32::MAX as u64 {
                return bad(format!("{name}={elems} excede la indexación u32 de los shaders"));
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Parámetros de kernels (layouts compatibles con los shaders)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct LinearParams {
    m: u32,
    n: u32,
    k: u32,
    r: u32,
    scale: f32,
    loss_scale: f32,
    pad0: u32,
    pad1: u32,
}
const _: () = assert!(std::mem::size_of::<LinearParams>() == 32);

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct RmsParams {
    pub(crate) rows: u32,
    pub(crate) dim: u32,
    pub(crate) eps: f32,
    pub(crate) pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct EmbParams {
    pub(crate) tokens: u32,
    pub(crate) dim: u32,
    pub(crate) vocab: u32,
    pub(crate) pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct EwParams {
    pub(crate) n: u32,
    pub(crate) pad0: u32,
    pub(crate) pad1: u32,
    pub(crate) pad2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct RopeParams {
    pub(crate) rows: u32,
    pub(crate) n_heads: u32,
    pub(crate) head_dim: u32,
    pub(crate) half: u32,
    pub(crate) pos_offset: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct AttnParams {
    pub(crate) t: u32,
    pub(crate) n_heads: u32,
    pub(crate) head_dim: u32,
    pub(crate) scale: f32,
    pub(crate) pos_offset: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct StoreParams {
    pub(crate) count: u32,
    pub(crate) src_offset: u32,
    pub(crate) dst_offset: u32,
    pub(crate) pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct LossParams {
    pub(crate) tokens: u32,
    pub(crate) vocab: u32,
    pub(crate) inv_tokens: f32,
    pub(crate) pad: u32,
}

// ---------------------------------------------------------------------------
// Helpers de init
// ---------------------------------------------------------------------------

fn alloc_params<T: Pod>(ctx: &GpuContext, arena: &mut VramArena, label: &str, value: &T) -> Result<wgpu::Buffer> {
    let buf = arena.alloc(
        &ctx.device,
        label,
        std::mem::size_of::<T>() as u64,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    )?;
    ctx.queue.write_buffer(&buf, 0, bytemuck::bytes_of(value));
    Ok(buf)
}

fn alloc_f32_buf(
    ctx: &GpuContext,
    arena: &mut VramArena,
    label: &str,
    elements: usize,
    copy_dst: bool,
) -> Result<wgpu::Buffer> {
    let extra = if copy_dst {
        wgpu::BufferUsages::COPY_DST
    } else {
        wgpu::BufferUsages::empty()
    };
    arena.alloc_f32(&ctx.device, label, elements, extra)
}

fn alloc_u32_buf(
    ctx: &GpuContext,
    arena: &mut VramArena,
    label: &str,
    elements: usize,
) -> Result<wgpu::Buffer> {
    arena.alloc(
        &ctx.device,
        label,
        (elements as u64) * 4,
        wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
    )
}

fn dim_grid(x: usize, y: usize, what: &str, max: u32) -> Result<(u32, u32)> {
    Ok((
        checked_workgroups(x as u64, max, what)?,
        checked_workgroups(y as u64, max, what)?,
    ))
}

/// Una llamada de compute pre-codificada (pipeline + bind group + grid).
pub(crate) struct Call {
    pipe: wgpu::ComputePipeline,
    bg: wgpu::BindGroup,
    grid: (u32, u32),
}

impl Call {
    fn submit(&self, pass: &mut wgpu::ComputePass<'_>) {
        pass.set_pipeline(&self.pipe);
        pass.set_bind_group(0, &self.bg, &[]);
        pass.dispatch_workgroups(self.grid.0, self.grid.1, 1);
    }
}

// ---------------------------------------------------------------------------
// Pipelines y layouts compartidos
// ---------------------------------------------------------------------------

#[allow(dead_code)] // los buffers se conservan vivos aunque sólo los use un bind group
pub(crate) struct Pipelines {
    // layouts
    l_rrwr: wgpu::BindGroupLayout,     // (read, read, write, read)
    l_fb: wgpu::BindGroupLayout,       // (r,r,r,r,w,r)
    l_rw3_ro: wgpu::BindGroupLayout,   // (r,w,r)
    l_rms_fwd: wgpu::BindGroupLayout,  // (r,r,w,w,r)
    l_rms_dg: wgpu::BindGroupLayout,   // (r,r,r,w,r)
    l_rope: wgpu::BindGroupLayout,     // (w,r,r,r)
    l_attn_fwd: wgpu::BindGroupLayout, // (r,r,r,w,w,r)
    l_attn_cache: wgpu::BindGroupLayout, // (r,r,r,w,r)
    l_attn_bwd: wgpu::BindGroupLayout, // (r,r,r,r,w,w,r)

    // linear (shaders existentes)
    p_fa: wgpu::ComputePipeline,
    p_fb: wgpu::ComputePipeline,
    p_gh: wgpu::ComputePipeline,
    p_gb: wgpu::ComputePipeline,
    p_ga: wgpu::ComputePipeline,
    p_gw: wgpu::ComputePipeline,
    p_gx: wgpu::ComputePipeline,

    // kernels nuevos
    p_rms_fwd: wgpu::ComputePipeline,
    p_rms_bwd: wgpu::ComputePipeline,
    p_rms_dgamma: wgpu::ComputePipeline,
    p_rope_fwd: wgpu::ComputePipeline,
    p_rope_bwd: wgpu::ComputePipeline,
    p_attn_fwd: wgpu::ComputePipeline,
    p_attn_cached: wgpu::ComputePipeline,
    p_kv_store: wgpu::ComputePipeline,
    p_attn_dq: wgpu::ComputePipeline,
    p_attn_dkv: wgpu::ComputePipeline,
    p_emb: wgpu::ComputePipeline,
    p_emb_bwd: wgpu::ComputePipeline,
    p_add: wgpu::ComputePipeline,
    p_add_assign: wgpu::ComputePipeline,
    p_copy: wgpu::ComputePipeline,
    p_gelu_fwd: wgpu::ComputePipeline,
    p_gelu_bwd: wgpu::ComputePipeline,
    p_ce_fwd: wgpu::ComputePipeline,
    p_ce_bwd: wgpu::ComputePipeline,
    p_loss_reduce: wgpu::ComputePipeline,
}

impl Pipelines {
    fn new(ctx: &GpuContext) -> Result<Self> {
        let device = &ctx.device;
        let m_forward = create_shader_module_checked(device, "forward.wgsl", FORWARD_WGSL)?;
        let m_backward = create_shader_module_checked(device, "backward.wgsl", BACKWARD_WGSL)?;
        let m_rms = create_shader_module_checked(device, "rmsnorm.wgsl", RMSNORM_WGSL)?;
        let m_ew = create_shader_module_checked(device, "elementwise.wgsl", ELEMENTWISE_WGSL)?;
        let m_attn = create_shader_module_checked(device, "attention.wgsl", ATTENTION_WGSL)?;
        let m_loss = create_shader_module_checked(device, "loss.wgsl", LOSS_WGSL)?;

        let l_rrwr = storage_layout(device, "tiny.l_rrwr", &[(0, true), (1, true), (2, false), (3, true)]);
        let l_fb = storage_layout(
            device,
            "tiny.l_fb",
            &[(0, true), (1, true), (2, true), (3, true), (4, false), (5, true)],
        );
        let l_rw3_ro = storage_layout(device, "tiny.l_rw3_ro", &[(0, true), (1, false), (2, true)]);
        let l_rms_fwd = storage_layout(
            device,
            "tiny.l_rms_fwd",
            &[(0, true), (1, true), (2, false), (3, false), (4, true)],
        );
        let l_rms_dg = storage_layout(
            device,
            "tiny.l_rms_dg",
            &[(0, true), (1, true), (2, true), (3, false), (4, true)],
        );
        let l_rope = storage_layout(
            device,
            "tiny.l_rope",
            &[(0, false), (1, true), (2, true), (3, true)],
        );
        let l_attn_fwd = storage_layout(
            device,
            "tiny.l_attn_fwd",
            &[(0, true), (1, true), (2, true), (3, false), (4, false), (5, true)],
        );
        let l_attn_cache = storage_layout(
            device,
            "tiny.l_attn_cache",
            &[(0, true), (1, true), (2, true), (3, false), (4, true)],
        );
        let l_attn_bwd = storage_layout(
            device,
            "tiny.l_attn_bwd",
            &[
                (0, true),
                (1, true),
                (2, true),
                (3, true),
                (4, false),
                (5, false),
                (6, true),
            ],
        );

        let p = |label: &str, module: &wgpu::ShaderModule, entry: &str, layout: &wgpu::BindGroupLayout| {
            compute_pipeline(device, label, module, entry, layout)
        };

        Ok(Self {
            p_fa: p("tiny.forward_a", &m_forward, "forward_a", &l_rrwr)?,
            p_fb: p("tiny.forward_b", &m_forward, "forward_b", &l_fb)?,
            p_gh: p("tiny.grad_h", &m_backward, "grad_h", &l_rrwr)?,
            p_gb: p("tiny.grad_b", &m_backward, "grad_b", &l_rrwr)?,
            p_ga: p("tiny.grad_a", &m_backward, "grad_a", &l_rrwr)?,
            p_gw: p("tiny.grad_w", &m_backward, "grad_w", &l_rrwr)?,
            p_gx: p("tiny.grad_x", &m_backward, "grad_x", &l_fb)?,

            p_rms_fwd: p("tiny.rmsnorm_fwd", &m_rms, "rmsnorm_fwd", &l_rms_fwd)?,
            p_rms_bwd: p("tiny.rmsnorm_bwd_dx", &m_rms, "rmsnorm_bwd_dx", &l_fb)?,
            p_rms_dgamma: p("tiny.rmsnorm_bwd_dgamma", &m_rms, "rmsnorm_bwd_dgamma", &l_rms_dg)?,
            p_rope_fwd: p("tiny.rope_fwd", &m_attn, "rope_fwd", &l_rope)?,
            p_rope_bwd: p("tiny.rope_bwd", &m_attn, "rope_bwd", &l_rope)?,
            p_attn_fwd: p("tiny.attn_fwd", &m_attn, "attn_fwd", &l_attn_fwd)?,
            p_attn_cached: p("tiny.attn_cached", &m_attn, "attn_cached", &l_attn_cache)?,
            p_kv_store: p("tiny.kv_store", &m_attn, "kv_store", &l_rms_fwd)?,
            p_attn_dq: p("tiny.attn_bwd_dq", &m_attn, "attn_bwd_dq", &l_attn_bwd)?,
            p_attn_dkv: p("tiny.attn_bwd_dkv", &m_attn, "attn_bwd_dkv", &l_attn_bwd)?,
            p_emb: p("tiny.embedding_gather", &m_ew, "embedding_gather", &l_rrwr)?,
            p_emb_bwd: p("tiny.embedding_bwd", &m_ew, "embedding_bwd", &l_rrwr)?,
            p_add: p("tiny.ew_add", &m_ew, "ew_add", &l_rrwr)?,
            p_add_assign: p("tiny.ew_add_assign", &m_ew, "ew_add_assign", &l_rw3_ro)?,
            p_copy: p("tiny.ew_copy", &m_ew, "ew_copy", &l_rw3_ro)?,
            p_gelu_fwd: p("tiny.gelu_fwd", &m_ew, "gelu_fwd", &l_rw3_ro)?,
            p_gelu_bwd: p("tiny.gelu_bwd", &m_ew, "gelu_bwd", &l_rrwr)?,
            p_ce_fwd: p("tiny.ce_fwd", &m_loss, "cross_entropy_fwd", &l_rrwr)?,
            p_ce_bwd: p("tiny.ce_bwd", &m_loss, "cross_entropy_bwd", &l_rrwr)?,
            p_loss_reduce: p("tiny.loss_reduce", &m_loss, "loss_reduce", &l_rw3_ro)?,

            l_rrwr,
            l_fb,
            l_rw3_ro,
            l_rms_fwd,
            l_rms_dg,
            l_rope,
            l_attn_fwd,
            l_attn_cache,
            l_attn_bwd,
        })
    }
}

// ---------------------------------------------------------------------------
// Constructores de llamadas elementales
// ---------------------------------------------------------------------------

fn make_rms_fwd(
    ctx: &GpuContext,
    arena: &mut VramArena,
    pl: &Pipelines,
    label: &str,
    x: &wgpu::Buffer,
    gamma: &wgpu::Buffer,
    y: &wgpu::Buffer,
    inv: &wgpu::Buffer,
    params: &wgpu::Buffer,
    rows: usize,
) -> Result<Call> {
    let bg = bind_group(
        &ctx.device,
        label,
        &pl.l_rms_fwd,
        &[(0, x), (1, gamma), (2, y), (3, inv), (4, params)],
    )?;
    let _ = arena;
    Ok(Call {
        pipe: pl.p_rms_fwd.clone(),
        bg,
        grid: (checked_workgroups(rows as u64, ctx.limits.max_compute_workgroups_per_dimension, label)?, 1),
    })
}

fn make_rms_bwd(
    ctx: &GpuContext,
    pl: &Pipelines,
    label: &str,
    x: &wgpu::Buffer,
    gamma: &wgpu::Buffer,
    dy: &wgpu::Buffer,
    inv: &wgpu::Buffer,
    dx: &wgpu::Buffer,
    params: &wgpu::Buffer,
    rows: usize,
) -> Result<Call> {
    let bg = bind_group(
        &ctx.device,
        label,
        &pl.l_fb,
        &[(0, x), (1, gamma), (2, dy), (3, inv), (4, dx), (5, params)],
    )?;
    Ok(Call {
        pipe: pl.p_rms_bwd.clone(),
        bg,
        grid: (checked_workgroups(rows as u64, ctx.limits.max_compute_workgroups_per_dimension, label)?, 1),
    })
}

#[allow(clippy::too_many_arguments)]
fn make_rms_dgamma(
    ctx: &GpuContext,
    pl: &Pipelines,
    label: &str,
    x: &wgpu::Buffer,
    dy: &wgpu::Buffer,
    inv: &wgpu::Buffer,
    dgamma: &wgpu::Buffer,
    params: &wgpu::Buffer,
    dim: usize,
) -> Result<Call> {
    let bg = bind_group(
        &ctx.device,
        label,
        &pl.l_rms_dg,
        &[(0, x), (1, dy), (2, inv), (3, dgamma), (4, params)],
    )?;
    let grid = linear_grid(dim as u64, 64, ctx.limits.max_compute_workgroups_per_dimension)?;
    Ok(Call {
        pipe: pl.p_rms_dgamma.clone(),
        bg,
        grid,
    })
}

fn make_rope(
    ctx: &GpuContext,
    pl: &Pipelines,
    label: &str,
    forward: bool,
    x: &wgpu::Buffer,
    cos: &wgpu::Buffer,
    sin: &wgpu::Buffer,
    params: &wgpu::Buffer,
    total_pairs: usize,
) -> Result<Call> {
    let bg = bind_group(
        &ctx.device,
        label,
        &pl.l_rope,
        &[(0, x), (1, cos), (2, sin), (3, params)],
    )?;
    let grid = linear_grid(total_pairs as u64, 64, ctx.limits.max_compute_workgroups_per_dimension)?;
    Ok(Call {
        pipe: if forward { pl.p_rope_fwd.clone() } else { pl.p_rope_bwd.clone() },
        bg,
        grid,
    })
}

#[allow(clippy::too_many_arguments)]
fn make_attn_fwd(
    ctx: &GpuContext,
    pl: &Pipelines,
    label: &str,
    q: &wgpu::Buffer,
    k: &wgpu::Buffer,
    v: &wgpu::Buffer,
    p: &wgpu::Buffer,
    o: &wgpu::Buffer,
    params: &wgpu::Buffer,
    t: usize,
    n_heads: usize,
) -> Result<Call> {
    let bg = bind_group(
        &ctx.device,
        label,
        &pl.l_attn_fwd,
        &[(0, q), (1, k), (2, v), (3, p), (4, o), (5, params)],
    )?;
    let max = ctx.limits.max_compute_workgroups_per_dimension;
    Ok(Call {
        pipe: pl.p_attn_fwd.clone(),
        bg,
        grid: dim_grid(t, n_heads, label, max)?,
    })
}

#[allow(clippy::too_many_arguments)]
fn make_attn_cached(
    ctx: &GpuContext,
    pl: &Pipelines,
    label: &str,
    q: &wgpu::Buffer,
    k_cache: &wgpu::Buffer,
    v_cache: &wgpu::Buffer,
    o: &wgpu::Buffer,
    params: &wgpu::Buffer,
    n_heads: usize,
) -> Result<Call> {
    let bg = bind_group(
        &ctx.device,
        label,
        &pl.l_attn_cache,
        &[(0, q), (1, k_cache), (2, v_cache), (3, o), (4, params)],
    )?;
    let max = ctx.limits.max_compute_workgroups_per_dimension;
    Ok(Call {
        pipe: pl.p_attn_cached.clone(),
        bg,
        grid: dim_grid(1, n_heads, label, max)?,
    })
}

#[allow(clippy::too_many_arguments)]
fn make_kv_store(
    ctx: &GpuContext,
    pl: &Pipelines,
    label: &str,
    src_k: &wgpu::Buffer,
    src_v: &wgpu::Buffer,
    dst_k: &wgpu::Buffer,
    dst_v: &wgpu::Buffer,
    params: &wgpu::Buffer,
    dispatch_elements: usize,
) -> Result<Call> {
    let bg = bind_group(
        &ctx.device,
        label,
        &pl.l_rms_fwd,
        &[(0, src_k), (1, src_v), (2, dst_k), (3, dst_v), (4, params)],
    )?;
    let grid = linear_grid(
        dispatch_elements as u64,
        64,
        ctx.limits.max_compute_workgroups_per_dimension,
    )?;
    Ok(Call {
        pipe: pl.p_kv_store.clone(),
        bg,
        grid,
    })
}

fn make_ew_add_shared(
    ctx: &GpuContext,
    pl: &Pipelines,
    label: &str,
    a: &wgpu::Buffer,
    b: &wgpu::Buffer,
    out: &wgpu::Buffer,
    params: &wgpu::Buffer,
    n: usize,
) -> Result<Call> {
    let bg = bind_group(&ctx.device, label, &pl.l_rrwr, &[(0, a), (1, b), (2, out), (3, params)])?;
    let grid = linear_grid(n as u64, 64, ctx.limits.max_compute_workgroups_per_dimension)?;
    Ok(Call { pipe: pl.p_add.clone(), bg, grid })
}

fn make_ew_copy_shared(
    ctx: &GpuContext,
    pl: &Pipelines,
    label: &str,
    src: &wgpu::Buffer,
    dst: &wgpu::Buffer,
    params: &wgpu::Buffer,
    n: usize,
) -> Result<Call> {
    let bg = bind_group(&ctx.device, label, &pl.l_rw3_ro, &[(0, src), (1, dst), (2, params)])?;
    let grid = linear_grid(n as u64, 64, ctx.limits.max_compute_workgroups_per_dimension)?;
    Ok(Call { pipe: pl.p_copy.clone(), bg, grid })
}

fn make_gelu_fwd_shared(
    ctx: &GpuContext,
    pl: &Pipelines,
    label: &str,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
    params: &wgpu::Buffer,
    n: usize,
) -> Result<Call> {
    let bg = bind_group(&ctx.device, label, &pl.l_rw3_ro, &[(0, x), (1, y), (2, params)])?;
    let grid = linear_grid(n as u64, 64, ctx.limits.max_compute_workgroups_per_dimension)?;
    Ok(Call { pipe: pl.p_gelu_fwd.clone(), bg, grid })
}

#[allow(clippy::too_many_arguments)]
fn make_attn_dq(
    ctx: &GpuContext,
    pl: &Pipelines,
    label: &str,
    do_: &wgpu::Buffer,
    k: &wgpu::Buffer,
    v: &wgpu::Buffer,
    p: &wgpu::Buffer,
    ds: &wgpu::Buffer,
    dq: &wgpu::Buffer,
    params: &wgpu::Buffer,
    t: usize,
    n_heads: usize,
) -> Result<Call> {
    let bg = bind_group(
        &ctx.device,
        label,
        &pl.l_attn_bwd,
        &[(0, do_), (1, k), (2, v), (3, p), (4, ds), (5, dq), (6, params)],
    )?;
    let max = ctx.limits.max_compute_workgroups_per_dimension;
    Ok(Call {
        pipe: pl.p_attn_dq.clone(),
        bg,
        grid: dim_grid(t, n_heads, label, max)?,
    })
}

#[allow(clippy::too_many_arguments)]
fn make_attn_dkv(
    ctx: &GpuContext,
    pl: &Pipelines,
    label: &str,
    q: &wgpu::Buffer,
    do_: &wgpu::Buffer,
    p: &wgpu::Buffer,
    ds: &wgpu::Buffer,
    dk: &wgpu::Buffer,
    dv: &wgpu::Buffer,
    params: &wgpu::Buffer,
    t: usize,
    n_heads: usize,
) -> Result<Call> {
    let bg = bind_group(
        &ctx.device,
        label,
        &pl.l_attn_bwd,
        &[(0, q), (1, do_), (2, p), (3, ds), (4, dk), (5, dv), (6, params)],
    )?;
    let max = ctx.limits.max_compute_workgroups_per_dimension;
    Ok(Call {
        pipe: pl.p_attn_dkv.clone(),
        bg,
        grid: dim_grid(t, n_heads, label, max)?,
    })
}

fn make_ew_add(
    ctx: &GpuContext,
    arena: &mut VramArena,
    pl: &Pipelines,
    label: &str,
    a: &wgpu::Buffer,
    b: &wgpu::Buffer,
    out: &wgpu::Buffer,
    n: usize,
) -> Result<Call> {
    let params = alloc_params(ctx, arena, &format!("{label}.p"), &EwParams { n: n as u32, pad0: 0, pad1: 0, pad2: 0 })?;
    let bg = bind_group(&ctx.device, label, &pl.l_rrwr, &[(0, a), (1, b), (2, out), (3, &params)])?;
    let grid = linear_grid(n as u64, 64, ctx.limits.max_compute_workgroups_per_dimension)?;
    Ok(Call { pipe: pl.p_add.clone(), bg, grid })
}

fn make_ew_add_assign(
    ctx: &GpuContext,
    arena: &mut VramArena,
    pl: &Pipelines,
    label: &str,
    src: &wgpu::Buffer,
    dst: &wgpu::Buffer,
    n: usize,
) -> Result<Call> {
    let params = alloc_params(ctx, arena, &format!("{label}.p"), &EwParams { n: n as u32, pad0: 0, pad1: 0, pad2: 0 })?;
    let bg = bind_group(&ctx.device, label, &pl.l_rw3_ro, &[(0, src), (1, dst), (2, &params)])?;
    let grid = linear_grid(n as u64, 64, ctx.limits.max_compute_workgroups_per_dimension)?;
    Ok(Call { pipe: pl.p_add_assign.clone(), bg, grid })
}

fn make_ew_copy(
    ctx: &GpuContext,
    arena: &mut VramArena,
    pl: &Pipelines,
    label: &str,
    src: &wgpu::Buffer,
    dst: &wgpu::Buffer,
    n: usize,
) -> Result<Call> {
    let params = alloc_params(ctx, arena, &format!("{label}.p"), &EwParams { n: n as u32, pad0: 0, pad1: 0, pad2: 0 })?;
    let bg = bind_group(&ctx.device, label, &pl.l_rw3_ro, &[(0, src), (1, dst), (2, &params)])?;
    let grid = linear_grid(n as u64, 64, ctx.limits.max_compute_workgroups_per_dimension)?;
    Ok(Call { pipe: pl.p_copy.clone(), bg, grid })
}

fn make_gelu_fwd(
    ctx: &GpuContext,
    arena: &mut VramArena,
    pl: &Pipelines,
    label: &str,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
    n: usize,
) -> Result<Call> {
    let params = alloc_params(ctx, arena, &format!("{label}.p"), &EwParams { n: n as u32, pad0: 0, pad1: 0, pad2: 0 })?;
    let bg = bind_group(&ctx.device, label, &pl.l_rw3_ro, &[(0, x), (1, y), (2, &params)])?;
    let grid = linear_grid(n as u64, 64, ctx.limits.max_compute_workgroups_per_dimension)?;
    Ok(Call { pipe: pl.p_gelu_fwd.clone(), bg, grid })
}

fn make_gelu_bwd(
    ctx: &GpuContext,
    arena: &mut VramArena,
    pl: &Pipelines,
    label: &str,
    x: &wgpu::Buffer,
    dy: &wgpu::Buffer,
    dx: &wgpu::Buffer,
    n: usize,
) -> Result<Call> {
    let params = alloc_params(ctx, arena, &format!("{label}.p"), &EwParams { n: n as u32, pad0: 0, pad1: 0, pad2: 0 })?;
    let bg = bind_group(&ctx.device, label, &pl.l_rrwr, &[(0, x), (1, dy), (2, dx), (3, &params)])?;
    let grid = linear_grid(n as u64, 64, ctx.limits.max_compute_workgroups_per_dimension)?;
    Ok(Call { pipe: pl.p_gelu_bwd.clone(), bg, grid })
}

// ---------------------------------------------------------------------------
// Lineal LoRA (reutiliza forward.wgsl / backward.wgsl)
// ---------------------------------------------------------------------------

#[allow(dead_code)] // los buffers se conservan vivos aunque sólo los use un bind group
struct LinearSite {
    name: String,
    dims: (usize, usize, usize), // (m, n, k)
    rank: usize,
    scale: f32,
    w: wgpu::Buffer,
    a: wgpu::Buffer,
    b: wgpu::Buffer,
    grad_w: Option<wgpu::Buffer>,
    grad_a: wgpu::Buffer,
    grad_b: wgpu::Buffer,
    h: wgpu::Buffer,
    dh: wgpu::Buffer,
    dy: wgpu::Buffer,
    dx: wgpu::Buffer,
    bg_fa: wgpu::BindGroup,
    bg_fb: wgpu::BindGroup,
    bg_gh: wgpu::BindGroup,
    bg_gb: wgpu::BindGroup,
    bg_ga: wgpu::BindGroup,
    bg_gw: Option<wgpu::BindGroup>,
    bg_gx: wgpu::BindGroup,
    g_fa: (u32, u32),
    g_fb: (u32, u32),
    g_gh: (u32, u32),
    g_gb: (u32, u32),
    g_ga: (u32, u32),
    g_gw: (u32, u32),
    g_gx: (u32, u32),
}

impl LinearSite {
    #[allow(clippy::too_many_arguments)]
    fn new(
        ctx: &GpuContext,
        arena: &mut VramArena,
        pl: &Pipelines,
        name: &str,
        k: usize,
        n: usize,
        rank: usize,
        scale: f32,
        m: usize,
        x: &wgpu::Buffer,
        y: &wgpu::Buffer,
        full_ft: bool,
    ) -> Result<Self> {
        let device = &ctx.device;
        let max_wg = ctx.limits.max_compute_workgroups_per_dimension;

        // 1) grids (valida límites antes de asignar)
        let g_fa = dim_grid(rank.div_ceil(16), m.div_ceil(16), name, max_wg)?;
        let g_fb = dim_grid(n.div_ceil(32), m.div_ceil(32), name, max_wg)?;
        let g_gh = dim_grid(rank.div_ceil(8), m.div_ceil(8), name, max_wg)?;
        let g_gb = dim_grid(rank.div_ceil(8), n.div_ceil(8), name, max_wg)?;
        let g_ga = dim_grid(k.div_ceil(64), rank, name, max_wg)?;
        let g_gw = linear_grid((n * k) as u64, 64, max_wg)?;
        let g_gx = dim_grid(k.div_ceil(32), m.div_ceil(32), name, max_wg)?;

        // 2) tensores
        let w = alloc_f32_buf(ctx, arena, &format!("{name}.w"), n * k, true)?;
        let a = alloc_f32_buf(ctx, arena, &format!("{name}.a"), rank * k, true)?;
        let b = alloc_f32_buf(ctx, arena, &format!("{name}.b"), n * rank, true)?;
        let grad_w = if full_ft {
            Some(alloc_f32_buf(ctx, arena, &format!("{name}.dW"), n * k, false)?)
        } else {
            None
        };
        let grad_a = alloc_f32_buf(ctx, arena, &format!("{name}.dA"), rank * k, false)?;
        let grad_b = alloc_f32_buf(ctx, arena, &format!("{name}.dB"), n * rank, false)?;
        let h = alloc_f32_buf(ctx, arena, &format!("{name}.H"), m * rank, false)?;
        let dh = alloc_f32_buf(ctx, arena, &format!("{name}.dH"), m * rank, false)?;
        let dy = alloc_f32_buf(ctx, arena, &format!("{name}.dY"), m * n, false)?;
        let dx = alloc_f32_buf(ctx, arena, &format!("{name}.dX"), m * k, false)?;

        let params = alloc_params(
            ctx,
            arena,
            &format!("{name}.params"),
            &LinearParams {
                m: m as u32,
                n: n as u32,
                k: k as u32,
                r: rank as u32,
                scale,
                loss_scale: 1.0,
                pad0: 0,
                pad1: 0,
            },
        )?;

        // 3) bind groups
        let bg_fa = bind_group(device, &format!("{name}.fa"), &pl.l_rrwr, &[(0, x), (1, &a), (2, &h), (3, &params)])?;
        let bg_fb = bind_group(
            device,
            &format!("{name}.fb"),
            &pl.l_fb,
            &[(0, x), (1, &w), (2, &h), (3, &b), (4, y), (5, &params)],
        )?;
        let bg_gh = bind_group(device, &format!("{name}.gh"), &pl.l_rrwr, &[(0, &dy), (1, &b), (2, &dh), (3, &params)])?;
        let bg_gb = bind_group(device, &format!("{name}.gb"), &pl.l_rrwr, &[(0, &dy), (1, &h), (2, &grad_b), (3, &params)])?;
        let bg_ga = bind_group(device, &format!("{name}.ga"), &pl.l_rrwr, &[(0, &dh), (1, x), (2, &grad_a), (3, &params)])?;
        let bg_gw = match &grad_w {
            Some(dw) => Some(bind_group(
                device,
                &format!("{name}.gw"),
                &pl.l_rrwr,
                &[(0, &dy), (1, x), (2, dw), (3, &params)],
            )?),
            None => None,
        };
        let bg_gx = bind_group(
            device,
            &format!("{name}.gx"),
            &pl.l_fb,
            &[(0, &dy), (1, &w), (2, &dh), (3, &a), (4, &dx), (5, &params)],
        )?;

        Ok(Self {
            name: name.to_string(),
            dims: (m, n, k),
            rank,
            scale,
            w,
            a,
            b,
            grad_w,
            grad_a,
            grad_b,
            h,
            dh,
            dy,
            dx,
            bg_fa,
            bg_fb,
            bg_gh,
            bg_gb,
            bg_ga,
            bg_gw,
            bg_gx,
            g_fa,
            g_fb,
            g_gh,
            g_gb,
            g_ga,
            g_gw,
            g_gx,
        })
    }

    fn submit_forward(&self, pass: &mut wgpu::ComputePass<'_>, pl: &Pipelines) {
        pass.set_pipeline(&pl.p_fa);
        pass.set_bind_group(0, &self.bg_fa, &[]);
        pass.dispatch_workgroups(self.g_fa.0, self.g_fa.1, 1);
        pass.set_pipeline(&pl.p_fb);
        pass.set_bind_group(0, &self.bg_fb, &[]);
        pass.dispatch_workgroups(self.g_fb.0, self.g_fb.1, 1);
    }

    fn submit_backward(&self, pass: &mut wgpu::ComputePass<'_>, pl: &Pipelines) {
        pass.set_pipeline(&pl.p_gh);
        pass.set_bind_group(0, &self.bg_gh, &[]);
        pass.dispatch_workgroups(self.g_gh.0, self.g_gh.1, 1);

        pass.set_pipeline(&pl.p_gb);
        pass.set_bind_group(0, &self.bg_gb, &[]);
        pass.dispatch_workgroups(self.g_gb.0, self.g_gb.1, 1);

        pass.set_pipeline(&pl.p_ga);
        pass.set_bind_group(0, &self.bg_ga, &[]);
        pass.dispatch_workgroups(self.g_ga.0, self.g_ga.1, 1);

        if let Some(bg_gw) = &self.bg_gw {
            pass.set_pipeline(&pl.p_gw);
            pass.set_bind_group(0, bg_gw, &[]);
            pass.dispatch_workgroups(self.g_gw.0, self.g_gw.1, 1);
        }

        pass.set_pipeline(&pl.p_gx);
        pass.set_bind_group(0, &self.bg_gx, &[]);
        pass.dispatch_workgroups(self.g_gx.0, self.g_gx.1, 1);
    }
}

/// Construye las dos llamadas forward (`forward_a`, `forward_b`) de una lineal
/// para inferencia, reutilizando los pesos/scratch del modelo y el buffer de
/// parámetros pre-asignado en la arena. `grid_m` fija el número máximo de filas
/// despachadas (el kernel enmascara con `params.m` las filas inactivas).
fn make_linear_infer_forward(
    ctx: &GpuContext,
    pl: &Pipelines,
    label: &str,
    lin: &LinearSite,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
    params: &wgpu::Buffer,
    grid_m: usize,
) -> Result<(Call, Call)> {
    let max_wg = ctx.limits.max_compute_workgroups_per_dimension;
    let n = lin.dims.1;
    let bg_fa = bind_group(
        &ctx.device,
        &format!("{label}.fa"),
        &pl.l_rrwr,
        &[(0, x), (1, &lin.a), (2, &lin.h), (3, params)],
    )?;
    let bg_fb = bind_group(
        &ctx.device,
        &format!("{label}.fb"),
        &pl.l_fb,
        &[(0, x), (1, &lin.w), (2, &lin.h), (3, &lin.b), (4, y), (5, params)],
    )?;
    let g_fa = dim_grid(lin.rank.div_ceil(16), grid_m.div_ceil(16), label, max_wg)?;
    let g_fb = dim_grid(n.div_ceil(32), grid_m.div_ceil(32), label, max_wg)?;
    Ok((
        Call { pipe: pl.p_fa.clone(), bg: bg_fa, grid: g_fa },
        Call { pipe: pl.p_fb.clone(), bg: bg_fb, grid: g_fb },
    ))
}

fn make_emb_infer(
    ctx: &GpuContext,
    pl: &Pipelines,
    label: &str,
    input_ids: &wgpu::Buffer,
    tok_emb: &wgpu::Buffer,
    out: &wgpu::Buffer,
    params: &wgpu::Buffer,
    max_tokens: usize,
    dim: usize,
) -> Result<Call> {
    let bg = bind_group(
        &ctx.device,
        label,
        &pl.l_rrwr,
        &[(0, input_ids), (1, tok_emb), (2, out), (3, params)],
    )?;
    let grid = linear_grid(
        (max_tokens * dim) as u64,
        64,
        ctx.limits.max_compute_workgroups_per_dimension,
    )?;
    Ok(Call { pipe: pl.p_emb.clone(), bg, grid })
}

fn push_linear_infer(
    calls: &mut Vec<Call>,
    ctx: &GpuContext,
    pl: &Pipelines,
    label: &str,
    lin: &LinearSite,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
    params: &wgpu::Buffer,
    grid_m: usize,
) -> Result<()> {
    let (fa, fb) = make_linear_infer_forward(ctx, pl, label, lin, x, y, params, grid_m)?;
    calls.push(fa);
    calls.push(fb);
    Ok(())
}

// ---------------------------------------------------------------------------
// Bloque Transformer
// ---------------------------------------------------------------------------

struct RawLayer {
    norm1_gamma: wgpu::Buffer,
    norm2_gamma: wgpu::Buffer,
    x_in: wgpu::Buffer,
    x_out: wgpu::Buffer,
    d_x_in: wgpu::Buffer,
    d_x_out: wgpu::Buffer,
    norm1_y: wgpu::Buffer,
    norm2_y: wgpu::Buffer,
    inv1: wgpu::Buffer,
    inv2: wgpu::Buffer,
    q: wgpu::Buffer,
    k: wgpu::Buffer,
    v: wgpu::Buffer,
    attn_p: wgpu::Buffer,
    attn_ds: wgpu::Buffer,
    attn_o: wgpu::Buffer,
    wo_y: wgpu::Buffer,
    x2: wgpu::Buffer,
    mlp_up: wgpu::Buffer,
    mlp_act: wgpu::Buffer,
    down_y: wgpu::Buffer,
    d_x2: wgpu::Buffer,
    d_norm2_tmp: wgpu::Buffer,
    d_norm1_tmp: wgpu::Buffer,
}

fn alloc_raw_layer(ctx: &GpuContext, arena: &mut VramArena, cfg: &TinyModelConfig, l: usize) -> Result<RawLayer> {
    let t = cfg.seq_len;
    let d = cfg.d_model;
    let d_ff = cfg.d_ff();
    let p = |name: &str| format!("L{l}.{name}");
    Ok(RawLayer {
        norm1_gamma: alloc_f32_buf(ctx, arena, &p("norm1.gamma"), d, true)?,
        norm2_gamma: alloc_f32_buf(ctx, arena, &p("norm2.gamma"), d, true)?,
        x_in: alloc_f32_buf(ctx, arena, &p("x_in"), t * d, false)?,
        x_out: alloc_f32_buf(ctx, arena, &p("x_out"), t * d, false)?,
        d_x_in: alloc_f32_buf(ctx, arena, &p("d_x_in"), t * d, false)?,
        d_x_out: alloc_f32_buf(ctx, arena, &p("d_x_out"), t * d, false)?,
        norm1_y: alloc_f32_buf(ctx, arena, &p("norm1_y"), t * d, false)?,
        norm2_y: alloc_f32_buf(ctx, arena, &p("norm2_y"), t * d, false)?,
        inv1: alloc_f32_buf(ctx, arena, &p("inv1"), t, false)?,
        inv2: alloc_f32_buf(ctx, arena, &p("inv2"), t, false)?,
        q: alloc_f32_buf(ctx, arena, &p("q"), t * d, false)?,
        k: alloc_f32_buf(ctx, arena, &p("k"), t * d, false)?,
        v: alloc_f32_buf(ctx, arena, &p("v"), t * d, false)?,
        attn_p: alloc_f32_buf(ctx, arena, &p("attn_P"), cfg.n_heads * t * t, false)?,
        attn_ds: alloc_f32_buf(ctx, arena, &p("attn_dS"), cfg.n_heads * t * t, false)?,
        attn_o: alloc_f32_buf(ctx, arena, &p("attn_O"), t * d, false)?,
        wo_y: alloc_f32_buf(ctx, arena, &p("wo_y"), t * d, false)?,
        x2: alloc_f32_buf(ctx, arena, &p("x2"), t * d, false)?,
        mlp_up: alloc_f32_buf(ctx, arena, &p("mlp_up"), t * d_ff, false)?,
        mlp_act: alloc_f32_buf(ctx, arena, &p("mlp_act"), t * d_ff, false)?,
        down_y: alloc_f32_buf(ctx, arena, &p("mlp_down"), t * d, false)?,
        d_x2: alloc_f32_buf(ctx, arena, &p("d_x2"), t * d, false)?,
        d_norm2_tmp: alloc_f32_buf(ctx, arena, &p("d_norm2_tmp"), t * d, false)?,
        d_norm1_tmp: alloc_f32_buf(ctx, arena, &p("d_norm1_tmp"), t * d, false)?,
    })
}

#[allow(dead_code)] // los buffers se conservan vivos aunque sólo los use un bind group
struct Layer {
    norm1_gamma: wgpu::Buffer,
    norm2_gamma: wgpu::Buffer,
    x_in: wgpu::Buffer,
    x_out: wgpu::Buffer,
    d_x_in: wgpu::Buffer,
    d_x_out: wgpu::Buffer,
    norm1_y: wgpu::Buffer,
    norm2_y: wgpu::Buffer,
    inv1: wgpu::Buffer,
    inv2: wgpu::Buffer,
    q: wgpu::Buffer,
    k: wgpu::Buffer,
    v: wgpu::Buffer,
    attn_p: wgpu::Buffer,
    attn_o: wgpu::Buffer,
    wo_y: wgpu::Buffer,
    x2: wgpu::Buffer,
    mlp_up: wgpu::Buffer,
    mlp_act: wgpu::Buffer,
    down_y: wgpu::Buffer,
    d_x2: wgpu::Buffer,
    d_norm2_tmp: wgpu::Buffer,
    d_norm1_tmp: wgpu::Buffer,
    grad_norm1_gamma: Option<wgpu::Buffer>,
    grad_norm2_gamma: Option<wgpu::Buffer>,
    q_lin: LinearSite,
    k_lin: LinearSite,
    v_lin: LinearSite,
    wo_lin: LinearSite,
    up_lin: LinearSite,
    down_lin: LinearSite,
    // forward
    rms1_fwd: Call,
    rms2_fwd: Call,
    rope_q: Call,
    rope_k: Call,
    attn_fwd: Call,
    add_x2: Call,
    gelu_fwd: Call,
    add_x_out: Call,
    copy_to_next: Option<Call>,
    // backward
    copy_dout_down: Call,
    gelu_bwd: Call,
    rms_bwd2: Call,
    copy_dout_dx2: Call,
    addassign_norm2: Call,
    copy_dx2_wo: Call,
    attn_bwd_dq: Call,
    attn_bwd_dkv: Call,
    rope_bwd_q: Call,
    rope_bwd_k: Call,
    addassign_k: Call,
    addassign_v: Call,
    rms_bwd1: Call,
    dgamma1: Option<Call>,
    dgamma2: Option<Call>,
    copy_dx2_dxin: Call,
    addassign_norm1: Call,
    copy_to_prev_dout: Option<Call>,
}

impl Layer {
    #[allow(clippy::too_many_arguments)]
    fn build(
        ctx: &GpuContext,
        arena: &mut VramArena,
        pl: &Pipelines,
        cfg: &TinyModelConfig,
        l: usize,
        raw: RawLayer,
        next_x_in: Option<&wgpu::Buffer>,
        prev_d_x_out: Option<&wgpu::Buffer>,
        rms_params: &wgpu::Buffer,
        rope_params: &wgpu::Buffer,
        rope_cos: &wgpu::Buffer,
        rope_sin: &wgpu::Buffer,
        attn_params: &wgpu::Buffer,
    ) -> Result<Self> {
        let t = cfg.seq_len;
        let d = cfg.d_model;
        let d_ff = cfg.d_ff();
        let r = cfg.lora_rank;
        let scale = cfg.lora_scale();
        let n_heads = cfg.n_heads;
        let head_dim = cfg.head_dim();
        let half = head_dim / 2;
        let max = ctx.limits.max_compute_workgroups_per_dimension;

        // Lineales (reutilizan los shaders H0).
        let q_lin = LinearSite::new(ctx, arena, pl, &format!("L{l}.attn.wq"), d, d, r, scale, t, &raw.norm1_y, &raw.q, cfg.full_ft)?;
        let k_lin = LinearSite::new(ctx, arena, pl, &format!("L{l}.attn.wk"), d, d, r, scale, t, &raw.norm1_y, &raw.k, cfg.full_ft)?;
        let v_lin = LinearSite::new(ctx, arena, pl, &format!("L{l}.attn.wv"), d, d, r, scale, t, &raw.norm1_y, &raw.v, cfg.full_ft)?;
        let wo_lin = LinearSite::new(ctx, arena, pl, &format!("L{l}.attn.wo"), d, d, r, scale, t, &raw.attn_o, &raw.wo_y, cfg.full_ft)?;
        let up_lin = LinearSite::new(ctx, arena, pl, &format!("L{l}.mlp.up"), d, d_ff, r, scale, t, &raw.norm2_y, &raw.mlp_up, cfg.full_ft)?;
        let down_lin = LinearSite::new(ctx, arena, pl, &format!("L{l}.mlp.down"), d_ff, d, r, scale, t, &raw.mlp_act, &raw.down_y, cfg.full_ft)?;

        let (grad_norm1_gamma, grad_norm2_gamma, dgamma1, dgamma2) = if cfg.full_ft {
            let g1 = alloc_f32_buf(ctx, arena, &format!("L{l}.norm1.dgamma"), d, false)?;
            let g2 = alloc_f32_buf(ctx, arena, &format!("L{l}.norm2.dgamma"), d, false)?;
            let dg1 = make_rms_dgamma(
                ctx, pl, &format!("L{l}.rms1_dgamma"), &raw.x_in, &q_lin.dx, &raw.inv1, &g1, rms_params, d,
            )?;
            let dg2 = make_rms_dgamma(
                ctx, pl, &format!("L{l}.rms2_dgamma"), &raw.x2, &up_lin.dx, &raw.inv2, &g2, rms_params, d,
            )?;
            (Some(g1), Some(g2), Some(dg1), Some(dg2))
        } else {
            (None, None, None, None)
        };

        // Forward calls.
        let rms1_fwd = make_rms_fwd(ctx, arena, pl, &format!("L{l}.rms1_fwd"), &raw.x_in, &raw.norm1_gamma, &raw.norm1_y, &raw.inv1, rms_params, t)?;
        let rms2_fwd = make_rms_fwd(ctx, arena, pl, &format!("L{l}.rms2_fwd"), &raw.x2, &raw.norm2_gamma, &raw.norm2_y, &raw.inv2, rms_params, t)?;
        let rope_q = make_rope(ctx, pl, &format!("L{l}.rope_q"), true, &raw.q, rope_cos, rope_sin, rope_params, t * n_heads * half)?;
        let rope_k = make_rope(ctx, pl, &format!("L{l}.rope_k"), true, &raw.k, rope_cos, rope_sin, rope_params, t * n_heads * half)?;
        let attn_fwd = make_attn_fwd(ctx, pl, &format!("L{l}.attn_fwd"), &raw.q, &raw.k, &raw.v, &raw.attn_p, &raw.attn_o, attn_params, t, n_heads)?;
        let add_x2 = make_ew_add(ctx, arena, pl, &format!("L{l}.add_x2"), &raw.x_in, &raw.wo_y, &raw.x2, t * d)?;
        let gelu_fwd = make_gelu_fwd(ctx, arena, pl, &format!("L{l}.gelu_fwd"), &raw.mlp_up, &raw.mlp_act, t * d_ff)?;
        let add_x_out = make_ew_add(ctx, arena, pl, &format!("L{l}.add_xout"), &raw.x2, &raw.down_y, &raw.x_out, t * d)?;
        let copy_to_next = match next_x_in {
            Some(next) => Some(make_ew_copy(ctx, arena, pl, &format!("L{l}.copy_next"), &raw.x_out, next, t * d)?),
            None => None,
        };

        // Backward calls.
        let copy_dout_down = make_ew_copy(ctx, arena, pl, &format!("L{l}.copy_dout_down"), &raw.d_x_out, &down_lin.dy, t * d)?;
        let gelu_bwd = make_gelu_bwd(ctx, arena, pl, &format!("L{l}.gelu_bwd"), &raw.mlp_up, &down_lin.dx, &up_lin.dy, t * d_ff)?;
        let rms_bwd2 = make_rms_bwd(ctx, pl, &format!("L{l}.rms_bwd2"), &raw.x2, &raw.norm2_gamma, &up_lin.dx, &raw.inv2, &raw.d_norm2_tmp, rms_params, t)?;
        let copy_dout_dx2 = make_ew_copy(ctx, arena, pl, &format!("L{l}.copy_dout_dx2"), &raw.d_x_out, &raw.d_x2, t * d)?;
        let addassign_norm2 = make_ew_add_assign(ctx, arena, pl, &format!("L{l}.add_norm2"), &raw.d_norm2_tmp, &raw.d_x2, t * d)?;
        let copy_dx2_wo = make_ew_copy(ctx, arena, pl, &format!("L{l}.copy_dx2_wo"), &raw.d_x2, &wo_lin.dy, t * d)?;
        let attn_bwd_dq = make_attn_dq(
            ctx, pl, &format!("L{l}.attn_dq"), &wo_lin.dx, &raw.k, &raw.v, &raw.attn_p, &raw.attn_ds, &q_lin.dy,
            attn_params, t, n_heads,
        )?;
        let attn_bwd_dkv = make_attn_dkv(
            ctx, pl, &format!("L{l}.attn_dkv"), &raw.q, &wo_lin.dx, &raw.attn_p, &raw.attn_ds, &k_lin.dy, &v_lin.dy,
            attn_params, t, n_heads,
        )?;
        let rope_bwd_q = make_rope(ctx, pl, &format!("L{l}.rope_bwd_q"), false, &q_lin.dy, rope_cos, rope_sin, rope_params, t * n_heads * half)?;
        let rope_bwd_k = make_rope(ctx, pl, &format!("L{l}.rope_bwd_k"), false, &k_lin.dy, rope_cos, rope_sin, rope_params, t * n_heads * half)?;
        let addassign_k = make_ew_add_assign(ctx, arena, pl, &format!("L{l}.add_k"), &k_lin.dx, &q_lin.dx, t * d)?;
        let addassign_v = make_ew_add_assign(ctx, arena, pl, &format!("L{l}.add_v"), &v_lin.dx, &q_lin.dx, t * d)?;
        let rms_bwd1 = make_rms_bwd(ctx, pl, &format!("L{l}.rms_bwd1"), &raw.x_in, &raw.norm1_gamma, &q_lin.dx, &raw.inv1, &raw.d_norm1_tmp, rms_params, t)?;
        let copy_dx2_dxin = make_ew_copy(ctx, arena, pl, &format!("L{l}.copy_dxin"), &raw.d_x2, &raw.d_x_in, t * d)?;
        let addassign_norm1 = make_ew_add_assign(ctx, arena, pl, &format!("L{l}.add_norm1"), &raw.d_norm1_tmp, &raw.d_x_in, t * d)?;
        let copy_to_prev_dout = match prev_d_x_out {
            Some(prev) => Some(make_ew_copy(ctx, arena, pl, &format!("L{l}.copy_prev_dout"), &raw.d_x_in, prev, t * d)?),
            None => None,
        };
        let _ = max;

        Ok(Self {
            norm1_gamma: raw.norm1_gamma,
            norm2_gamma: raw.norm2_gamma,
            x_in: raw.x_in,
            x_out: raw.x_out,
            d_x_in: raw.d_x_in,
            d_x_out: raw.d_x_out,
            norm1_y: raw.norm1_y,
            norm2_y: raw.norm2_y,
            inv1: raw.inv1,
            inv2: raw.inv2,
            q: raw.q,
            k: raw.k,
            v: raw.v,
            attn_p: raw.attn_p,
            attn_o: raw.attn_o,
            wo_y: raw.wo_y,
            x2: raw.x2,
            mlp_up: raw.mlp_up,
            mlp_act: raw.mlp_act,
            down_y: raw.down_y,
            d_x2: raw.d_x2,
            d_norm2_tmp: raw.d_norm2_tmp,
            d_norm1_tmp: raw.d_norm1_tmp,
            grad_norm1_gamma,
            grad_norm2_gamma,
            q_lin,
            k_lin,
            v_lin,
            wo_lin,
            up_lin,
            down_lin,
            rms1_fwd,
            rms2_fwd,
            rope_q,
            rope_k,
            attn_fwd,
            add_x2,
            gelu_fwd,
            add_x_out,
            copy_to_next,
            copy_dout_down,
            gelu_bwd,
            rms_bwd2,
            copy_dout_dx2,
            addassign_norm2,
            copy_dx2_wo,
            attn_bwd_dq,
            attn_bwd_dkv,
            rope_bwd_q,
            rope_bwd_k,
            addassign_k,
            addassign_v,
            rms_bwd1,
            dgamma1,
            dgamma2,
            copy_dx2_dxin,
            addassign_norm1,
            copy_to_prev_dout,
        })
    }

    fn submit_forward(&self, pass: &mut wgpu::ComputePass<'_>, pl: &Pipelines) {
        self.rms1_fwd.submit(pass);
        self.q_lin.submit_forward(pass, pl);
        self.k_lin.submit_forward(pass, pl);
        self.v_lin.submit_forward(pass, pl);
        self.rope_q.submit(pass);
        self.rope_k.submit(pass);
        self.attn_fwd.submit(pass);
        self.wo_lin.submit_forward(pass, pl);
        self.add_x2.submit(pass);
        self.rms2_fwd.submit(pass);
        self.up_lin.submit_forward(pass, pl);
        self.gelu_fwd.submit(pass);
        self.down_lin.submit_forward(pass, pl);
        self.add_x_out.submit(pass);
        if let Some(c) = &self.copy_to_next {
            c.submit(pass);
        }
    }

    fn submit_backward(&self, pass: &mut wgpu::ComputePass<'_>, pl: &Pipelines) {
        // MLP: down → gelu → up → rmsnorm2
        self.copy_dout_down.submit(pass);
        self.down_lin.submit_backward(pass, pl);
        self.gelu_bwd.submit(pass);
        self.up_lin.submit_backward(pass, pl);
        self.rms_bwd2.submit(pass);
        if let Some(c) = &self.dgamma2 {
            c.submit(pass);
        }
        self.copy_dout_dx2.submit(pass);
        self.addassign_norm2.submit(pass);

        // Atención: wo → attn → rope → q/k/v → rmsnorm1
        self.copy_dx2_wo.submit(pass);
        self.wo_lin.submit_backward(pass, pl);
        self.attn_bwd_dq.submit(pass);
        self.attn_bwd_dkv.submit(pass);
        self.rope_bwd_q.submit(pass);
        self.rope_bwd_k.submit(pass);
        self.q_lin.submit_backward(pass, pl);
        self.k_lin.submit_backward(pass, pl);
        self.v_lin.submit_backward(pass, pl);
        self.addassign_k.submit(pass);
        self.addassign_v.submit(pass);
        self.rms_bwd1.submit(pass);
        if let Some(c) = &self.dgamma1 {
            c.submit(pass);
        }
        self.copy_dx2_dxin.submit(pass);
        self.addassign_norm1.submit(pass);
        if let Some(c) = &self.copy_to_prev_dout {
            c.submit(pass);
        }
    }
}

// ---------------------------------------------------------------------------
// KV-cache e inferencia incremental
// ---------------------------------------------------------------------------

/// Caché KV preasignada para `prefill` + `decode_step`.
///
/// Guarda por capa `k_cache`/`v_cache` con layout `[seq_len, d_model]` en la
/// [`VramArena`]. No se asigna en modo entrenamiento: sólo la crea
/// [`TinyModel::new_inference`] (o `load_checkpoint_inference`).
pub struct KvCache {
    seq_len: usize,
    d_model: usize,
    n_layers: usize,
    k_cache: Vec<wgpu::Buffer>,
    v_cache: Vec<wgpu::Buffer>,
}

impl KvCache {
    pub fn new(ctx: &GpuContext, arena: &mut VramArena, cfg: &TinyModelConfig) -> Result<Self> {
        cfg.validate()?;
        let elems = cfg
            .seq_len
            .checked_mul(cfg.d_model)
            .ok_or_else(|| EngineError::InvalidConfig("KV-cache: tamaño desborda usize".into()))?;
        let mut k_cache = Vec::with_capacity(cfg.n_layers);
        let mut v_cache = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            k_cache.push(alloc_f32_buf(ctx, arena, &format!("kv.{l}.k"), elems, false)?);
            v_cache.push(alloc_f32_buf(ctx, arena, &format!("kv.{l}.v"), elems, false)?);
        }
        Ok(Self {
            seq_len: cfg.seq_len,
            d_model: cfg.d_model,
            n_layers: cfg.n_layers,
            k_cache,
            v_cache,
        })
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn d_model(&self) -> usize {
        self.d_model
    }

    pub fn n_layers(&self) -> usize {
        self.n_layers
    }

    pub fn k_buffer(&self, layer: usize) -> Option<&wgpu::Buffer> {
        self.k_cache.get(layer)
    }

    pub fn v_buffer(&self, layer: usize) -> Option<&wgpu::Buffer> {
        self.v_cache.get(layer)
    }

    /// Bytes totales de la caché (`2 · n_layers · seq_len · d_model · 4`).
    pub fn total_bytes(&self) -> u64 {
        (self.n_layers as u64) * 2 * (self.seq_len as u64) * (self.d_model as u64) * 4
    }
}

#[allow(dead_code)]
struct InferParams {
    rms: wgpu::Buffer,
    emb: wgpu::Buffer,
    rope: wgpu::Buffer,
    attn: wgpu::Buffer,
    store: wgpu::Buffer,
    ew_d: wgpu::Buffer,
    ew_dff: wgpu::Buffer,
    lin_dd: wgpu::Buffer,
    lin_up: wgpu::Buffer,
    lin_down: wgpu::Buffer,
    lin_head: wgpu::Buffer,
}

#[allow(dead_code)]
struct InferState {
    kv: KvCache,
    pre: InferParams,
    dec: InferParams,
    pre_layers: Vec<Vec<Call>>,
    dec_layers: Vec<Vec<Call>>,
    pre_emb: Call,
    dec_emb: Call,
    pre_final_rms: Call,
    dec_final_rms: Call,
    pre_lm_fa: Call,
    pre_lm_fb: Call,
    dec_lm_fa: Call,
    dec_lm_fb: Call,
    logits_staging: wgpu::Buffer,
    vocab_size: usize,
}

fn make_infer_params(
    ctx: &GpuContext,
    arena: &mut VramArena,
    cfg: &TinyModelConfig,
    prefix: &str,
) -> Result<InferParams> {
    let d = cfg.d_model;
    let d_ff = cfg.d_ff();
    let v = cfg.vocab_size;
    let h = cfg.n_heads;
    let hd = cfg.head_dim();
    let half = hd / 2;
    let r = cfg.lora_rank;
    let scale = cfg.lora_scale();
    let lin = |m: usize, n: usize, k: usize| LinearParams {
        m: m as u32,
        n: n as u32,
        k: k as u32,
        r: r as u32,
        scale,
        loss_scale: 1.0,
        pad0: 0,
        pad1: 0,
    };
    Ok(InferParams {
        rms: alloc_params(
            ctx,
            arena,
            &format!("{prefix}.rms.params"),
            &RmsParams { rows: 1, dim: d as u32, eps: cfg.rms_eps, pad: 0 },
        )?,
        emb: alloc_params(
            ctx,
            arena,
            &format!("{prefix}.emb.params"),
            &EmbParams { tokens: 1, dim: d as u32, vocab: v as u32, pad: 0 },
        )?,
        rope: alloc_params(
            ctx,
            arena,
            &format!("{prefix}.rope.params"),
            &RopeParams {
                rows: 1,
                n_heads: h as u32,
                head_dim: hd as u32,
                half: half as u32,
                pos_offset: 0,
            },
        )?,
        attn: alloc_params(
            ctx,
            arena,
            &format!("{prefix}.attn.params"),
            &AttnParams {
                t: 1,
                n_heads: h as u32,
                head_dim: hd as u32,
                scale: 1.0 / (hd as f32).sqrt(),
                pos_offset: 0,
            },
        )?,
        store: alloc_params(
            ctx,
            arena,
            &format!("{prefix}.store.params"),
            &StoreParams { count: d as u32, src_offset: 0, dst_offset: 0, pad: 0 },
        )?,
        ew_d: alloc_params(
            ctx,
            arena,
            &format!("{prefix}.ew_d.params"),
            &EwParams { n: d as u32, pad0: 0, pad1: 0, pad2: 0 },
        )?,
        ew_dff: alloc_params(
            ctx,
            arena,
            &format!("{prefix}.ew_dff.params"),
            &EwParams { n: d_ff as u32, pad0: 0, pad1: 0, pad2: 0 },
        )?,
        lin_dd: alloc_params(ctx, arena, &format!("{prefix}.lin_dd.params"), &lin(1, d, d))?,
        lin_up: alloc_params(ctx, arena, &format!("{prefix}.lin_up.params"), &lin(1, d_ff, d))?,
        lin_down: alloc_params(ctx, arena, &format!("{prefix}.lin_down.params"), &lin(1, d, d_ff))?,
        lin_head: alloc_params(ctx, arena, &format!("{prefix}.lin_head.params"), &lin(1, v, d))?,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_infer_state(
    ctx: &GpuContext,
    arena: &mut VramArena,
    pl: &Pipelines,
    cfg: &TinyModelConfig,
    layers: &[Layer],
    lm_head: &LinearSite,
    tok_emb: &wgpu::Buffer,
    input_ids: &wgpu::Buffer,
    norm_f_gamma: &wgpu::Buffer,
    norm_f_y: &wgpu::Buffer,
    inv_final: &wgpu::Buffer,
    logits: &wgpu::Buffer,
    rope_cos: &wgpu::Buffer,
    rope_sin: &wgpu::Buffer,
) -> Result<InferState> {
    let t = cfg.seq_len;
    let d = cfg.d_model;
    let d_ff = cfg.d_ff();
    let h = cfg.n_heads;
    let v = cfg.vocab_size;
    let hd = cfg.head_dim();
    let half = hd / 2;

    let kv = KvCache::new(ctx, arena, cfg)?;
    let pre = make_infer_params(ctx, arena, cfg, "inf.pre")?;
    let dec = make_infer_params(ctx, arena, cfg, "inf.dec")?;
    let logits_staging = arena.alloc(
        &ctx.device,
        "inf.logits.staging",
        (v * 4) as u64,
        wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
    )?;

    let pre_emb = make_emb_infer(
        ctx,
        pl,
        "inf.pre.emb",
        input_ids,
        tok_emb,
        &layers[0].x_in,
        &pre.emb,
        t,
        d,
    )?;
    let dec_emb = make_emb_infer(
        ctx,
        pl,
        "inf.dec.emb",
        input_ids,
        tok_emb,
        &layers[0].x_in,
        &dec.emb,
        1,
        d,
    )?;
    let last = layers.last().expect("TinyModel: al menos una capa");
    let pre_final_rms = make_rms_fwd(
        ctx,
        arena,
        pl,
        "inf.pre.final_rms",
        &last.x_out,
        norm_f_gamma,
        norm_f_y,
        inv_final,
        &pre.rms,
        t,
    )?;
    let dec_final_rms = make_rms_fwd(
        ctx,
        arena,
        pl,
        "inf.dec.final_rms",
        &last.x_out,
        norm_f_gamma,
        norm_f_y,
        inv_final,
        &dec.rms,
        1,
    )?;
    let (pre_lm_fa, pre_lm_fb) = make_linear_infer_forward(
        ctx,
        pl,
        "inf.pre.lm_head",
        lm_head,
        norm_f_y,
        logits,
        &pre.lin_head,
        t,
    )?;
    let (dec_lm_fa, dec_lm_fb) = make_linear_infer_forward(
        ctx,
        pl,
        "inf.dec.lm_head",
        lm_head,
        norm_f_y,
        logits,
        &dec.lin_head,
        1,
    )?;

    let mut pre_layers = Vec::with_capacity(layers.len());
    let mut dec_layers = Vec::with_capacity(layers.len());
    for (l, layer) in layers.iter().enumerate() {
        let next_x_in = layers.get(l + 1).map(|next| &next.x_in);

        // ---- prefill: m = prompt_len (grid máximo seq_len, params.m filtra) ----
        let mut c = Vec::with_capacity(32);
        let p = |s: &str| format!("L{l}.inf.pre.{s}");
        c.push(make_rms_fwd(
            ctx,
            arena,
            pl,
            &p("rms1"),
            &layer.x_in,
            &layer.norm1_gamma,
            &layer.norm1_y,
            &layer.inv1,
            &pre.rms,
            t,
        )?);
        push_linear_infer(&mut c, ctx, pl, &p("wq"), &layer.q_lin, &layer.norm1_y, &layer.q, &pre.lin_dd, t)?;
        push_linear_infer(&mut c, ctx, pl, &p("wk"), &layer.k_lin, &layer.norm1_y, &layer.k, &pre.lin_dd, t)?;
        push_linear_infer(&mut c, ctx, pl, &p("wv"), &layer.v_lin, &layer.norm1_y, &layer.v, &pre.lin_dd, t)?;
        c.push(make_rope(
            ctx,
            pl,
            &p("rope_q"),
            true,
            &layer.q,
            rope_cos,
            rope_sin,
            &pre.rope,
            t * h * half,
        )?);
        c.push(make_rope(
            ctx,
            pl,
            &p("rope_k"),
            true,
            &layer.k,
            rope_cos,
            rope_sin,
            &pre.rope,
            t * h * half,
        )?);
        c.push(make_attn_fwd(
            ctx,
            pl,
            &p("attn"),
            &layer.q,
            &layer.k,
            &layer.v,
            &layer.attn_p,
            &layer.attn_o,
            &pre.attn,
            t,
            h,
        )?);
        c.push(make_kv_store(
            ctx,
            pl,
            &p("kv_store"),
            &layer.k,
            &layer.v,
            &kv.k_cache[l],
            &kv.v_cache[l],
            &pre.store,
            t * d,
        )?);
        push_linear_infer(&mut c, ctx, pl, &p("wo"), &layer.wo_lin, &layer.attn_o, &layer.wo_y, &pre.lin_dd, t)?;
        c.push(make_ew_add_shared(
            ctx,
            pl,
            &p("add_x2"),
            &layer.x_in,
            &layer.wo_y,
            &layer.x2,
            &pre.ew_d,
            t * d,
        )?);
        c.push(make_rms_fwd(
            ctx,
            arena,
            pl,
            &p("rms2"),
            &layer.x2,
            &layer.norm2_gamma,
            &layer.norm2_y,
            &layer.inv2,
            &pre.rms,
            t,
        )?);
        push_linear_infer(&mut c, ctx, pl, &p("up"), &layer.up_lin, &layer.norm2_y, &layer.mlp_up, &pre.lin_up, t)?;
        c.push(make_gelu_fwd_shared(
            ctx,
            pl,
            &p("gelu"),
            &layer.mlp_up,
            &layer.mlp_act,
            &pre.ew_dff,
            t * d_ff,
        )?);
        push_linear_infer(&mut c, ctx, pl, &p("down"), &layer.down_lin, &layer.mlp_act, &layer.down_y, &pre.lin_down, t)?;
        c.push(make_ew_add_shared(
            ctx,
            pl,
            &p("add_xout"),
            &layer.x2,
            &layer.down_y,
            &layer.x_out,
            &pre.ew_d,
            t * d,
        )?);
        if let Some(next) = next_x_in {
            c.push(make_ew_copy_shared(
                ctx,
                pl,
                &p("copy_next"),
                &layer.x_out,
                next,
                &pre.ew_d,
                t * d,
            )?);
        }
        pre_layers.push(c);

        // ---- decode: m = 1, RoPE/atención contra KV-cache en pos_offset ----
        let mut c = Vec::with_capacity(32);
        let p = |s: &str| format!("L{l}.inf.dec.{s}");
        c.push(make_rms_fwd(
            ctx,
            arena,
            pl,
            &p("rms1"),
            &layer.x_in,
            &layer.norm1_gamma,
            &layer.norm1_y,
            &layer.inv1,
            &dec.rms,
            1,
        )?);
        push_linear_infer(&mut c, ctx, pl, &p("wq"), &layer.q_lin, &layer.norm1_y, &layer.q, &dec.lin_dd, 1)?;
        push_linear_infer(&mut c, ctx, pl, &p("wk"), &layer.k_lin, &layer.norm1_y, &layer.k, &dec.lin_dd, 1)?;
        push_linear_infer(&mut c, ctx, pl, &p("wv"), &layer.v_lin, &layer.norm1_y, &layer.v, &dec.lin_dd, 1)?;
        c.push(make_rope(
            ctx,
            pl,
            &p("rope_q"),
            true,
            &layer.q,
            rope_cos,
            rope_sin,
            &dec.rope,
            h * half,
        )?);
        c.push(make_rope(
            ctx,
            pl,
            &p("rope_k"),
            true,
            &layer.k,
            rope_cos,
            rope_sin,
            &dec.rope,
            h * half,
        )?);
        c.push(make_kv_store(
            ctx,
            pl,
            &p("kv_store"),
            &layer.k,
            &layer.v,
            &kv.k_cache[l],
            &kv.v_cache[l],
            &dec.store,
            d,
        )?);
        c.push(make_attn_cached(
            ctx,
            pl,
            &p("attn"),
            &layer.q,
            &kv.k_cache[l],
            &kv.v_cache[l],
            &layer.attn_o,
            &dec.attn,
            h,
        )?);
        push_linear_infer(&mut c, ctx, pl, &p("wo"), &layer.wo_lin, &layer.attn_o, &layer.wo_y, &dec.lin_dd, 1)?;
        c.push(make_ew_add_shared(
            ctx,
            pl,
            &p("add_x2"),
            &layer.x_in,
            &layer.wo_y,
            &layer.x2,
            &dec.ew_d,
            d,
        )?);
        c.push(make_rms_fwd(
            ctx,
            arena,
            pl,
            &p("rms2"),
            &layer.x2,
            &layer.norm2_gamma,
            &layer.norm2_y,
            &layer.inv2,
            &dec.rms,
            1,
        )?);
        push_linear_infer(&mut c, ctx, pl, &p("up"), &layer.up_lin, &layer.norm2_y, &layer.mlp_up, &dec.lin_up, 1)?;
        c.push(make_gelu_fwd_shared(
            ctx,
            pl,
            &p("gelu"),
            &layer.mlp_up,
            &layer.mlp_act,
            &dec.ew_dff,
            d_ff,
        )?);
        push_linear_infer(&mut c, ctx, pl, &p("down"), &layer.down_lin, &layer.mlp_act, &layer.down_y, &dec.lin_down, 1)?;
        c.push(make_ew_add_shared(
            ctx,
            pl,
            &p("add_xout"),
            &layer.x2,
            &layer.down_y,
            &layer.x_out,
            &dec.ew_d,
            d,
        )?);
        if let Some(next) = next_x_in {
            c.push(make_ew_copy_shared(
                ctx,
                pl,
                &p("copy_next"),
                &layer.x_out,
                next,
                &dec.ew_d,
                d,
            )?);
        }
        dec_layers.push(c);
    }

    Ok(InferState {
        kv,
        pre,
        dec,
        pre_layers,
        dec_layers,
        pre_emb,
        dec_emb,
        pre_final_rms,
        dec_final_rms,
        pre_lm_fa,
        pre_lm_fb,
        dec_lm_fa,
        dec_lm_fb,
        logits_staging,
        vocab_size: v,
    })
}

impl InferState {
    fn read_staging(&self, ctx: &GpuContext, elements: usize) -> Result<Vec<f32>> {
        let slice = self.logits_staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        ctx.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| EngineError::Map(e.to_string()))?;
        rx.recv()
            .map_err(|e| EngineError::Map(e.to_string()))?
            .map_err(|e| EngineError::Map(e.to_string()))?;
        let out = {
            let view = slice
                .get_mapped_range()
                .map_err(|e| EngineError::Map(e.to_string()))?;
            let mut out = Vec::with_capacity(elements);
            for chunk in view.chunks_exact(4).take(elements) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            out
        };
        self.logits_staging.unmap();
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// TinyModel
// ---------------------------------------------------------------------------

/// Modelo Transformer mínimo con adaptadores LoRA en todas las lineales.
#[allow(dead_code)] // los buffers se conservan vivos aunque sólo los use un bind group
pub struct TinyModel {
    cfg: TinyModelConfig,
    pl: Pipelines,
    tok_emb: wgpu::Buffer,
    input_ids: wgpu::Buffer,
    target_ids: wgpu::Buffer,
    norm_f_gamma: wgpu::Buffer,
    norm_f_y: wgpu::Buffer,
    inv_final: wgpu::Buffer,
    logits: wgpu::Buffer,
    loss_per_token: wgpu::Buffer,
    loss_scalar: wgpu::Buffer,
    d_last_x: wgpu::Buffer,
    grad_tok_emb: Option<wgpu::Buffer>,
    grad_norm_f_gamma: Option<wgpu::Buffer>,
    rope_cos: wgpu::Buffer,
    rope_sin: wgpu::Buffer,
    lm_head: LinearSite,
    layers: Vec<Layer>,
    emb_call: Call,
    emb_bwd_call: Option<Call>,
    final_rms_fwd: Call,
    final_rms_bwd: Call,
    final_rms_dgamma: Option<Call>,
    copy_dlast: Call,
    ce_fwd_call: Call,
    ce_bwd_call: Call,
    loss_reduce_call: Call,
    infer: Option<InferState>,
}

impl TinyModel {
    /// Asigna todos los buffers en la arena y compila los shaders (ÚNICO punto
    /// de asignación). Los pesos quedan a cero hasta `init_random`/`write_weights`.
    ///
    /// Modo entrenamiento: no asigna `KvCache` ni bind groups de inferencia.
    pub fn new(ctx: &GpuContext, arena: &mut VramArena, cfg: TinyModelConfig) -> Result<Self> {
        Self::new_impl(ctx, arena, cfg, false)
    }

    /// Igual que [`Self::new`], pero además preasigna la [`KvCache`] y los bind
    /// groups/parámetros de `prefill` + `decode_step` en la arena.
    pub fn new_inference(ctx: &GpuContext, arena: &mut VramArena, cfg: TinyModelConfig) -> Result<Self> {
        Self::new_impl(ctx, arena, cfg, true)
    }

    fn new_impl(
        ctx: &GpuContext,
        arena: &mut VramArena,
        cfg: TinyModelConfig,
        with_inference: bool,
    ) -> Result<Self> {
        cfg.validate()?;
        let t = cfg.seq_len;
        let d = cfg.d_model;
        let v = cfg.vocab_size;
        let h = cfg.n_heads;
        let hd = cfg.head_dim();
        let half = hd / 2;
        let d_ff = cfg.d_ff();
        let max = ctx.limits.max_compute_workgroups_per_dimension;

        let pl = Pipelines::new(ctx)?;

        // --- parámetros de kernels y tablas ---
        let rms_params = alloc_params(
            ctx,
            arena,
            "tiny.rms.params",
            &RmsParams { rows: t as u32, dim: d as u32, eps: cfg.rms_eps, pad: 0 },
        )?;
        let rope_params = alloc_params(
            ctx,
            arena,
            "tiny.rope.params",
            &RopeParams {
                rows: t as u32,
                n_heads: h as u32,
                head_dim: hd as u32,
                half: half as u32,
                pos_offset: 0,
            },
        )?;
        let attn_params = alloc_params(
            ctx,
            arena,
            "tiny.attn.params",
            &AttnParams {
                t: t as u32,
                n_heads: h as u32,
                head_dim: hd as u32,
                scale: 1.0 / (hd as f32).sqrt(),
                pos_offset: 0,
            },
        )?;
        let loss_params = alloc_params(
            ctx,
            arena,
            "tiny.loss.params",
            &LossParams { tokens: t as u32, vocab: v as u32, inv_tokens: 1.0 / t as f32, pad: 0 },
        )?;
        let emb_params = alloc_params(
            ctx,
            arena,
            "tiny.emb.params",
            &EmbParams { tokens: t as u32, dim: d as u32, vocab: v as u32, pad: 0 },
        )?;

        let rope_cos = alloc_f32_buf(ctx, arena, "tiny.rope.cos", t * half, true)?;
        let rope_sin = alloc_f32_buf(ctx, arena, "tiny.rope.sin", t * half, true)?;
        let (cos_v, sin_v) = rope_tables(t, hd, cfg.rope_theta);
        ctx.queue.write_buffer(&rope_cos, 0, bytemuck::cast_slice(&cos_v));
        ctx.queue.write_buffer(&rope_sin, 0, bytemuck::cast_slice(&sin_v));

        // --- pesos base congelados y buffers globales ---
        let tok_emb = alloc_f32_buf(ctx, arena, "tiny.tok_emb", v * d, true)?;
        let norm_f_gamma = alloc_f32_buf(ctx, arena, "tiny.norm_f.gamma", d, true)?;

        let input_ids = alloc_u32_buf(ctx, arena, "tiny.input_ids", t)?;
        let target_ids = alloc_u32_buf(ctx, arena, "tiny.target_ids", t)?;
        let norm_f_y = alloc_f32_buf(ctx, arena, "tiny.norm_f.y", t * d, false)?;
        let inv_final = alloc_f32_buf(ctx, arena, "tiny.inv_final", t, false)?;
        let logits = alloc_f32_buf(ctx, arena, "tiny.logits", t * v, false)?;
        let loss_per_token = alloc_f32_buf(ctx, arena, "tiny.loss_per_token", t, false)?;
        let loss_scalar = alloc_f32_buf(ctx, arena, "tiny.loss", 1, false)?;
        let d_last_x = alloc_f32_buf(ctx, arena, "tiny.d_last_x", t * d, false)?;

        // --- capas ---
        let mut raws = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            raws.push(alloc_raw_layer(ctx, arena, &cfg, l)?);
        }
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let raw = raws.remove(0);
            let next_x_in = raws.first().map(|n| n.x_in.clone());
            let prev_d_x_out = layers.last().map(|p: &Layer| p.d_x_out.clone());
            let layer = Layer::build(
                ctx,
                arena,
                &pl,
                &cfg,
                l,
                raw,
                next_x_in.as_ref(),
                prev_d_x_out.as_ref(),
                &rms_params,
                &rope_params,
                &rope_cos,
                &rope_sin,
                &attn_params,
            )?;
            layers.push(layer);
        }

        // --- lm_head ---
        let lm_head = LinearSite::new(
            ctx,
            arena,
            &pl,
            "lm_head",
            d,
            v,
            cfg.lora_rank,
            cfg.lora_scale(),
            t,
            &norm_f_y,
            &logits,
            cfg.full_ft,
        )?;

        // --- llamadas globales ---
        let emb_bg = bind_group(
            &ctx.device,
            "tiny.emb",
            &pl.l_rrwr,
            &[(0, &input_ids), (1, &tok_emb), (2, &layers[0].x_in), (3, &emb_params)],
        )?;
        let emb_call = Call {
            pipe: pl.p_emb.clone(),
            bg: emb_bg,
            grid: linear_grid((t * d) as u64, 64, max)?,
        };
        let (grad_tok_emb, emb_bwd_call) = if cfg.full_ft {
            let grad = alloc_f32_buf(ctx, arena, "tiny.tok_emb.dgamma", v * d, false)?;
            let bg = bind_group(
                &ctx.device,
                "tiny.emb_bwd",
                &pl.l_rrwr,
                &[(0, &input_ids), (1, &layers[0].d_x_in), (2, &grad), (3, &emb_params)],
            )?;
            let call = Call {
                pipe: pl.p_emb_bwd.clone(),
                bg,
                grid: linear_grid((v * d) as u64, 64, max)?,
            };
            (Some(grad), Some(call))
        } else {
            (None, None)
        };

        let final_rms_fwd = make_rms_fwd(
            ctx,
            arena,
            &pl,
            "tiny.norm_f.fwd",
            &layers.last().unwrap().x_out,
            &norm_f_gamma,
            &norm_f_y,
            &inv_final,
            &rms_params,
            t,
        )?;
        let final_rms_bwd = make_rms_bwd(
            ctx,
            &pl,
            "tiny.norm_f.bwd",
            &layers.last().unwrap().x_out,
            &norm_f_gamma,
            &lm_head.dx,
            &inv_final,
            &d_last_x,
            &rms_params,
            t,
        )?;
        let (grad_norm_f_gamma, final_rms_dgamma) = if cfg.full_ft {
            let grad = alloc_f32_buf(ctx, arena, "tiny.norm_f.dgamma", d, false)?;
            let call = make_rms_dgamma(
                ctx,
                &pl,
                "tiny.norm_f.dgamma",
                &layers.last().unwrap().x_out,
                &lm_head.dx,
                &inv_final,
                &grad,
                &rms_params,
                d,
            )?;
            (Some(grad), Some(call))
        } else {
            (None, None)
        };
        let copy_dlast = make_ew_copy(
            ctx,
            arena,
            &pl,
            "tiny.copy_dlast",
            &d_last_x,
            &layers.last().unwrap().d_x_out,
            t * d,
        )?;

        let ce_fwd_bg = bind_group(
            &ctx.device,
            "tiny.ce_fwd",
            &pl.l_rrwr,
            &[(0, &logits), (1, &target_ids), (2, &loss_per_token), (3, &loss_params)],
        )?;
        let ce_fwd_call = Call {
            pipe: pl.p_ce_fwd.clone(),
            bg: ce_fwd_bg,
            grid: (checked_workgroups(t as u64, max, "ce_fwd")?, 1),
        };
        let ce_bwd_bg = bind_group(
            &ctx.device,
            "tiny.ce_bwd",
            &pl.l_rrwr,
            &[(0, &logits), (1, &target_ids), (2, &lm_head.dy), (3, &loss_params)],
        )?;
        let ce_bwd_call = Call {
            pipe: pl.p_ce_bwd.clone(),
            bg: ce_bwd_bg,
            grid: (checked_workgroups(t as u64, max, "ce_bwd")?, 1),
        };
        let loss_reduce_bg = bind_group(
            &ctx.device,
            "tiny.loss_reduce",
            &pl.l_rw3_ro,
            &[(0, &loss_per_token), (1, &loss_scalar), (2, &loss_params)],
        )?;
        let loss_reduce_call = Call {
            pipe: pl.p_loss_reduce.clone(),
            bg: loss_reduce_bg,
            grid: (1, 1),
        };
        let _ = d_ff;

        let infer = if with_inference {
            Some(build_infer_state(
                ctx,
                arena,
                &pl,
                &cfg,
                &layers,
                &lm_head,
                &tok_emb,
                &input_ids,
                &norm_f_gamma,
                &norm_f_y,
                &inv_final,
                &logits,
                &rope_cos,
                &rope_sin,
            )?)
        } else {
            None
        };

        Ok(Self {
            cfg,
            pl,
            tok_emb,
            input_ids,
            target_ids,
            norm_f_gamma,
            norm_f_y,
            inv_final,
            logits,
            loss_per_token,
            loss_scalar,
            d_last_x,
            grad_tok_emb,
            grad_norm_f_gamma,
            rope_cos,
            rope_sin,
            lm_head,
            layers,
            emb_call,
            emb_bwd_call,
            final_rms_fwd,
            final_rms_bwd,
            final_rms_dgamma,
            copy_dlast,
            ce_fwd_call,
            ce_bwd_call,
            loss_reduce_call,
            infer,
        })
    }

    pub fn config(&self) -> &TinyModelConfig {
        &self.cfg
    }

    pub fn logits_buffer(&self) -> &wgpu::Buffer {
        &self.logits
    }

    pub fn loss_buffer(&self) -> &wgpu::Buffer {
        &self.loss_scalar
    }

    pub fn input_ids_buffer(&self) -> &wgpu::Buffer {
        &self.input_ids
    }

    pub fn target_ids_buffer(&self) -> &wgpu::Buffer {
        &self.target_ids
    }

    /// Sube `input_ids` (`seq_len` u32) al buffer preasignado.
    pub fn write_input_ids(&self, queue: &wgpu::Queue, ids: &[u32]) -> Result<()> {
        if ids.len() != self.cfg.seq_len {
            return Err(EngineError::InvalidConfig(format!(
                "write_input_ids: se esperaban {} ids y se recibieron {}",
                self.cfg.seq_len,
                ids.len()
            )));
        }
        queue.write_buffer(&self.input_ids, 0, bytemuck::cast_slice(ids));
        Ok(())
    }

    /// Sube `target_ids` (`seq_len` u32) al buffer preasignado.
    pub fn write_target_ids(&self, queue: &wgpu::Queue, ids: &[u32]) -> Result<()> {
        if ids.len() != self.cfg.seq_len {
            return Err(EngineError::InvalidConfig(format!(
                "write_target_ids: se esperaban {} ids y se recibieron {}",
                self.cfg.seq_len,
                ids.len()
            )));
        }
        queue.write_buffer(&self.target_ids, 0, bytemuck::cast_slice(ids));
        Ok(())
    }

    /// `true` si el modelo se construyó con [`Self::new_inference`] (KV-cache
    /// preasignada y bind groups de `prefill`/`decode_step` disponibles).
    pub fn has_kv_cache(&self) -> bool {
        self.infer.is_some()
    }

    /// Bytes totales reservados para la KV-cache (`0` en modo entrenamiento).
    pub fn kv_cache_bytes(&self) -> u64 {
        self.infer.as_ref().map(|i| i.kv.total_bytes()).unwrap_or(0)
    }

    /// Acceso de sólo lectura a la KV-cache (Sólo si se creó en modo inferencia).
    pub fn kv_cache(&self) -> Option<&KvCache> {
        self.infer.as_ref().map(|i| &i.kv)
    }

    /// Procesa el prompt completo (`1..=seq_len` tokens) con `pos_offset = 0`,
    /// escribe `K`/`V` de cada capa en los slots `0..tokens.len()` de la
    /// KV-cache y devuelve la fila de logits del último token (`vocab_size`).
    pub fn prefill(&self, ctx: &GpuContext, tokens: &[u32]) -> Result<Vec<f32>> {
        let infer = self.infer.as_ref().ok_or_else(|| {
            EngineError::InvalidConfig(
                "prefill: el modelo se creó en modo entrenamiento (sin KV-cache); usa TinyModel::new_inference".into(),
            )
        })?;
        let cfg = &self.cfg;
        if tokens.is_empty() {
            return Err(EngineError::InvalidConfig("prefill: se requiere al menos un token".into()));
        }
        if tokens.len() > cfg.seq_len {
            return Err(EngineError::InvalidConfig(format!(
                "prefill: {} tokens supera seq_len={}",
                tokens.len(),
                cfg.seq_len
            )));
        }
        let m = tokens.len();
        let d = cfg.d_model;
        let d_ff = cfg.d_ff();
        let v = cfg.vocab_size;
        let h = cfg.n_heads;
        let hd = cfg.head_dim();
        let half = hd / 2;
        let r = cfg.lora_rank as u32;
        let scale = cfg.lora_scale();
        let q = &ctx.queue;
        q.write_buffer(&self.input_ids, 0, bytemuck::cast_slice(tokens));
        q.write_buffer(
            &infer.pre.rms,
            0,
            bytemuck::bytes_of(&RmsParams { rows: m as u32, dim: d as u32, eps: cfg.rms_eps, pad: 0 }),
        );
        q.write_buffer(
            &infer.pre.emb,
            0,
            bytemuck::bytes_of(&EmbParams { tokens: m as u32, dim: d as u32, vocab: v as u32, pad: 0 }),
        );
        q.write_buffer(
            &infer.pre.rope,
            0,
            bytemuck::bytes_of(&RopeParams {
                rows: m as u32,
                n_heads: h as u32,
                head_dim: hd as u32,
                half: half as u32,
                pos_offset: 0,
            }),
        );
        q.write_buffer(
            &infer.pre.attn,
            0,
            bytemuck::bytes_of(&AttnParams {
                t: m as u32,
                n_heads: h as u32,
                head_dim: hd as u32,
                scale: 1.0 / (hd as f32).sqrt(),
                pos_offset: 0,
            }),
        );
        let elems_md = (m * d) as u32;
        let elems_mdff = (m * d_ff) as u32;
        q.write_buffer(
            &infer.pre.store,
            0,
            bytemuck::bytes_of(&StoreParams { count: elems_md, src_offset: 0, dst_offset: 0, pad: 0 }),
        );
        q.write_buffer(
            &infer.pre.ew_d,
            0,
            bytemuck::bytes_of(&EwParams { n: elems_md, pad0: 0, pad1: 0, pad2: 0 }),
        );
        q.write_buffer(
            &infer.pre.ew_dff,
            0,
            bytemuck::bytes_of(&EwParams { n: elems_mdff, pad0: 0, pad1: 0, pad2: 0 }),
        );
        let lin = |n: usize, k: usize| LinearParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            r,
            scale,
            loss_scale: 1.0,
            pad0: 0,
            pad1: 0,
        };
        q.write_buffer(&infer.pre.lin_dd, 0, bytemuck::bytes_of(&lin(d, d)));
        q.write_buffer(&infer.pre.lin_up, 0, bytemuck::bytes_of(&lin(d_ff, d)));
        q.write_buffer(&infer.pre.lin_down, 0, bytemuck::bytes_of(&lin(d, d_ff)));
        q.write_buffer(&infer.pre.lin_head, 0, bytemuck::bytes_of(&lin(v, d)));

        let mut enc = ctx.begin_commands();
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("tiny.prefill"),
                timestamp_writes: None,
            });
            infer.pre_emb.submit(&mut pass);
            for calls in &infer.pre_layers {
                for c in calls {
                    c.submit(&mut pass);
                }
            }
            infer.pre_final_rms.submit(&mut pass);
            infer.pre_lm_fa.submit(&mut pass);
            infer.pre_lm_fb.submit(&mut pass);
        }
        let row = m - 1;
        enc.copy_buffer_to_buffer(
            &self.logits,
            (row * v * 4) as u64,
            &infer.logits_staging,
            0,
            (v * 4) as u64,
        );
        ctx.submit(enc)?;
        infer.read_staging(ctx, v)
    }

    /// Inferencia de 1 token en la posición `pos` (`0..seq_len`): rota Q/K con
    /// `pos_offset=pos`, escribe K/V en el slot `pos` de la KV-cache, atiende
    /// causalmente a `0..=pos` y devuelve la fila de logits (`vocab_size`).
    pub fn decode_step(&self, ctx: &GpuContext, token: u32, pos: usize) -> Result<Vec<f32>> {
        let infer = self.infer.as_ref().ok_or_else(|| {
            EngineError::InvalidConfig(
                "decode_step: el modelo se creó en modo entrenamiento (sin KV-cache); usa TinyModel::new_inference".into(),
            )
        })?;
        let cfg = &self.cfg;
        if pos >= cfg.seq_len {
            return Err(EngineError::InvalidConfig(format!(
                "decode_step: pos={} fuera de rango (seq_len={})",
                pos, cfg.seq_len
            )));
        }
        let d = cfg.d_model;
        let v = cfg.vocab_size;
        let h = cfg.n_heads;
        let hd = cfg.head_dim();
        let half = hd / 2;
        let q = &ctx.queue;
        q.write_buffer(&self.input_ids, 0, bytemuck::cast_slice(&[token]));
        q.write_buffer(
            &infer.dec.rope,
            0,
            bytemuck::bytes_of(&RopeParams {
                rows: 1,
                n_heads: h as u32,
                head_dim: hd as u32,
                half: half as u32,
                pos_offset: pos as u32,
            }),
        );
        q.write_buffer(
            &infer.dec.attn,
            0,
            bytemuck::bytes_of(&AttnParams {
                t: 1,
                n_heads: h as u32,
                head_dim: hd as u32,
                scale: 1.0 / (hd as f32).sqrt(),
                pos_offset: pos as u32,
            }),
        );
        q.write_buffer(
            &infer.dec.store,
            0,
            bytemuck::bytes_of(&StoreParams {
                count: d as u32,
                src_offset: 0,
                dst_offset: (pos * d) as u32,
                pad: 0,
            }),
        );

        let mut enc = ctx.begin_commands();
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("tiny.decode_step"),
                timestamp_writes: None,
            });
            infer.dec_emb.submit(&mut pass);
            for calls in &infer.dec_layers {
                for c in calls {
                    c.submit(&mut pass);
                }
            }
            infer.dec_final_rms.submit(&mut pass);
            infer.dec_lm_fa.submit(&mut pass);
            infer.dec_lm_fb.submit(&mut pass);
        }
        enc.copy_buffer_to_buffer(&self.logits, 0, &infer.logits_staging, 0, (v * 4) as u64);
        ctx.submit(enc)?;
        infer.read_staging(ctx, v)
    }

    /// Inicializa pesos base (N(0, 0.02)), γ=1, LoRA A ~ N(0, 1/√fan_in) y B=0.
    pub fn init_random(&self, queue: &wgpu::Queue, seed: u64) {
        let w = random_cpu_weights(&self.cfg, seed);
        let _ = self.write_weights(queue, &w);
    }

    /// Sube pesos completos (base + LoRA) al GPU. Solo init/load.
    pub fn write_weights(&self, queue: &wgpu::Queue, w: &CpuTinyWeights) -> Result<()> {
        use std::collections::HashMap;
        let bufs: HashMap<String, &wgpu::Buffer> = self
            .named_parameters()
            .into_iter()
            .map(|(n, b)| (n, b))
            .collect();
        let put = |name: &str, data: &[f32]| -> Result<()> {
            let buf = bufs.get(name).ok_or_else(|| {
                EngineError::InvalidConfig(format!("write_weights: tensor desconocido '{name}'"))
            })?;
            if buf.size() != (data.len() as u64) * 4 {
                return Err(EngineError::InvalidConfig(format!(
                    "write_weights: '{name}' esperaba {} f32 y recibió {}",
                    buf.size() / 4,
                    data.len()
                )));
            }
            queue.write_buffer(buf, 0, bytemuck::cast_slice(data));
            Ok(())
        };
        put("tok_emb", &w.tok_emb)?;
        for (l, lw) in w.layers.iter().enumerate() {
            let p = |s: &str| format!("layers.{l}.{s}");
            put(&p("norm1.gamma"), &lw.norm1)?;
            put(&p("norm2.gamma"), &lw.norm2)?;
            put(&p("attn.wq.w"), &lw.wq)?;
            put(&p("attn.wq.a"), &lw.aq)?;
            put(&p("attn.wq.b"), &lw.bq)?;
            put(&p("attn.wk.w"), &lw.wk)?;
            put(&p("attn.wk.a"), &lw.ak)?;
            put(&p("attn.wk.b"), &lw.bk)?;
            put(&p("attn.wv.w"), &lw.wv)?;
            put(&p("attn.wv.a"), &lw.av)?;
            put(&p("attn.wv.b"), &lw.bv)?;
            put(&p("attn.wo.w"), &lw.wo)?;
            put(&p("attn.wo.a"), &lw.ao)?;
            put(&p("attn.wo.b"), &lw.bo)?;
            put(&p("mlp.up.w"), &lw.w_up)?;
            put(&p("mlp.up.a"), &lw.a_up)?;
            put(&p("mlp.up.b"), &lw.b_up)?;
            put(&p("mlp.down.w"), &lw.w_down)?;
            put(&p("mlp.down.a"), &lw.a_down)?;
            put(&p("mlp.down.b"), &lw.b_down)?;
        }
        put("norm_f.gamma", &w.norm_f)?;
        put("lm_head.w", &w.lm_w)?;
        put("lm_head.a", &w.lm_a)?;
        put("lm_head.b", &w.lm_b)?;
        Ok(())
    }

    /// Lee pesos completos del GPU. Solo diagnóstico/checkpoint.
    pub fn read_weights(&self, ctx: &GpuContext) -> Result<CpuTinyWeights> {
        use std::collections::HashMap;
        let mut map: HashMap<String, Vec<f32>> = HashMap::new();
        for (name, buf) in self.named_parameters() {
            let n = (buf.size() / 4) as usize;
            map.insert(name, crate::memory::read_buffer_f32(ctx, buf, n)?);
        }
        let take = |map: &mut HashMap<String, Vec<f32>>, name: &str| -> Result<Vec<f32>> {
            map.remove(name).ok_or_else(|| {
                EngineError::InvalidConfig(format!("read_weights: falta tensor '{name}'"))
            })
        };
        let tok_emb = take(&mut map, "tok_emb")?;
        let mut layers = Vec::with_capacity(self.cfg.n_layers);
        for l in 0..self.cfg.n_layers {
            let p = |s: &str| format!("layers.{l}.{s}");
            layers.push(crate::reference_transformer::CpuLayerWeights {
                norm1: take(&mut map, &p("norm1.gamma"))?,
                norm2: take(&mut map, &p("norm2.gamma"))?,
                wq: take(&mut map, &p("attn.wq.w"))?,
                aq: take(&mut map, &p("attn.wq.a"))?,
                bq: take(&mut map, &p("attn.wq.b"))?,
                wk: take(&mut map, &p("attn.wk.w"))?,
                ak: take(&mut map, &p("attn.wk.a"))?,
                bk: take(&mut map, &p("attn.wk.b"))?,
                wv: take(&mut map, &p("attn.wv.w"))?,
                av: take(&mut map, &p("attn.wv.a"))?,
                bv: take(&mut map, &p("attn.wv.b"))?,
                wo: take(&mut map, &p("attn.wo.w"))?,
                ao: take(&mut map, &p("attn.wo.a"))?,
                bo: take(&mut map, &p("attn.wo.b"))?,
                w_up: take(&mut map, &p("mlp.up.w"))?,
                a_up: take(&mut map, &p("mlp.up.a"))?,
                b_up: take(&mut map, &p("mlp.up.b"))?,
                w_down: take(&mut map, &p("mlp.down.w"))?,
                a_down: take(&mut map, &p("mlp.down.a"))?,
                b_down: take(&mut map, &p("mlp.down.b"))?,
            });
        }
        let norm_f = take(&mut map, "norm_f.gamma")?;
        let lm_w = take(&mut map, "lm_head.w")?;
        let lm_a = take(&mut map, "lm_head.a")?;
        let lm_b = take(&mut map, "lm_head.b")?;
        Ok(CpuTinyWeights { tok_emb, layers, norm_f, lm_w, lm_a, lm_b })
    }

    /// Nombres y buffers de todos los parámetros (base congelada + LoRA).
    pub fn named_parameters(&self) -> Vec<(String, &wgpu::Buffer)> {
        let mut out = Vec::new();
        out.push(("tok_emb".to_string(), &self.tok_emb));
        for (l, layer) in self.layers.iter().enumerate() {
            out.push((format!("layers.{l}.norm1.gamma"), &layer.norm1_gamma));
            out.push((format!("layers.{l}.norm2.gamma"), &layer.norm2_gamma));
            for (suffix, lin) in [
                ("attn.wq", &layer.q_lin),
                ("attn.wk", &layer.k_lin),
                ("attn.wv", &layer.v_lin),
                ("attn.wo", &layer.wo_lin),
                ("mlp.up", &layer.up_lin),
                ("mlp.down", &layer.down_lin),
            ] {
                let _ = lin.name;
                out.push((format!("layers.{l}.{suffix}.w"), &lin.w));
                out.push((format!("layers.{l}.{suffix}.a"), &lin.a));
                out.push((format!("layers.{l}.{suffix}.b"), &lin.b));
            }
        }
        out.push(("norm_f.gamma".to_string(), &self.norm_f_gamma));
        out.push(("lm_head.w".to_string(), &self.lm_head.w));
        out.push(("lm_head.a".to_string(), &self.lm_head.a));
        out.push(("lm_head.b".to_string(), &self.lm_head.b));
        out
    }

    /// Nombres de los tensores entrenables en el mismo orden que
    /// [`Self::trainable_pairs`] (todos los parámetros en `full_ft`, sólo LoRA
    /// A/B en modo LoRA).
    pub fn trainable_names(&self) -> Vec<String> {
        if self.cfg.full_ft {
            return self
                .named_parameters()
                .into_iter()
                .map(|(name, _)| name)
                .collect();
        }
        let mut out = Vec::new();
        for l in 0..self.cfg.n_layers {
            for suffix in ["attn.wq", "attn.wk", "attn.wv", "attn.wo", "mlp.up", "mlp.down"] {
                out.push(format!("layers.{l}.{suffix}.a"));
                out.push(format!("layers.{l}.{suffix}.b"));
            }
        }
        out.push("lm_head.a".to_string());
        out.push("lm_head.b".to_string());
        out
    }

    /// Pares `(parámetro, gradiente)` entrenables: todos los pesos base +
    /// embeddings + LoRA en `full_ft`, o sólo adaptadores LoRA en el modo por
    /// defecto.
    pub fn trainable_pairs(&self) -> Vec<(&wgpu::Buffer, &wgpu::Buffer)> {
        let mut out = Vec::new();
        if self.cfg.full_ft {
            out.push((
                &self.tok_emb,
                self.grad_tok_emb
                    .as_ref()
                    .expect("full_ft: falta gradiente de tok_emb"),
            ));
            for layer in &self.layers {
                out.push((
                    &layer.norm1_gamma,
                    layer
                        .grad_norm1_gamma
                        .as_ref()
                        .expect("full_ft: falta gradiente de norm1.gamma"),
                ));
                out.push((
                    &layer.norm2_gamma,
                    layer
                        .grad_norm2_gamma
                        .as_ref()
                        .expect("full_ft: falta gradiente de norm2.gamma"),
                ));
                for lin in [&layer.q_lin, &layer.k_lin, &layer.v_lin, &layer.wo_lin, &layer.up_lin, &layer.down_lin] {
                    out.push((
                        &lin.w,
                        lin.grad_w
                            .as_ref()
                            .expect("full_ft: falta gradiente de W"),
                    ));
                    out.push((&lin.a, &lin.grad_a));
                    out.push((&lin.b, &lin.grad_b));
                }
            }
            out.push((
                &self.norm_f_gamma,
                self.grad_norm_f_gamma
                    .as_ref()
                    .expect("full_ft: falta gradiente de norm_f.gamma"),
            ));
            out.push((
                &self.lm_head.w,
                self.lm_head
                    .grad_w
                    .as_ref()
                    .expect("full_ft: falta gradiente de lm_head.w"),
            ));
            out.push((&self.lm_head.a, &self.lm_head.grad_a));
            out.push((&self.lm_head.b, &self.lm_head.grad_b));
            return out;
        }
        for layer in &self.layers {
            for lin in [&layer.q_lin, &layer.k_lin, &layer.v_lin, &layer.wo_lin, &layer.up_lin, &layer.down_lin] {
                out.push((&lin.a, &lin.grad_a));
                out.push((&lin.b, &lin.grad_b));
            }
        }
        out.push((&self.lm_head.a, &self.lm_head.grad_a));
        out.push((&self.lm_head.b, &self.lm_head.grad_b));
        out
    }

    /// Forward completo + cross-entropy (calcula logits y `loss`).
    pub fn encode_forward(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("tiny.forward+loss"),
            timestamp_writes: None,
        });
        self.submit_forward(&mut pass, true);
    }

    /// Solo forward (sin cross-entropy); deja los logits en `logits_buffer()`.
    pub fn encode_forward_only(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("tiny.forward"),
            timestamp_writes: None,
        });
        self.submit_forward(&mut pass, false);
    }

    /// Backward completo dado `target_ids` (incluye cross-entropy backward).
    pub fn encode_backward(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("tiny.backward"),
            timestamp_writes: None,
        });
        self.submit_backward(&mut pass);
    }

    /// Paso completo forward + loss + backward en un único compute pass.
    pub fn encode_step(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("tiny.step"),
            timestamp_writes: None,
        });
        self.submit_forward(&mut pass, true);
        self.submit_backward(&mut pass);
    }

    fn submit_forward(&self, pass: &mut wgpu::ComputePass<'_>, with_loss: bool) {
        self.emb_call.submit(pass);
        for layer in &self.layers {
            layer.submit_forward(pass, &self.pl);
        }
        self.final_rms_fwd.submit(pass);
        self.lm_head.submit_forward(pass, &self.pl);
        if with_loss {
            self.ce_fwd_call.submit(pass);
            self.loss_reduce_call.submit(pass);
        }
    }

    fn submit_backward(&self, pass: &mut wgpu::ComputePass<'_>) {
        self.ce_bwd_call.submit(pass);
        self.lm_head.submit_backward(pass, &self.pl);
        self.final_rms_bwd.submit(pass);
        if let Some(c) = &self.final_rms_dgamma {
            c.submit(pass);
        }
        self.copy_dlast.submit(pass);
        for layer in self.layers.iter().rev() {
            layer.submit_backward(pass, &self.pl);
        }
        if let Some(c) = &self.emb_bwd_call {
            c.submit(pass);
        }
    }

    /// Lee los gradientes de todos los tensores entrenables por nombre
    /// (diagnóstico/tests; nunca dentro del loop).
    pub fn read_trainable_grads(&self, ctx: &GpuContext) -> Result<Vec<(String, Vec<f32>)>> {
        let names = self.trainable_names();
        let pairs = self.trainable_pairs();
        let mut out = Vec::with_capacity(names.len());
        for (name, (param, grad)) in names.into_iter().zip(pairs) {
            let n = (param.size() / 4) as usize;
            out.push((name, crate::memory::read_buffer_f32(ctx, grad, n)?));
        }
        Ok(out)
    }

    /// Acceso interno para tests/checkpoint (gradientes LoRA por nombre).
    pub fn read_lora_grads(&self, ctx: &GpuContext) -> Result<Vec<(String, Vec<f32>, Vec<f32>)>> {
        let mut out = Vec::new();
        for l in 0..self.cfg.n_layers {
            let layer = &self.layers[l];
            for (suffix, lin) in [
                ("attn.wq", &layer.q_lin),
                ("attn.wk", &layer.k_lin),
                ("attn.wv", &layer.v_lin),
                ("attn.wo", &layer.wo_lin),
                ("mlp.up", &layer.up_lin),
                ("mlp.down", &layer.down_lin),
            ] {
                let ga = crate::memory::read_buffer_f32(ctx, &lin.grad_a, lin.rank * lin.dims.2)?;
                let gb = crate::memory::read_buffer_f32(ctx, &lin.grad_b, lin.dims.1 * lin.rank)?;
                out.push((format!("layers.{l}.{suffix}"), ga, gb));
            }
        }
        let ga = crate::memory::read_buffer_f32(ctx, &self.lm_head.grad_a, self.cfg.lora_rank * self.cfg.d_model)?;
        let gb = crate::memory::read_buffer_f32(ctx, &self.lm_head.grad_b, self.cfg.vocab_size * self.cfg.lora_rank)?;
        out.push(("lm_head".to_string(), ga, gb));
        Ok(out)
    }
}

/// Staging persistente de 4 bytes para leer la pérdida escalar de cada paso
/// sin crear buffers GPU en el loop de entrenamiento.
///
/// Se asigna una sola vez en `new` (dentro de la [`VramArena`]); luego cada
/// paso sólo copia `loss_buffer()` en el mismo encoder y llama a [`Self::read`]
/// (map/unmap del mismo staging).
pub struct LossReader {
    staging: wgpu::Buffer,
}

impl LossReader {
    pub fn new(ctx: &GpuContext, arena: &mut VramArena) -> Result<Self> {
        let staging = arena.alloc(
            &ctx.device,
            "tiny.loss.staging",
            4,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        )?;
        Ok(Self { staging })
    }

    /// Codifica la copia GPU→staging de la pérdida en el encoder del paso.
    pub fn encode_copy(&self, encoder: &mut wgpu::CommandEncoder, loss: &wgpu::Buffer) {
        encoder.copy_buffer_to_buffer(loss, 0, &self.staging, 0, 4);
    }

    /// Mapea el staging, lee el `f32` y lo desmapea. No asigna buffers GPU.
    pub fn read(&self, ctx: &GpuContext) -> Result<f32> {
        let slice = self.staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        ctx.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| EngineError::Map(e.to_string()))?;
        rx.recv()
            .map_err(|e| EngineError::Map(e.to_string()))?
            .map_err(|e| EngineError::Map(e.to_string()))?;
        let value = {
            let view = slice
                .get_mapped_range()
                .map_err(|e| EngineError::Map(e.to_string()))?;
            f32::from_le_bytes([view[0], view[1], view[2], view[3]])
        };
        self.staging.unmap();
        Ok(value)
    }
}

// Acceso a buffers internos para tests de kernels (mismo crate).
#[cfg(test)]
pub(crate) use internals::*;

#[cfg(test)]
mod internals {
    use super::*;


    pub(crate) struct TestEnv {
        pub ctx: GpuContext,
        pub arena: VramArena,
        pub pl: Pipelines,
    }

    pub(crate) fn test_env() -> Option<TestEnv> {
        let ctx = match GpuContext::new(&crate::device::ContextOptions {
            budget: Some(crate::device::VramBudget::hard_cap_mb(256).ok()?),
            ..Default::default()
        }) {
            Ok(c) => c,
            Err(EngineError::NoAdapter(_)) => return None,
            Err(e) => panic!("ctx GPU: {e}"),
        };
        let arena = VramArena::with_budget(ctx.budget, &ctx.limits);
        let pl = match Pipelines::new(&ctx) {
            Ok(pl) => pl,
            Err(e) => panic!("no se pudieron compilar los shaders del TinyModel: {e}"),
        };
        Some(TestEnv { ctx, arena, pl })
    }

    pub(crate) fn run_calls(ctx: &GpuContext, calls: &[&Call]) {
        let mut enc = ctx.begin_commands();
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("kernel-test"),
                timestamp_writes: None,
            });
            for c in calls {
                c.submit(&mut pass);
            }
        }
        ctx.submit(enc).expect("submit");
    }

    pub(crate) fn call_rms_fwd(env: &mut TestEnv, x: &wgpu::Buffer, g: &wgpu::Buffer, y: &wgpu::Buffer, inv: &wgpu::Buffer, params: &wgpu::Buffer, rows: usize) -> Call {
        make_rms_fwd(&env.ctx, &mut env.arena, &env.pl, "t.rmsf", x, g, y, inv, params, rows).unwrap()
    }
    pub(crate) fn call_rms_bwd(env: &TestEnv, x: &wgpu::Buffer, g: &wgpu::Buffer, dy: &wgpu::Buffer, inv: &wgpu::Buffer, dx: &wgpu::Buffer, params: &wgpu::Buffer, rows: usize) -> Call {
        make_rms_bwd(&env.ctx, &env.pl, "t.rmsb", x, g, dy, inv, dx, params, rows).unwrap()
    }
    pub(crate) fn call_rms_dgamma(env: &TestEnv, x: &wgpu::Buffer, dy: &wgpu::Buffer, inv: &wgpu::Buffer, dg: &wgpu::Buffer, params: &wgpu::Buffer, dim: usize) -> Call {
        let bg = bind_group(&env.ctx.device, "t.rmsdg", &env.pl.l_rms_dg, &[(0, x), (1, dy), (2, inv), (3, dg), (4, params)]).unwrap();
        let grid = linear_grid(dim as u64, 64, env.ctx.limits.max_compute_workgroups_per_dimension).unwrap();
        Call { pipe: env.pl.p_rms_dgamma.clone(), bg, grid }
    }
    pub(crate) fn call_rope(env: &TestEnv, forward: bool, x: &wgpu::Buffer, cos: &wgpu::Buffer, sin: &wgpu::Buffer, params: &wgpu::Buffer, pairs: usize) -> Call {
        make_rope(&env.ctx, &env.pl, "t.rope", forward, x, cos, sin, params, pairs).unwrap()
    }
    pub(crate) fn call_attn_fwd(env: &TestEnv, q: &wgpu::Buffer, k: &wgpu::Buffer, v: &wgpu::Buffer, p: &wgpu::Buffer, o: &wgpu::Buffer, params: &wgpu::Buffer, t: usize, h: usize) -> Call {
        make_attn_fwd(&env.ctx, &env.pl, "t.af", q, k, v, p, o, params, t, h).unwrap()
    }
    pub(crate) fn call_attn_dq(env: &TestEnv, d_o: &wgpu::Buffer, k: &wgpu::Buffer, v: &wgpu::Buffer, p: &wgpu::Buffer, ds: &wgpu::Buffer, dq: &wgpu::Buffer, params: &wgpu::Buffer, t: usize, h: usize) -> Call {
        make_attn_dq(&env.ctx, &env.pl, "t.adq", d_o, k, v, p, ds, dq, params, t, h).unwrap()
    }
    pub(crate) fn call_attn_dkv(env: &TestEnv, q: &wgpu::Buffer, d_o: &wgpu::Buffer, p: &wgpu::Buffer, ds: &wgpu::Buffer, dk: &wgpu::Buffer, dv: &wgpu::Buffer, params: &wgpu::Buffer, t: usize, h: usize) -> Call {
        make_attn_dkv(&env.ctx, &env.pl, "t.adkv", q, d_o, p, ds, dk, dv, params, t, h).unwrap()
    }
    pub(crate) fn call_ce_fwd(env: &TestEnv, logits: &wgpu::Buffer, targets: &wgpu::Buffer, loss: &wgpu::Buffer, params: &wgpu::Buffer, t: usize) -> Call {
        let bg = bind_group(&env.ctx.device, "t.cef", &env.pl.l_rrwr, &[(0, logits), (1, targets), (2, loss), (3, params)]).unwrap();
        Call { pipe: env.pl.p_ce_fwd.clone(), bg, grid: (t as u32, 1) }
    }
    pub(crate) fn call_ce_bwd(env: &TestEnv, logits: &wgpu::Buffer, targets: &wgpu::Buffer, dlogits: &wgpu::Buffer, params: &wgpu::Buffer, t: usize) -> Call {
        let bg = bind_group(&env.ctx.device, "t.ceb", &env.pl.l_rrwr, &[(0, logits), (1, targets), (2, dlogits), (3, params)]).unwrap();
        Call { pipe: env.pl.p_ce_bwd.clone(), bg, grid: (t as u32, 1) }
    }
    pub(crate) fn call_loss_reduce(env: &TestEnv, per_tok: &wgpu::Buffer, out: &wgpu::Buffer, params: &wgpu::Buffer) -> Call {
        let bg = bind_group(&env.ctx.device, "t.lred", &env.pl.l_rw3_ro, &[(0, per_tok), (1, out), (2, params)]).unwrap();
        Call { pipe: env.pl.p_loss_reduce.clone(), bg, grid: (1, 1) }
    }
    pub(crate) fn call_gelu_fwd(env: &mut TestEnv, x: &wgpu::Buffer, y: &wgpu::Buffer, n: usize) -> Call {
        make_gelu_fwd(&env.ctx, &mut env.arena, &env.pl, "t.gf", x, y, n).unwrap()
    }
    pub(crate) fn call_gelu_bwd(env: &mut TestEnv, x: &wgpu::Buffer, dy: &wgpu::Buffer, dx: &wgpu::Buffer, n: usize) -> Call {
        make_gelu_bwd(&env.ctx, &mut env.arena, &env.pl, "t.gb", x, dy, dx, n).unwrap()
    }
    pub(crate) fn call_add(env: &mut TestEnv, a: &wgpu::Buffer, b: &wgpu::Buffer, out: &wgpu::Buffer, n: usize) -> Call {
        make_ew_add(&env.ctx, &mut env.arena, &env.pl, "t.add", a, b, out, n).unwrap()
    }
    pub(crate) fn call_add_assign(env: &mut TestEnv, src: &wgpu::Buffer, dst: &wgpu::Buffer, n: usize) -> Call {
        make_ew_add_assign(&env.ctx, &mut env.arena, &env.pl, "t.aa", src, dst, n).unwrap()
    }
    pub(crate) fn call_copy(env: &mut TestEnv, src: &wgpu::Buffer, dst: &wgpu::Buffer, n: usize) -> Call {
        make_ew_copy(&env.ctx, &mut env.arena, &env.pl, "t.cp", src, dst, n).unwrap()
    }
}
