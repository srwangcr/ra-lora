//! Capa lineal LoRA: pesos congelados `W` + adaptadores entrenables `A`, `B`.
//!
//! ```text
//! H = X · Aᵀ
//! Y = X · Wᵀ + (alpha / r) · H · Bᵀ
//!
//! dY = ∂L/∂Y                    (loss_grad, MSE)
//! dH = scale · dY · B           (grad_h)
//! dB = scale · dYᵀ · H          (grad_b)   ← gradiente respecto a B
//! dA = dHᵀ · X                  (grad_a)   ← gradiente respecto a A
//! dX = dY · W + dH · A          (grad_x, opcional)
//! ```
//!
//! ## Memoria
//!
//! [`LoraLayer::new`] asigna **todos** los buffers (parámetros, gradientes,
//! activaciones, parámetros del kernel) y crea **todos** los pipelines y bind
//! groups en la [`VramArena`]. Después de `new()`, `encode_*` no asigna ni un
//! byte de VRAM ni de heap propio: sólo codifica dispatches sobre recursos
//! pre-existentes.
//!
//! Los buffers de activación se dimensionan para `max_tokens` filas (batch ×
//! seq_len); el benchmark usa exactamente ese tamaño.

use bytemuck::{Pod, Zeroable};

use crate::device::{create_shader_module_checked, GpuContext};
use crate::error::{EngineError, Result};
use crate::memory::VramArena;
use crate::pipeline::{
    bind_group, checked_workgroups, compute_pipeline, linear_grid, storage_layout,
};
use crate::reference::Dims;

const FORWARD_WGSL: &str = include_str!("shaders/forward.wgsl");
const BACKWARD_WGSL: &str = include_str!("shaders/backward.wgsl");

/// Configuración de una capa LoRA lineal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoraConfig {
    /// Dimensión de entrada (k).
    pub dim_in: usize,
    /// Dimensión de salida (n).
    pub dim_out: usize,
    /// Rango de los adaptadores (r). Por defecto en RA-LoRA: 8.
    pub rank: usize,
    /// Alpha de LoRA; `scale = alpha / rank`.
    pub alpha: f32,
    /// Calcular también dX en el backward (necesario si la capa está apilada).
    pub compute_dx: bool,
}

impl LoraConfig {
    /// Configuración con `alpha = 2 · rank` (scale = 2.0) y `compute_dx = true`.
    pub fn new(dim_in: usize, dim_out: usize, rank: usize) -> Self {
        Self {
            dim_in,
            dim_out,
            rank,
            alpha: 2.0 * rank as f32,
            compute_dx: true,
        }
    }

    pub fn with_alpha(mut self, alpha: f32) -> Self {
        self.alpha = alpha;
        self
    }

    pub fn with_compute_dx(mut self, compute_dx: bool) -> Self {
        self.compute_dx = compute_dx;
        self
    }

    /// Factor de escala de LoRA: `alpha / rank`.
    pub fn scale(&self) -> f32 {
        self.alpha / self.rank as f32
    }

    /// Valida dimensiones y parámetros numéricos.
    pub fn validate(&self) -> Result<()> {
        if self.dim_in == 0 || self.dim_out == 0 || self.rank == 0 {
            return Err(EngineError::InvalidConfig(format!(
                "LoRA: dim_in, dim_out y rank deben ser > 0 (dim_in={}, dim_out={}, rank={})",
                self.dim_in, self.dim_out, self.rank
            )));
        }
        for (name, value) in [
            ("dim_in", self.dim_in),
            ("dim_out", self.dim_out),
            ("rank", self.rank),
        ] {
            if value > u32::MAX as usize {
                return Err(EngineError::InvalidConfig(format!(
                    "LoRA: {name}={value} no cabe en u32"
                )));
            }
        }
        if self.alpha == 0.0 || !self.alpha.is_finite() {
            return Err(EngineError::InvalidConfig(format!(
                "LoRA: alpha debe ser finito y distinto de 0 (recibido {})",
                self.alpha
            )));
        }
        Ok(())
    }
}

/// Layout en GPU de `Params` en `forward.wgsl` / `backward.wgsl` (32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct KernelParams {
    m: u32,
    n: u32,
    k: u32,
    r: u32,
    scale: f32,
    loss_scale: f32,
    pad0: u32,
    pad1: u32,
}

const _: () = assert!(std::mem::size_of::<KernelParams>() == 32);

#[derive(Debug, Clone, Copy)]
struct Grids {
    forward_a: (u32, u32),
    forward_b: (u32, u32),
    loss_grad: (u32, u32),
    grad_h: (u32, u32),
    grad_b: (u32, u32),
    grad_a: (u32, u32),
    grad_x: Option<(u32, u32)>,
}

fn dim_grid(x: usize, y: usize, what: &str, max: u32) -> Result<(u32, u32)> {
    Ok((
        checked_workgroups(x as u64, max, what)?,
        checked_workgroups(y as u64, max, what)?,
    ))
}

/// Capa LoRA completa: parámetros, gradientes, activaciones, pipelines y bind
/// groups residentes en GPU.
pub struct LoraLayer {
    cfg: LoraConfig,
    max_tokens: usize,

    // --- parámetros y gradientes ---
    a: wgpu::Buffer,
    b: wgpu::Buffer,
    grad_a: wgpu::Buffer,
    grad_b: wgpu::Buffer,

    // --- activaciones ---
    x: wgpu::Buffer,
    w: wgpu::Buffer,
    h: wgpu::Buffer,
    y: wgpu::Buffer,
    target: wgpu::Buffer,
    dy: wgpu::Buffer,
    dh: wgpu::Buffer,
    dx: Option<wgpu::Buffer>,

    // --- parámetros del kernel ---
    params: wgpu::Buffer,

    // --- forward ---
    pipe_forward_a: wgpu::ComputePipeline,
    bg_forward_a: wgpu::BindGroup,

    pipe_forward_b: wgpu::ComputePipeline,
    bg_forward_b: wgpu::BindGroup,

    // --- backward ---
    pipe_loss_grad: wgpu::ComputePipeline,
    bg_loss_grad: wgpu::BindGroup,

    pipe_grad_h: wgpu::ComputePipeline,
    bg_grad_h: wgpu::BindGroup,

    pipe_grad_b: wgpu::ComputePipeline,
    bg_grad_b: wgpu::BindGroup,

    pipe_grad_a: wgpu::ComputePipeline,
    bg_grad_a: wgpu::BindGroup,

    pipe_grad_x: Option<wgpu::ComputePipeline>,
    bg_grad_x: Option<wgpu::BindGroup>,

    grids: Grids,
}

impl LoraLayer {
    /// Asigna todos los buffers en la arena y compila los pipelines.
    ///
    /// * `max_tokens` = filas de `X`/`H`/`Y`/`dY` (batch × seq_len).
    /// * Si alguna asignación excede el presupuesto de la arena se devuelve
    ///   [`EngineError::VramBudgetExceeded`] y la arena queda como estaba
    ///   (las asignaciones previas de esta llamada permanecen en la arena, que
    ///   se considera inválida tras un `init()` fallido).
    pub fn new(
        ctx: &GpuContext,
        arena: &mut VramArena,
        cfg: LoraConfig,
        max_tokens: usize,
    ) -> Result<Self> {
        cfg.validate()?;
        if max_tokens == 0 {
            return Err(EngineError::InvalidConfig(
                "LoRA: max_tokens (batch × seq_len) debe ser > 0".into(),
            ));
        }
        if max_tokens > u32::MAX as usize {
            return Err(EngineError::InvalidConfig(format!(
                "LoRA: max_tokens={max_tokens} no cabe en u32"
            )));
        }
        if cfg.compute_dx && (max_tokens as u64) * (cfg.dim_in as u64) > u32::MAX as u64 {
            return Err(EngineError::InvalidConfig(
                "LoRA: max_tokens × dim_in excede la indexación u32 de los shaders".into(),
            ));
        }

        let dims = Dims::from_config(&cfg, max_tokens);
        let m = dims.m;
        let n = dims.n;
        let k = dims.k;
        let r = dims.r;
        let device = &ctx.device;
        let max_wg = ctx.limits.max_compute_workgroups_per_dimension;

        // --- 1) Cálculo de grids (valida límites del dispositivo ANTES de asignar) ---
        let grids = Grids {
            forward_a: dim_grid(r.div_ceil(16), m.div_ceil(16), "forward_a", max_wg)?,
            forward_b: dim_grid(n.div_ceil(32), m.div_ceil(32), "forward_b", max_wg)?,
            loss_grad: linear_grid((m as u64) * (n as u64), 64, max_wg)?,
            grad_h: dim_grid(r.div_ceil(8), m.div_ceil(8), "grad_h", max_wg)?,
            grad_b: dim_grid(r.div_ceil(8), n.div_ceil(8), "grad_b", max_wg)?,
            grad_a: dim_grid(k.div_ceil(64), r, "grad_a", max_wg)?,
            grad_x: if cfg.compute_dx {
                Some(dim_grid(k.div_ceil(32), m.div_ceil(32), "grad_x", max_wg)?)
            } else {
                None
            },
        };

        // --- 2) Asignación estática de tensores ---
        let extra_in = wgpu::BufferUsages::COPY_DST;
        let extra_out = wgpu::BufferUsages::empty();

        let a = arena.alloc_f32(device, "lora.A", dims.numel_a(), extra_in)?;
        let b = arena.alloc_f32(device, "lora.B", dims.numel_b(), extra_in)?;
        let grad_a = arena.alloc_f32(device, "lora.dA", dims.numel_a(), extra_out)?;
        let grad_b = arena.alloc_f32(device, "lora.dB", dims.numel_b(), extra_out)?;

        let x = arena.alloc_f32(device, "lora.X", dims.numel_x(), extra_in)?;
        let w = arena.alloc_f32(device, "lora.W", dims.numel_w(), extra_in)?;
        let h = arena.alloc_f32(device, "lora.H", m * r, extra_out)?;
        let y = arena.alloc_f32(device, "lora.Y", m * n, extra_out)?;
        let target = arena.alloc_f32(device, "lora.target", m * n, extra_in)?;
        let dy = arena.alloc_f32(device, "lora.dY", m * n, extra_out)?;
        let dh = arena.alloc_f32(device, "lora.dH", m * r, extra_out)?;
        let dx = if cfg.compute_dx {
            Some(arena.alloc_f32(device, "lora.dX", dims.numel_x(), extra_out)?)
        } else {
            None
        };

        let params = arena.alloc(
            device,
            "lora.params",
            std::mem::size_of::<KernelParams>() as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        )?;
        let params_cpu = KernelParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            r: r as u32,
            scale: cfg.scale(),
            loss_scale: 2.0 / (m as f32 * n as f32),
            pad0: 0,
            pad1: 0,
        };
        ctx.queue
            .write_buffer(&params, 0, bytemuck::bytes_of(&params_cpu));

        // --- 3) Shaders y pipelines (una compilación por archivo) ---
        let forward_module = create_shader_module_checked(device, "forward.wgsl", FORWARD_WGSL)?;
        let backward_module = create_shader_module_checked(device, "backward.wgsl", BACKWARD_WGSL)?;

        // --- 4) Forward ---
        let layout_forward_a = storage_layout(
            device,
            "lora.forward_a.layout",
            &[(0, true), (1, true), (2, false), (3, true)],
        );
        let pipe_forward_a = compute_pipeline(
            device,
            "lora_forward_a",
            &forward_module,
            "forward_a",
            &layout_forward_a,
        )?;
        let bg_forward_a = bind_group(
            device,
            "lora.forward_a.bg",
            &layout_forward_a,
            &[(0, &x), (1, &a), (2, &h), (3, &params)],
        )?;

        let layout_forward_b = storage_layout(
            device,
            "lora.forward_b.layout",
            &[
                (0, true),
                (1, true),
                (2, true),
                (3, true),
                (4, false),
                (5, true),
            ],
        );
        let pipe_forward_b = compute_pipeline(
            device,
            "lora_forward_b",
            &forward_module,
            "forward_b",
            &layout_forward_b,
        )?;
        let bg_forward_b = bind_group(
            device,
            "lora.forward_b.bg",
            &layout_forward_b,
            &[(0, &x), (1, &w), (2, &h), (3, &b), (4, &y), (5, &params)],
        )?;

        // --- 5) Backward ---
        let layout4 = storage_layout(
            device,
            "lora.bwd4.layout",
            &[(0, true), (1, true), (2, false), (3, true)],
        );

        let pipe_loss_grad = compute_pipeline(
            device,
            "lora_loss_grad",
            &backward_module,
            "loss_grad",
            &layout4,
        )?;
        let bg_loss_grad = bind_group(
            device,
            "lora.loss_grad.bg",
            &layout4,
            &[(0, &y), (1, &target), (2, &dy), (3, &params)],
        )?;

        let pipe_grad_h =
            compute_pipeline(device, "lora_grad_h", &backward_module, "grad_h", &layout4)?;
        let bg_grad_h = bind_group(
            device,
            "lora.grad_h.bg",
            &layout4,
            &[(0, &dy), (1, &b), (2, &dh), (3, &params)],
        )?;

        let pipe_grad_b =
            compute_pipeline(device, "lora_grad_b", &backward_module, "grad_b", &layout4)?;
        let bg_grad_b = bind_group(
            device,
            "lora.grad_b.bg",
            &layout4,
            &[(0, &dy), (1, &h), (2, &grad_b), (3, &params)],
        )?;

        let pipe_grad_a =
            compute_pipeline(device, "lora_grad_a", &backward_module, "grad_a", &layout4)?;
        let bg_grad_a = bind_group(
            device,
            "lora.grad_a.bg",
            &layout4,
            &[(0, &dh), (1, &x), (2, &grad_a), (3, &params)],
        )?;

        let (pipe_grad_x, bg_grad_x) = match &dx {
            Some(dx_buf) => {
                let layout = storage_layout(
                    device,
                    "lora.grad_x.layout",
                    &[
                        (0, true),
                        (1, true),
                        (2, true),
                        (3, true),
                        (4, false),
                        (5, true),
                    ],
                );
                let pipe =
                    compute_pipeline(device, "lora_grad_x", &backward_module, "grad_x", &layout)?;
                let bg = bind_group(
                    device,
                    "lora.grad_x.bg",
                    &layout,
                    &[
                        (0, &dy),
                        (1, &w),
                        (2, &dh),
                        (3, &a),
                        (4, dx_buf),
                        (5, &params),
                    ],
                )?;
                (Some(pipe), Some(bg))
            }
            None => (None, None),
        };

        Ok(Self {
            cfg,
            max_tokens,
            a,
            b,
            grad_a,
            grad_b,
            x,
            w,
            h,
            y,
            target,
            dy,
            dh,
            dx,
            params,
            pipe_forward_a,
            bg_forward_a,
            pipe_forward_b,
            bg_forward_b,
            pipe_loss_grad,
            bg_loss_grad,
            pipe_grad_h,
            bg_grad_h,
            pipe_grad_b,
            bg_grad_b,
            pipe_grad_a,
            bg_grad_a,
            pipe_grad_x,
            bg_grad_x,
            grids,
        })
    }

    // -----------------------------------------------------------------------
    // Accesores
    // -----------------------------------------------------------------------

    pub fn config(&self) -> &LoraConfig {
        &self.cfg
    }

    /// Filas máximas de activación (tokens) para las que se dimensionó la capa.
    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    /// Número de tokens del batch activo (siempre `max_tokens` en esta versión).
    pub fn tokens(&self) -> usize {
        self.max_tokens
    }

    pub fn a(&self) -> &wgpu::Buffer {
        &self.a
    }
    pub fn b(&self) -> &wgpu::Buffer {
        &self.b
    }
    pub fn grad_a(&self) -> &wgpu::Buffer {
        &self.grad_a
    }
    pub fn grad_b(&self) -> &wgpu::Buffer {
        &self.grad_b
    }
    pub fn x(&self) -> &wgpu::Buffer {
        &self.x
    }
    pub fn w(&self) -> &wgpu::Buffer {
        &self.w
    }
    pub fn h(&self) -> &wgpu::Buffer {
        &self.h
    }
    pub fn y(&self) -> &wgpu::Buffer {
        &self.y
    }
    pub fn target(&self) -> &wgpu::Buffer {
        &self.target
    }
    pub fn dy(&self) -> &wgpu::Buffer {
        &self.dy
    }
    pub fn dh(&self) -> &wgpu::Buffer {
        &self.dh
    }
    pub fn dx(&self) -> Option<&wgpu::Buffer> {
        self.dx.as_ref()
    }
    pub fn params_buffer(&self) -> &wgpu::Buffer {
        &self.params
    }
    /// Pares (parámetro, gradiente) listos para pasar a [`crate::optim::AdamW::new`].
    pub fn trainable_pairs(&self) -> [(&wgpu::Buffer, &wgpu::Buffer); 2] {
        [(&self.a, &self.grad_a), (&self.b, &self.grad_b)]
    }

    // -----------------------------------------------------------------------
    // Carga de datos (sólo init / tests / cambio de batch; nunca en el loop H0)
    // -----------------------------------------------------------------------

    fn check_len(&self, name: &str, got: usize, expected: usize) -> Result<()> {
        if got != expected {
            return Err(EngineError::InvalidConfig(format!(
                "write_{name}: se esperaban {expected} elementos y se recibieron {got}"
            )));
        }
        Ok(())
    }

    /// Sube `X [m, k]`.
    pub fn write_x(&self, queue: &wgpu::Queue, data: &[f32]) -> Result<()> {
        let expected = self.max_tokens * self.cfg.dim_in;
        self.check_len("x", data.len(), expected)?;
        queue.write_buffer(&self.x, 0, bytemuck::cast_slice(data));
        Ok(())
    }

    /// Sube `W [n, k]` (peso congelado).
    pub fn write_w(&self, queue: &wgpu::Queue, data: &[f32]) -> Result<()> {
        let expected = self.cfg.dim_out * self.cfg.dim_in;
        self.check_len("w", data.len(), expected)?;
        queue.write_buffer(&self.w, 0, bytemuck::cast_slice(data));
        Ok(())
    }

    /// Sube `A [r, k]` (adaptador LoRA).
    pub fn write_a(&self, queue: &wgpu::Queue, data: &[f32]) -> Result<()> {
        let expected = self.cfg.rank * self.cfg.dim_in;
        self.check_len("a", data.len(), expected)?;
        queue.write_buffer(&self.a, 0, bytemuck::cast_slice(data));
        Ok(())
    }

    /// Sube `B [n, r]` (adaptador LoRA).
    pub fn write_b(&self, queue: &wgpu::Queue, data: &[f32]) -> Result<()> {
        let expected = self.cfg.dim_out * self.cfg.rank;
        self.check_len("b", data.len(), expected)?;
        queue.write_buffer(&self.b, 0, bytemuck::cast_slice(data));
        Ok(())
    }

    /// Sube `target [m, n]` (objetivo de la pérdida MSE).
    pub fn write_target(&self, queue: &wgpu::Queue, data: &[f32]) -> Result<()> {
        let expected = self.max_tokens * self.cfg.dim_out;
        self.check_len("target", data.len(), expected)?;
        queue.write_buffer(&self.target, 0, bytemuck::cast_slice(data));
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Codificación de cómputo (hot path: cero asignaciones)
    // -----------------------------------------------------------------------

    fn submit_forward(&self, pass: &mut wgpu::ComputePass<'_>) {
        let g = self.grids.forward_a;
        pass.set_pipeline(&self.pipe_forward_a);
        pass.set_bind_group(0, &self.bg_forward_a, &[]);
        pass.dispatch_workgroups(g.0, g.1, 1);

        let g = self.grids.forward_b;
        pass.set_pipeline(&self.pipe_forward_b);
        pass.set_bind_group(0, &self.bg_forward_b, &[]);
        pass.dispatch_workgroups(g.0, g.1, 1);
    }

    fn submit_loss_grad(&self, pass: &mut wgpu::ComputePass<'_>) {
        let g = self.grids.loss_grad;
        pass.set_pipeline(&self.pipe_loss_grad);
        pass.set_bind_group(0, &self.bg_loss_grad, &[]);
        pass.dispatch_workgroups(g.0, g.1, 1);
    }

    fn submit_backward(&self, pass: &mut wgpu::ComputePass<'_>) {
        let g = self.grids.grad_h;
        pass.set_pipeline(&self.pipe_grad_h);
        pass.set_bind_group(0, &self.bg_grad_h, &[]);
        pass.dispatch_workgroups(g.0, g.1, 1);

        let g = self.grids.grad_b;
        pass.set_pipeline(&self.pipe_grad_b);
        pass.set_bind_group(0, &self.bg_grad_b, &[]);
        pass.dispatch_workgroups(g.0, g.1, 1);

        let g = self.grids.grad_a;
        pass.set_pipeline(&self.pipe_grad_a);
        pass.set_bind_group(0, &self.bg_grad_a, &[]);
        pass.dispatch_workgroups(g.0, g.1, 1);

        if let (Some(pipe), Some(bg), Some(g)) =
            (&self.pipe_grad_x, &self.bg_grad_x, self.grids.grad_x)
        {
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(g.0, g.1, 1);
        }
    }

    /// Codifica sólo el forward (`H = X Aᵀ`, `Y = X Wᵀ + scale · H Bᵀ`).
    pub fn encode_forward(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("lora.forward"),
            timestamp_writes: None,
        });
        self.submit_forward(&mut pass);
    }

    /// Codifica sólo `dY = 2/(m·n) · (Y - target)` (gradiente de la pérdida MSE).
    pub fn encode_loss_grad(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("lora.loss_grad"),
            timestamp_writes: None,
        });
        self.submit_loss_grad(&mut pass);
    }

    /// Codifica el backward completo (gradientes respecto a B, A y, si
    /// `compute_dx`, respecto a X). Requiere `H` y `dY` ya calculados por
    /// `encode_forward` + `encode_loss_grad`.
    ///
    /// `dA` y `dB` se **sobrescriben** (no se acumulan).
    pub fn encode_backward(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("lora.backward"),
            timestamp_writes: None,
        });
        self.submit_backward(&mut pass);
    }

    /// Codifica el paso completo de la capa en un único compute pass:
    /// forward → loss_grad (MSE) → backward.
    ///
    /// Los dispatches dentro de un mismo pass están ordenados y wgpu inserta
    /// las barreras de memoria necesarias entre ellos.
    pub fn encode_step(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("lora.step"),
            timestamp_writes: None,
        });
        self.submit_forward(&mut pass);
        self.submit_loss_grad(&mut pass);
        self.submit_backward(&mut pass);
    }
}

impl Dims {
    /// Dimensiones efectivas de una capa LoRA para `tokens` filas de activación.
    pub(crate) fn from_config(cfg: &LoraConfig, tokens: usize) -> Self {
        Self {
            m: tokens,
            n: cfg.dim_out,
            k: cfg.dim_in,
            r: cfg.rank,
        }
    }
}
