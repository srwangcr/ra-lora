//! AdamW minimalista ejecutado en GPU sobre los adaptadores LoRA (y cualquier
//! otro par parámetro/gradiente que se le pase).
//!
//! * Estado `m`, `v` y contador `step` residentes en VRAM.
//! * `encode_step()` emite dos dispatches dentro de un mismo compute pass:
//!   `adamw_inc_step` (1 hilo) y `adamw_update` por cada tensor.
//! * Cero asignaciones de buffers y cero escrituras host→GPU por paso.

use bytemuck::{Pod, Zeroable};

use crate::device::{create_shader_module_checked, GpuContext};
use crate::error::{EngineError, Result};
use crate::memory::VramArena;
use crate::pipeline::{
    bind_group, checked_workgroups, compute_pipeline, linear_grid, storage_layout,
};

const ADAMW_WGSL: &str = include_str!("shaders/adamw.wgsl");

/// Hiperparámetros de AdamW.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamWConfig {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
        }
    }
}

impl AdamWConfig {
    pub fn validate(&self) -> Result<()> {
        let finite = |v: f32| v.is_finite();
        if !finite(self.lr) || self.lr <= 0.0 {
            return Err(EngineError::InvalidConfig(format!(
                "AdamW: lr debe ser finito y > 0 (recibido {})",
                self.lr
            )));
        }
        if !finite(self.beta1) || !(0.0..1.0).contains(&self.beta1) {
            return Err(EngineError::InvalidConfig(format!(
                "AdamW: beta1 debe estar en [0, 1) (recibido {})",
                self.beta1
            )));
        }
        if !finite(self.beta2) || !(0.0..1.0).contains(&self.beta2) {
            return Err(EngineError::InvalidConfig(format!(
                "AdamW: beta2 debe estar en [0, 1) (recibido {})",
                self.beta2
            )));
        }
        if !finite(self.eps) || self.eps <= 0.0 {
            return Err(EngineError::InvalidConfig(format!(
                "AdamW: eps debe ser finito y > 0 (recibido {})",
                self.eps
            )));
        }
        if !finite(self.weight_decay) || self.weight_decay < 0.0 {
            return Err(EngineError::InvalidConfig(format!(
                "AdamW: weight_decay debe ser finito y >= 0 (recibido {})",
                self.weight_decay
            )));
        }
        Ok(())
    }
}

/// Instantánea serializable del estado de AdamW (paso, hiperparámetros y
/// momentos `m`/`v` de cada tensor en el orden de `new`). Se usa solo en
/// checkpoint/load, fuera del hot path.
#[derive(Debug, Clone)]
pub struct AdamWSnapshot {
    pub config: AdamWConfig,
    pub step: u32,
    pub m: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
}

/// Layout en GPU de `AdamState` en `adamw.wgsl` (48 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct AdamStateGpu {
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
}

const _: () = assert!(std::mem::size_of::<AdamStateGpu>() == 48);

struct Slot {
    #[allow(dead_code)]
    numel: u32,
    #[allow(dead_code)]
    m: wgpu::Buffer,
    #[allow(dead_code)]
    v: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    grid: (u32, u32),
}

/// Optimizador AdamW en GPU.
pub struct AdamW {
    cfg: AdamWConfig,
    state: wgpu::Buffer,
    pipeline_inc: wgpu::ComputePipeline,
    bind_group_inc: wgpu::BindGroup,
    pipeline_update: wgpu::ComputePipeline,
    slots: Vec<Slot>,
    max_workgroups: u32,
}

impl AdamW {
    /// Crea el optimizador para una lista de pares `(parámetro, gradiente)`.
    ///
    /// Los buffers deben vivir tanto como el optimizador (normalmente los posee
    /// `LoraLayer`). Asigna `m`, `v` (inicializados a cero) y el estado de Adam
    /// en la arena; falla con error de presupuesto si no caben.
    pub fn new(
        ctx: &GpuContext,
        arena: &mut VramArena,
        cfg: AdamWConfig,
        params: &[(&wgpu::Buffer, &wgpu::Buffer)],
    ) -> Result<Self> {
        cfg.validate()?;
        if params.is_empty() {
            return Err(EngineError::InvalidConfig(
                "AdamW: se requiere al menos un tensor (parámetro, gradiente)".into(),
            ));
        }
        let max_workgroups = ctx.limits.max_compute_workgroups_per_dimension;

        let state_gpu = AdamStateGpu {
            lr: cfg.lr,
            beta1: cfg.beta1,
            beta2: cfg.beta2,
            eps: cfg.eps,
            weight_decay: cfg.weight_decay,
            pad0: 0.0,
            pad1: 0.0,
            pad2: 0.0,
            step: 0,
            pad3: 0,
            pad4: 0,
            pad5: 0,
        };
        let state = arena.alloc(
            &ctx.device,
            "adamw.state",
            std::mem::size_of::<AdamStateGpu>() as u64,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        )?;
        ctx.queue
            .write_buffer(&state, 0, bytemuck::bytes_of(&state_gpu));

        let module = create_shader_module_checked(&ctx.device, "adamw.wgsl", ADAMW_WGSL)?;

        let layout_inc = storage_layout(&ctx.device, "adamw.inc.layout", &[(0, false)]);
        let pipeline_inc = compute_pipeline(
            &ctx.device,
            "adamw_inc_step",
            &module,
            "adamw_inc_step",
            &layout_inc,
        )?;
        let bind_group_inc = bind_group(&ctx.device, "adamw.inc.bg", &layout_inc, &[(0, &state)])?;

        let layout_update = storage_layout(
            &ctx.device,
            "adamw.update.layout",
            &[(0, false), (1, false), (2, true), (3, false), (4, false)],
        );
        let pipeline_update = compute_pipeline(
            &ctx.device,
            "adamw_update",
            &module,
            "adamw_update",
            &layout_update,
        )?;

        let mut slots = Vec::with_capacity(params.len());
        for (idx, &(param, grad)) in params.iter().enumerate() {
            if param.size() != grad.size() {
                return Err(EngineError::InvalidConfig(format!(
                    "AdamW: tensor {idx} con tamaño de parámetro {} != gradiente {}",
                    param.size(),
                    grad.size()
                )));
            }
            if param.size() % 4 != 0 {
                return Err(EngineError::InvalidConfig(format!(
                    "AdamW: tensor {idx} con tamaño {} no múltiplo de 4 bytes",
                    param.size()
                )));
            }
            let numel_u64 = param.size() / 4;
            if numel_u64 > u32::MAX as u64 {
                return Err(EngineError::InvalidConfig(format!(
                    "AdamW: tensor {idx} con {numel_u64} elementos supera u32"
                )));
            }
            let numel = numel_u64 as u32;
            let grid = linear_grid(numel_u64, 64, max_workgroups)?;

            // COPY_DST permite restore_state() al cargar un checkpoint; no se
            // usa en el hot path.
            let m = arena.alloc_f32(
                &ctx.device,
                "adamw.m",
                numel as usize,
                wgpu::BufferUsages::COPY_DST,
            )?;
            let v = arena.alloc_f32(
                &ctx.device,
                "adamw.v",
                numel as usize,
                wgpu::BufferUsages::COPY_DST,
            )?;

            // m y v nacen a cero: wgpu garantiza buffers inicializados a cero.
            let bg = bind_group(
                &ctx.device,
                "adamw.update.bg",
                &layout_update,
                &[(0, &state), (1, param), (2, grad), (3, &m), (4, &v)],
            )?;
            slots.push(Slot {
                numel,
                m,
                v,
                bind_group: bg,
                grid,
            });
        }

        Ok(Self {
            cfg,
            state,
            pipeline_inc,
            bind_group_inc,
            pipeline_update,
            slots,
            max_workgroups,
        })
    }

    pub fn config(&self) -> &AdamWConfig {
        &self.cfg
    }

    /// Buffer GPU con el `AdamState` (lr, betas, eps, weight_decay, step).
    pub fn state_buffer(&self) -> &wgpu::Buffer {
        &self.state
    }

    /// Número de tensores gestionados (p. ej. 2 para A y B).
    pub fn num_tensors(&self) -> usize {
        self.slots.len()
    }

    /// Workgroups máximos por dimensión del device (para validaciones).
    pub fn max_workgroups(&self) -> u32 {
        self.max_workgroups
    }

    /// Lee el estado completo (`step` + `m`/`v` por tensor) a CPU. Diagnóstico
    /// y checkpoint; nunca dentro del loop.
    pub fn snapshot_state(&self, ctx: &GpuContext) -> Result<AdamWSnapshot> {
        let state_raw = crate::memory::read_buffer_f32(ctx, &self.state, 12)?;
        // Layout: lr, beta1, beta2, eps, weight_decay, pad0, pad1, pad2, step(u32), pad3..5
        let step_bits = state_raw[8].to_bits();
        let mut m = Vec::with_capacity(self.slots.len());
        let mut v = Vec::with_capacity(self.slots.len());
        for slot in &self.slots {
            let n = slot.numel as usize;
            m.push(crate::memory::read_buffer_f32(ctx, &slot.m, n)?);
            v.push(crate::memory::read_buffer_f32(ctx, &slot.v, n)?);
        }
        Ok(AdamWSnapshot {
            config: self.cfg,
            step: step_bits,
            m,
            v,
        })
    }

    /// Restaura `step`, hiperparámetros y momentos desde una instantánea.
    pub fn restore_state(&self, ctx: &GpuContext, snap: &AdamWSnapshot) -> Result<()> {
        snap.config.validate()?;
        if snap.m.len() != self.slots.len() || snap.v.len() != self.slots.len() {
            return Err(EngineError::InvalidConfig(format!(
                "AdamW restore: la instantánea tiene {} tensores y el optimizador {}",
                snap.m.len(),
                self.slots.len()
            )));
        }
        let state_gpu = AdamStateGpu {
            lr: snap.config.lr,
            beta1: snap.config.beta1,
            beta2: snap.config.beta2,
            eps: snap.config.eps,
            weight_decay: snap.config.weight_decay,
            pad0: 0.0,
            pad1: 0.0,
            pad2: 0.0,
            step: snap.step,
            pad3: 0,
            pad4: 0,
            pad5: 0,
        };
        ctx.queue
            .write_buffer(&self.state, 0, bytemuck::bytes_of(&state_gpu));
        for (idx, slot) in self.slots.iter().enumerate() {
            let n = slot.numel as usize;
            if snap.m[idx].len() != n || snap.v[idx].len() != n {
                return Err(EngineError::InvalidConfig(format!(
                    "AdamW restore: tensor {idx} esperaba {n} elementos y recibió {}/{}",
                    snap.m[idx].len(),
                    snap.v[idx].len()
                )));
            }
            ctx.queue
                .write_buffer(&slot.m, 0, bytemuck::cast_slice(&snap.m[idx]));
            ctx.queue
                .write_buffer(&slot.v, 0, bytemuck::cast_slice(&snap.v[idx]));
        }
        Ok(())
    }

    /// Codifica un paso completo de AdamW: incrementa el contador global de
    /// pasos en GPU y actualiza todos los tensores.
    ///
    /// No asigna nada: reutiliza pipelines y bind groups creados en `new()`.
    pub fn encode_step(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("adamw.step"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline_inc);
        pass.set_bind_group(0, &self.bind_group_inc, &[]);
        pass.dispatch_workgroups(1, 1, 1);

        pass.set_pipeline(&self.pipeline_update);
        for slot in &self.slots {
            if slot.grid.0 == 0 || slot.grid.1 == 0 {
                continue;
            }
            pass.set_bind_group(0, &slot.bind_group, &[]);
            pass.dispatch_workgroups(slot.grid.0, slot.grid.1, 1);
        }
    }
}

/// Valida que `count` workgroups x quepa en una dimensión (helper público para
/// tests de límites).
pub fn max_workgroups_for(ctx: &GpuContext, count: u64) -> Result<u32> {
    checked_workgroups(
        count,
        ctx.limits.max_compute_workgroups_per_dimension,
        "dispatch",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_validation_rejects_bad_values() {
        assert!(AdamWConfig::default().validate().is_ok());
        let bad = [
            AdamWConfig {
                lr: 0.0,
                ..Default::default()
            },
            AdamWConfig {
                lr: f32::NAN,
                ..Default::default()
            },
            AdamWConfig {
                beta1: 1.0,
                ..Default::default()
            },
            AdamWConfig {
                beta2: -0.1,
                ..Default::default()
            },
            AdamWConfig {
                eps: 0.0,
                ..Default::default()
            },
            AdamWConfig {
                weight_decay: -1.0,
                ..Default::default()
            },
        ];
        for cfg in bad {
            assert!(cfg.validate().is_err(), "cfg inválida aceptada: {cfg:?}");
        }
    }

    #[test]
    fn linear_grid_splits_in_two_dimensions() {
        assert_eq!(linear_grid(0, 64, 65535).unwrap(), (0, 0));
        assert_eq!(linear_grid(64, 64, 65535).unwrap(), (1, 1));
        assert_eq!(linear_grid(65, 64, 65535).unwrap(), (2, 1));
        // 100000 elementos → 1563 wg; con max 1000 → (1000, 2)
        assert_eq!(linear_grid(100_000, 64, 1000).unwrap(), (1000, 2));
        assert!(linear_grid(64 * 1001 * 1001, 64, 1000).is_err());
    }
}
