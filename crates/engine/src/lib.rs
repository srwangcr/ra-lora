//! # RA-LoRA Engine
//!
//! Motor de cómputo en Rust puro sobre `wgpu` con backend **Vulkan exclusivo**
//! y compute shaders **WGSL**, diseñado para GPUs legacy de 2–4 GB de VRAM
//! (AMD Polaris, NVIDIA Maxwell, …).
//!
//! ## Piezas
//!
//! * [`device`] — selección de adaptador Vulkan, lectura de límites, detección
//!   de VRAM y [`device::VramBudget`] (60% por defecto o tope duro en MiB).
//! * [`memory`] — [`memory::VramArena`]: asignación estática con contabilidad
//!   estricta; `alloc()` falla con [`error::EngineError::VramBudgetExceeded`] si
//!   una asignación de `init()` no cabe.
//! * [`lora`] — [`lora::LoraLayer`]: capa lineal con `W` congelado + adaptadores
//!   `A`, `B`, con shaders `forward.wgsl` y `backward.wgsl`.
//! * [`optim`] — [`optim::AdamW`]: AdamW en GPU sobre los adaptadores.
//! * [`reference`] — espejo CPU en `f32` de la matemática WGSL + gradientes
//!   numéricos por diferencias finitas (usados por los tests).
//!
//! ## Contrato de memoria (hot path)
//!
//! ```text
//! let mut arena = VramArena::with_budget(budget, &ctx.limits);
//! let layer = LoraLayer::new(&ctx, &mut arena, cfg, tokens)?;   // ÚNICO punto de asignación
//! let optim = AdamW::new(&ctx, &mut arena, adam_cfg, &layer.trainable_pairs())?;
//! // ... init de datos con layer.write_* / queue.write_buffer ...
//!
//! // Loop de entrenamiento: CERO create_buffer, CERO write_buffer, CERO heap propio.
//! for _ in 0..iters {
//!     let mut enc = ctx.begin_commands();
//!     layer.encode_step(&mut enc);   // forward + loss_grad + backward
//!     optim.encode_step(&mut enc);   // adamw_inc_step + adamw_update
//!     ctx.queue.submit(Some(enc.finish()));
//! }
//! ```
//!
//! ## Ejemplo mínimo
//!
//! ```no_run
//! use ra_lora_engine::{device::{ContextOptions, GpuContext}, memory::VramArena, lora::{LoraConfig, LoraLayer}, optim::{AdamW, AdamWConfig}};
//!
//! # fn main() -> ra_lora_engine::Result<()> {
//! let ctx = GpuContext::new(&ContextOptions::default())?;
//! let mut arena = VramArena::with_budget(ctx.budget, &ctx.limits);
//! let layer = LoraLayer::new(&ctx, &mut arena, LoraConfig::new(256, 256, 8), 64)?;
//! let optim = AdamW::new(&ctx, &mut arena, AdamWConfig::default(), &layer.trainable_pairs())?;
//! layer.write_x(&ctx.queue, &vec![0.0; 64 * 256])?;
//! layer.write_w(&ctx.queue, &vec![0.0; 256 * 256])?;
//! layer.write_a(&ctx.queue, &vec![0.0; 8 * 256])?;
//! layer.write_b(&ctx.queue, &vec![0.0; 256 * 8])?;
//! layer.write_target(&ctx.queue, &vec![0.5; 64 * 256])?;
//!
//! for _ in 0..10 {
//!     let mut enc = ctx.begin_commands();
//!     layer.encode_step(&mut enc);
//!     optim.encode_step(&mut enc);
//!     ctx.submit(enc)?;
//! }
//! println!("{:?}", arena.stats());
//! # Ok(()) }
//! ```

pub mod checkpoint;
pub mod device;
pub mod error;
pub mod lora;
pub mod memory;
pub mod optim;
pub(crate) mod pipeline;
pub mod reference;
pub mod reference_transformer;
pub mod rng;
pub mod tiny_model;

pub use device::{
    detect_vram, list_vulkan_adapters, AdapterReport, BudgetOrigin, ContextOptions, DeviceInfo,
    GpuContext, LimitSummary, VramBudget, VramDetection,
};
pub use error::{EngineError, Result};
pub use lora::{LoraConfig, LoraLayer};
pub use memory::{ArenaStats, VramArena};
pub use optim::{AdamW, AdamWConfig};
pub use tiny_model::{KvCache, LossReader, TinyModel, TinyModelConfig, MAX_SEQ_LEN};

#[cfg(test)]
mod cpu_tests;
#[cfg(test)]
mod gpu_kernel_tests;
