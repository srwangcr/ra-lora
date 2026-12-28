//! Arena estática de VRAM con contabilidad estricta de presupuesto.
//!
//! Política de memoria de RA-LoRA:
//!
//! * **Todo** buffer GPU se asigna en `init()` a través de [`VramArena::alloc`].
//! * El hot path de entrenamiento **no llama** a `create_buffer`: sólo reutiliza
//!   los buffers y bind groups pre-creados.
//! * Si una asignación excediera [`VramArena::limit_bytes`] se devuelve
//!   [`EngineError::VramBudgetExceeded`] sin tocar el estado de la arena.
//! * La arena retiene los buffers hasta que se destruye (arena "bump" estática),
//!   por lo que `live_bytes` sólo crece durante `init()` y permanece constante
//!   durante el entrenamiento. `allocations()` es el contador que `bench-h0`
//!   usa para demostrar cero asignaciones en el loop.

use std::fmt;

use crate::device::VramBudget;
use crate::error::{EngineError, Result};

/// Alineación usada para tamaños de buffer (wgpu exige múltiplos de 4 para
/// copias/mapeos; 16 deja holgura para futuros usos uniform).
const ALLOC_ALIGN: u64 = 16;

/// Redondea `value` hacia arriba al múltiplo de `align` (potencia de dos).
#[inline]
pub fn align_up(value: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    (value + align - 1) & !(align - 1)
}

/// Instantánea de la contabilidad de la arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ArenaStats {
    /// Presupuesto duro en bytes.
    pub limit_bytes: u64,
    /// Bytes vivos ahora mismo (suma de `buffer.size()`).
    pub live_bytes: u64,
    /// Pico histórico de bytes vivos (máximo de `live_bytes`).
    pub peak_bytes: u64,
    /// Número acumulado de llamadas exitosas a `create_buffer`.
    pub allocations: u64,
    /// Número de buffers vivos.
    pub live_buffers: u64,
}

impl ArenaStats {
    pub fn live_mib(&self) -> f64 {
        self.live_bytes as f64 / (1024.0 * 1024.0)
    }
    pub fn peak_mib(&self) -> f64 {
        self.peak_bytes as f64 / (1024.0 * 1024.0)
    }
    pub fn limit_mib(&self) -> f64 {
        self.limit_bytes as f64 / (1024.0 * 1024.0)
    }
    pub fn headroom_bytes(&self) -> u64 {
        self.limit_bytes.saturating_sub(self.live_bytes)
    }
}

/// Arena de buffers GPU con presupuesto duro.
///
/// No implementa `Clone` a propósito: es la única fuente de verdad de la VRAM
/// reservada por el motor.
pub struct VramArena {
    limit_bytes: u64,
    live_bytes: u64,
    peak_bytes: u64,
    allocations: u64,
    live_buffers: u64,
    /// Retiene todos los buffers hasta que la arena se destruye. El `Vec` sólo
    /// crece en `init()`.
    buffers: Vec<wgpu::Buffer>,
    max_buffer_size: u64,
    max_storage_binding_size: u64,
}

impl fmt::Debug for VramArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VramArena")
            .field("stats", &self.stats())
            .finish()
    }
}

impl VramArena {
    /// Crea una arena con un presupuesto duro en bytes y los límites del device.
    pub fn new(limit_bytes: u64, device_limits: &wgpu::Limits) -> Self {
        Self {
            limit_bytes,
            live_bytes: 0,
            peak_bytes: 0,
            allocations: 0,
            live_buffers: 0,
            buffers: Vec::new(),
            max_buffer_size: device_limits.max_buffer_size,
            max_storage_binding_size: device_limits.max_storage_buffer_binding_size,
        }
    }

    /// Crea una arena a partir de un [`VramBudget`].
    pub fn with_budget(budget: VramBudget, device_limits: &wgpu::Limits) -> Self {
        Self::new(budget.limit_bytes(), device_limits)
    }

    /// Presupuesto duro en bytes.
    pub fn limit_bytes(&self) -> u64 {
        self.limit_bytes
    }

    /// Comprueba si caben `size_bytes` adicionales sin exceder el presupuesto.
    pub fn can_allocate(&self, size_bytes: u64) -> bool {
        self.live_bytes
            .checked_add(size_bytes)
            .is_some_and(|total| total <= self.limit_bytes)
    }

    /// Asigna un buffer GPU contabilizándolo contra el presupuesto.
    ///
    /// * Falla con [`EngineError::VramBudgetExceeded`] si excede el presupuesto
    ///   (sin modificar la contabilidad).
    /// * Falla con [`EngineError::LimitExceeded`] si el tamaño supera
    ///   `max_buffer_size`, o `max_storage_buffer_binding_size` cuando el buffer
    ///   se usará como storage (todos los tensores del motor lo son).
    ///
    /// Debe llamarse **sólo durante `init()`**.
    pub fn alloc(
        &mut self,
        device: &wgpu::Device,
        label: &str,
        size_bytes: u64,
        usage: wgpu::BufferUsages,
    ) -> Result<wgpu::Buffer> {
        if size_bytes == 0 {
            return Err(EngineError::InvalidConfig(format!(
                "buffer '{label}' con tamaño 0"
            )));
        }
        let size = align_up(size_bytes, ALLOC_ALIGN);

        // 1) Presupuesto de VRAM: comprobación previa, sin efectos laterales.
        if !self.can_allocate(size) {
            return Err(EngineError::VramBudgetExceeded {
                label: label.to_string(),
                requested: size,
                current: self.live_bytes,
                limit: self.limit_bytes,
            });
        }

        // 2) Límites del dispositivo.
        if size > self.max_buffer_size {
            return Err(EngineError::LimitExceeded(format!(
                "buffer '{label}' de {size} bytes supera max_buffer_size={}",
                self.max_buffer_size
            )));
        }
        if usage.contains(wgpu::BufferUsages::STORAGE) && size > self.max_storage_binding_size {
            return Err(EngineError::LimitExceeded(format!(
                "buffer storage '{label}' de {size} bytes supera \
                 max_storage_buffer_binding_size={}",
                self.max_storage_binding_size
            )));
        }

        // 3) Única llamada real a create_buffer del motor.
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        });

        self.buffers.push(buffer.clone());
        self.live_bytes += size;
        self.peak_bytes = self.peak_bytes.max(self.live_bytes);
        self.allocations += 1;
        self.live_buffers += 1;
        Ok(buffer)
    }

    /// Asigna un tensor `f32` (alineado) con los usos indicados.
    ///
    /// `extra_usage` se OR-ea con `STORAGE | COPY_SRC` (lectura de diagnóstico).
    pub fn alloc_f32(
        &mut self,
        device: &wgpu::Device,
        label: &str,
        elements: usize,
        extra_usage: wgpu::BufferUsages,
    ) -> Result<wgpu::Buffer> {
        let size = (elements as u64).checked_mul(4).ok_or_else(|| {
            EngineError::InvalidConfig(format!("tensor '{label}' demasiado grande"))
        })?;
        self.alloc(
            device,
            label,
            size,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | extra_usage,
        )
    }

    /// Instantánea de la contabilidad.
    pub fn stats(&self) -> ArenaStats {
        ArenaStats {
            limit_bytes: self.limit_bytes,
            live_bytes: self.live_bytes,
            peak_bytes: self.peak_bytes,
            allocations: self.allocations,
            live_buffers: self.live_buffers,
        }
    }
}

/// Lee `size_bytes` de un buffer GPU a CPU (sólo diagnóstico / tests / métricas
/// fuera del hot path). Asigna un staging buffer temporal fuera de la arena.
pub fn read_buffer_bytes(
    ctx: &crate::device::GpuContext,
    buffer: &wgpu::Buffer,
    size_bytes: u64,
) -> Result<Vec<u8>> {
    read_buffer_bytes_at(ctx, buffer, 0, size_bytes)
}

/// Lee `size_bytes` a partir de `offset_bytes` de un buffer GPU a CPU.
pub fn read_buffer_bytes_at(
    ctx: &crate::device::GpuContext,
    buffer: &wgpu::Buffer,
    offset_bytes: u64,
    size_bytes: u64,
) -> Result<Vec<u8>> {
    if offset_bytes % 4 != 0 {
        return Err(EngineError::InvalidConfig(format!(
            "lectura con offset {offset_bytes} no múltiplo de 4"
        )));
    }
    let size = align_up(size_bytes, 4);
    let end = offset_bytes
        .checked_add(size)
        .ok_or_else(|| EngineError::InvalidConfig("lectura desborda u64".into()))?;
    if end > buffer.size() {
        return Err(EngineError::InvalidConfig(format!(
            "lectura de {size} bytes en offset {offset_bytes} sobre buffer de {} bytes",
            buffer.size()
        )));
    }
    let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("diagnostic-readback-staging"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("diagnostic-readback"),
        });
    encoder.copy_buffer_to_buffer(buffer, offset_bytes, &staging, 0, size);
    ctx.queue.submit(Some(encoder.finish()));

    let slice = staging.slice(..);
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

    let data = {
        let view = slice
            .get_mapped_range()
            .map_err(|e| EngineError::Map(e.to_string()))?;
        view.to_vec()
    };
    staging.unmap();
    Ok(data)
}

/// Lee un tensor `f32` completo del GPU.
pub fn read_buffer_f32(
    ctx: &crate::device::GpuContext,
    buffer: &wgpu::Buffer,
    elements: usize,
) -> Result<Vec<f32>> {
    read_buffer_f32_at(ctx, buffer, 0, elements)
}

/// Lee `elements` valores `f32` empezando en `element_offset`.
pub fn read_buffer_f32_at(
    ctx: &crate::device::GpuContext,
    buffer: &wgpu::Buffer,
    element_offset: usize,
    elements: usize,
) -> Result<Vec<f32>> {
    let offset_bytes = (element_offset as u64) * 4;
    let bytes = read_buffer_bytes_at(ctx, buffer, offset_bytes, (elements * 4) as u64)?;
    let mut out = vec![0.0f32; elements];
    for (dst, chunk) in out.iter_mut().zip(bytes.chunks_exact(4)) {
        *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn align_up_rounds_to_multiples() {
        assert_eq!(align_up(1, 16), 16);
        assert_eq!(align_up(16, 16), 16);
        assert_eq!(align_up(17, 16), 32);
        assert_eq!(align_up(0, 16), 0);
    }

    #[test]
    fn budget_check_is_side_effect_free() {
        // No requiere device: sólo comprobamos la aritmética de `can_allocate`.
        let limits = wgpu::Limits::default();
        let arena = VramArena::new(1024, &limits);
        assert!(arena.can_allocate(1024));
        assert!(!arena.can_allocate(1025));
        let stats = arena.stats();
        assert_eq!(stats.live_bytes, 0);
        assert_eq!(stats.allocations, 0);
        assert_eq!(stats.limit_bytes, 1024);
        assert_eq!(arena.limit_bytes(), 1024);
    }
}
