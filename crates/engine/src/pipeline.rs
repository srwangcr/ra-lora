//! Helpers internos para construir bind group layouts, bind groups y compute
//! pipelines validados (todos se crean una sola vez en `init()`).

use crate::device::scoped_validation;
use crate::error::{EngineError, Result};

/// Layout de un solo bind group (grupo 0) con `entries = &[(binding, read_only)]`.
///
/// Todos los recursos son storage buffers (`read_only = false` ⇒ `read_write`).
pub(crate) fn storage_layout(
    device: &wgpu::Device,
    label: &str,
    entries: &[(u32, bool)],
) -> wgpu::BindGroupLayout {
    let entries: Vec<wgpu::BindGroupLayoutEntry> = entries
        .iter()
        .map(|&(binding, read_only)| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    })
}

/// Crea un bind group con los buffers enlazados a los bindings indicados.
/// Cada buffer se enlaza completo (`as_entire_binding`).
pub(crate) fn bind_group(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    buffers: &[(u32, &wgpu::Buffer)],
) -> Result<wgpu::BindGroup> {
    let entries: Vec<wgpu::BindGroupEntry<'_>> = buffers
        .iter()
        .map(|&(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    scoped_validation(device, || {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries: &entries,
        })
    })
}

/// Crea un compute pipeline con layout explícito de un bind group.
pub(crate) fn compute_pipeline(
    device: &wgpu::Device,
    label: &str,
    module: &wgpu::ShaderModule,
    entry_point: &str,
    layout: &wgpu::BindGroupLayout,
) -> Result<wgpu::ComputePipeline> {
    scoped_validation(device, || {
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[Some(layout)],
            immediate_size: 0,
        });
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&pipeline_layout),
            module,
            entry_point: Some(entry_point),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        })
    })
}

/// Convierte un número de workgroups en `u32` validando contra
/// `max_compute_workgroups_per_dimension` del dispositivo.
pub(crate) fn checked_workgroups(count: u64, max_per_dim: u32, what: &str) -> Result<u32> {
    if count == 0 {
        return Ok(0);
    }
    if count > max_per_dim as u64 {
        return Err(EngineError::LimitExceeded(format!(
            "{what}: se necesitan {count} workgroups y \
             max_compute_workgroups_per_dimension={max_per_dim}"
        )));
    }
    Ok(count as u32)
}

/// Divide `items` en `(wg_x, wg_y)` para un kernel lineal con `threads` hilos
/// por workgroup. `wg_x` se limita a `max_per_dim`; el resto va en `wg_y`.
pub(crate) fn linear_grid(items: u64, threads: u64, max_per_dim: u32) -> Result<(u32, u32)> {
    if items == 0 {
        return Ok((0, 0));
    }
    let total_wg = items.div_ceil(threads);
    let wg_x = total_wg.min(max_per_dim as u64);
    let wg_y = total_wg.div_ceil(wg_x);
    if wg_y > max_per_dim as u64 {
        return Err(EngineError::LimitExceeded(format!(
            "kernel lineal: {items} elementos exigen {total_wg} workgroups y el máximo 2D es \
             {max_per_dim}²"
        )));
    }
    Ok((wg_x as u32, wg_y as u32))
}
