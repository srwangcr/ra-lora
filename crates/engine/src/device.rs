//! Selección de adaptador **Vulkan**, lectura de límites y presupuesto de VRAM.
//!
//! RA-LoRA compila `wgpu` sin los backends DX12/Metal/GL/WebGPU y crea la
//! instancia con `Backends::VULKAN` exclusivamente: todo el cómputo GPU pasa
//! por compute shaders WGSL sobre Vulkan.

use std::borrow::Cow;
use std::fmt;

use crate::error::{EngineError, Result, MIB};

/// Fracción por defecto de la VRAM detectable que el motor puede usar.
pub const DEFAULT_VRAM_FRACTION: f64 = 0.60;

// ---------------------------------------------------------------------------
// Detección de VRAM (sysfs / proc). wgpu no expone los heaps de Vulkan, así que
// leemos la VRAM física del dispositivo desde el sistema operativo.
// ---------------------------------------------------------------------------

/// VRAM física detectada en el host.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VramDetection {
    /// VRAM total del dispositivo en bytes.
    pub total_bytes: u64,
    /// VRAM actualmente en uso (si el SO lo expone).
    pub used_bytes: Option<u64>,
    /// De dónde salió el dato (ruta sysfs/proc), para trazabilidad.
    pub source: String,
}

/// Intenta detectar la VRAM física del host (Linux: sysfs `amdgpu`/`radeon`,
/// `/proc/driver/nvidia`). Devuelve `None` si no hay fuente disponible.
pub fn detect_vram() -> Option<VramDetection> {
    #[cfg(target_os = "linux")]
    {
        detect_vram_linux_sysfs().or_else(detect_vram_nvidia_proc)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

#[cfg(target_os = "linux")]
fn detect_vram_linux_sysfs() -> Option<VramDetection> {
    let entries = std::fs::read_dir("/sys/class/drm").ok()?;
    let mut best: Option<VramDetection> = None;
    for entry in entries.flatten() {
        let file_name = entry.file_name();
        let name = file_name.to_string_lossy();
        let is_card = name
            .strip_prefix("card")
            .is_some_and(|rest| !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()));
        if !is_card {
            continue;
        }
        let dev = entry.path().join("device");
        let total_path = dev.join("mem_info_vram_total");
        let Ok(raw_total) = std::fs::read_to_string(&total_path) else {
            continue;
        };
        let Ok(total_bytes) = raw_total.trim().parse::<u64>() else {
            continue;
        };
        if total_bytes == 0 {
            continue;
        }
        let used_bytes = std::fs::read_to_string(dev.join("mem_info_vram_used"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok());
        let detection = VramDetection {
            total_bytes,
            used_bytes,
            source: total_path.display().to_string(),
        };
        if best
            .as_ref()
            .is_none_or(|b| detection.total_bytes > b.total_bytes)
        {
            best = Some(detection);
        }
    }
    best
}

#[cfg(target_os = "linux")]
fn detect_vram_nvidia_proc() -> Option<VramDetection> {
    let gpus = std::fs::read_dir("/proc/driver/nvidia/gpus").ok()?;
    for gpu in gpus.flatten() {
        let path = gpu.path().join("information");
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        for line in text.lines() {
            let Some((key, value)) = line.split_once(':') else {
                continue;
            };
            let key = key.trim();
            if !(key.eq_ignore_ascii_case("Video Memory") || key.eq_ignore_ascii_case("Memory")) {
                continue;
            }
            let mut parts = value.split_whitespace();
            let (Some(number), Some(unit)) = (parts.next(), parts.next()) else {
                continue;
            };
            let Ok(number) = number.parse::<u64>() else {
                continue;
            };
            let multiplier = match unit.to_ascii_lowercase().as_str() {
                "gib" => 1024 * MIB,
                "mib" => MIB,
                "kb" | "kib" => 1024,
                "gb" => 1_000_000_000,
                "mb" => 1_000_000,
                _ => continue,
            };
            return Some(VramDetection {
                total_bytes: number.saturating_mul(multiplier),
                used_bytes: None,
                source: path.display().to_string(),
            });
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Presupuesto de VRAM
// ---------------------------------------------------------------------------

/// Cómo se fijó el presupuesto de VRAM.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BudgetOrigin {
    /// Porcentaje de la VRAM total detectada (por defecto 60%).
    Fraction { fraction: f64, total_bytes: u64 },
    /// Tope duro en MiB (`--vram-mb`).
    HardCapMb(u64),
    /// Tope duro en bytes.
    HardCapBytes(u64),
}

/// Presupuesto duro de VRAM para una instancia del motor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VramBudget {
    limit_bytes: u64,
    origin: BudgetOrigin,
}

impl VramBudget {
    /// Tope duro en MiB (`1 MiB = 1024²` bytes).
    pub fn hard_cap_mb(mb: u64) -> Result<Self> {
        if mb == 0 {
            return Err(EngineError::InvalidConfig(
                "el tope de VRAM (--vram-mb) debe ser > 0".into(),
            ));
        }
        let limit_bytes = mb
            .checked_mul(MIB)
            .ok_or_else(|| EngineError::InvalidConfig("--vram-mb desborda u64".into()))?;
        Ok(Self {
            limit_bytes,
            origin: BudgetOrigin::HardCapMb(mb),
        })
    }

    /// Tope duro en bytes.
    pub fn hard_cap_bytes(bytes: u64) -> Result<Self> {
        if bytes == 0 {
            return Err(EngineError::InvalidConfig(
                "el tope de VRAM debe ser > 0 bytes".into(),
            ));
        }
        Ok(Self {
            limit_bytes: bytes,
            origin: BudgetOrigin::HardCapBytes(bytes),
        })
    }

    /// Fracción de la VRAM total detectada (0 < fraction <= 1).
    pub fn fraction_of_total(total_bytes: u64, fraction: f64) -> Result<Self> {
        if !(fraction > 0.0 && fraction <= 1.0) || !fraction.is_finite() {
            return Err(EngineError::InvalidConfig(format!(
                "fracción de VRAM inválida: {fraction} (debe estar en (0, 1])"
            )));
        }
        if total_bytes == 0 {
            return Err(EngineError::VramUnknown(
                "el dispositivo reporta 0 bytes de VRAM".into(),
            ));
        }
        let limit_bytes = ((total_bytes as f64) * fraction).floor() as u64;
        Ok(Self {
            limit_bytes: limit_bytes.max(1),
            origin: BudgetOrigin::Fraction {
                fraction,
                total_bytes,
            },
        })
    }

    /// Presupuesto por defecto: 60% de la VRAM detectada. Si no se pudo
    /// detectar VRAM devuelve [`EngineError::VramUnknown`] (el usuario debe
    /// pasar un tope explícito con `--vram-mb`).
    pub fn default_for_detected(total_bytes: Option<u64>) -> Result<Self> {
        let total = total_bytes.ok_or_else(|| {
            EngineError::VramUnknown(
                "no se pudo leer la VRAM del dispositivo; pasa un tope explícito (--vram-mb)"
                    .into(),
            )
        })?;
        Self::fraction_of_total(total, DEFAULT_VRAM_FRACTION)
    }

    /// Límite duro en bytes.
    pub fn limit_bytes(&self) -> u64 {
        self.limit_bytes
    }

    /// Origen del presupuesto.
    pub fn origin(&self) -> BudgetOrigin {
        self.origin
    }

    /// Límite en MiB.
    pub fn limit_mib(&self) -> f64 {
        self.limit_bytes as f64 / MIB as f64
    }
}

impl fmt::Display for VramBudget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.origin {
            BudgetOrigin::Fraction {
                fraction,
                total_bytes,
            } => write!(
                f,
                "{:.1} MiB ({:.0}% de {:.1} MiB detectados)",
                self.limit_mib(),
                fraction * 100.0,
                total_bytes as f64 / MIB as f64
            ),
            BudgetOrigin::HardCapMb(mb) => {
                write!(f, "{:.1} MiB (tope duro --vram-mb={mb})", self.limit_mib())
            }
            BudgetOrigin::HardCapBytes(bytes) => {
                write!(f, "{:.1} MiB (tope duro {bytes} bytes)", self.limit_mib())
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Límites e informes de adaptadores
// ---------------------------------------------------------------------------

/// Subconjunto de `wgpu::Limits` relevante para el motor, en un tipo propio
/// para poder mostrarlo/serializarlo sin depender de wgpu en el CLI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LimitSummary {
    pub max_storage_buffer_binding_size: u64,
    pub max_buffer_size: u64,
    pub max_compute_workgroups_per_dimension: u32,
    pub max_compute_invocations_per_workgroup: u32,
    pub max_compute_workgroup_size_x: u32,
    pub max_compute_workgroup_size_y: u32,
    pub max_compute_workgroup_size_z: u32,
    pub max_storage_buffers_per_shader_stage: u32,
}

impl LimitSummary {
    pub fn from_limits(l: &wgpu::Limits) -> Self {
        Self {
            max_storage_buffer_binding_size: l.max_storage_buffer_binding_size,
            max_buffer_size: l.max_buffer_size,
            max_compute_workgroups_per_dimension: l.max_compute_workgroups_per_dimension,
            max_compute_invocations_per_workgroup: l.max_compute_invocations_per_workgroup,
            max_compute_workgroup_size_x: l.max_compute_workgroup_size_x,
            max_compute_workgroup_size_y: l.max_compute_workgroup_size_y,
            max_compute_workgroup_size_z: l.max_compute_workgroup_size_z,
            max_storage_buffers_per_shader_stage: l.max_storage_buffers_per_shader_stage,
        }
    }
}

/// Informe de un adaptador Vulkan enumerado (para `ra-lora info`).
#[derive(Debug, Clone)]
pub struct AdapterReport {
    pub index: usize,
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver: String,
    pub driver_info: String,
    pub pci_bus_id: String,
    pub limits: LimitSummary,
}

/// Datos del adaptador/device con el que se creó el contexto.
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub adapter_index: usize,
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver: String,
    pub driver_info: String,
    pub pci_bus_id: String,
    pub limits: LimitSummary,
    pub vram: Option<VramDetection>,
}

fn create_vulkan_instance() -> wgpu::Instance {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    // Backend VULKAN exclusivamente (la feature `dx12`/`metal`/`gles` ni
    // siquiera está compilada).
    desc.backends = wgpu::Backends::VULKAN;
    wgpu::Instance::new(desc)
}

fn backend_name(b: wgpu::Backend) -> String {
    format!("{b:?}")
}

fn device_type_name(t: wgpu::DeviceType) -> String {
    match t {
        wgpu::DeviceType::DiscreteGpu => "DiscreteGpu".into(),
        wgpu::DeviceType::IntegratedGpu => "IntegratedGpu".into(),
        wgpu::DeviceType::VirtualGpu => "VirtualGpu".into(),
        wgpu::DeviceType::Cpu => "Cpu".into(),
        wgpu::DeviceType::Other => "Other".into(),
    }
}

/// Enumera todos los adaptadores Vulkan detectados y sus límites.
///
/// No crea ningún device lógico: es seguro llamarlo en cualquier momento.
pub fn list_vulkan_adapters() -> Result<Vec<AdapterReport>> {
    let instance = create_vulkan_instance();
    let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN));
    let reports = adapters
        .iter()
        .enumerate()
        .filter(|(_, a)| a.get_info().backend == wgpu::Backend::Vulkan)
        .map(|(index, adapter)| {
            let info = adapter.get_info();
            AdapterReport {
                index,
                name: info.name,
                backend: backend_name(info.backend),
                device_type: device_type_name(info.device_type),
                vendor_id: info.vendor,
                device_id: info.device,
                driver: info.driver,
                driver_info: info.driver_info,
                pci_bus_id: info.device_pci_bus_id,
                limits: LimitSummary::from_limits(&adapter.limits()),
            }
        })
        .collect();
    Ok(reports)
}

/// Opciones de creación de [`GpuContext`].
#[derive(Debug, Clone, Default)]
pub struct ContextOptions {
    /// Presupuesto de VRAM. `None` ⇒ 60% de la VRAM detectada.
    pub budget: Option<VramBudget>,
    /// Índice dentro de la lista de adaptadores Vulkan (ver `list_vulkan_adapters`).
    pub adapter_index: Option<usize>,
    /// Permitir adaptadores de tipo `Cpu` (p. ej. lavapipe). Por defecto no.
    pub allow_cpu: bool,
}

/// Contexto GPU: device + queue Vulkan, límites, presupuesto e información.
pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: DeviceInfo,
    pub limits: wgpu::Limits,
    pub budget: VramBudget,
}

impl GpuContext {
    /// Selecciona un adaptador Vulkan y crea el device lógico.
    ///
    /// Orden de preferencia (sin `adapter_index`): DiscreteGpu > IntegratedGpu
    /// > VirtualGpu > Other. Los adaptadores `Cpu` se rechazan salvo
    /// `allow_cpu = true`.
    pub fn new(options: &ContextOptions) -> Result<Self> {
        let instance = create_vulkan_instance();
        let adapters: Vec<wgpu::Adapter> =
            pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN))
                .into_iter()
                .filter(|a| a.get_info().backend == wgpu::Backend::Vulkan)
                .collect();
        if adapters.is_empty() {
            return Err(EngineError::NoAdapter(
                "no hay adaptadores Vulkan disponibles (¿driver RADV/ANV/NVK instalado?)".into(),
            ));
        }

        let vram = detect_vram();

        // Índice de adaptador dentro de la lista filtrada (la misma que expone
        // `list_vulkan_adapters`).
        let adapter_index = match options.adapter_index {
            Some(idx) => {
                if idx >= adapters.len() {
                    return Err(EngineError::InvalidConfig(format!(
                        "--adapter {idx} fuera de rango: hay {} adaptador(es) Vulkan",
                        adapters.len()
                    )));
                }
                idx
            }
            None => pick_adapter(&adapters, options.allow_cpu).ok_or_else(|| {
                EngineError::NoAdapter(
                    "sólo se detectaron adaptadores Vulkan de tipo CPU; usa --allow-cpu para \
                     forzarlos o instala un driver de GPU"
                        .into(),
                )
            })?,
        };

        let adapter = adapters[adapter_index].clone();
        let adapter_info = adapter.get_info();
        let limits = adapter.limits();

        let budget = match options.budget {
            Some(b) => b,
            None => VramBudget::default_for_detected(vram.as_ref().map(|v| v.total_bytes))?,
        };

        let device_descriptor = wgpu::DeviceDescriptor {
            label: Some("ra-lora-device"),
            required_features: wgpu::Features::empty(),
            required_limits: limits.clone(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
            ..Default::default()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&device_descriptor))
            .map_err(|e| EngineError::DeviceRequest(e.to_string()))?;

        let info = DeviceInfo {
            adapter_index,
            name: adapter_info.name,
            backend: backend_name(adapter_info.backend),
            device_type: device_type_name(adapter_info.device_type),
            vendor_id: adapter_info.vendor,
            device_id: adapter_info.device,
            driver: adapter_info.driver,
            driver_info: adapter_info.driver_info,
            pci_bus_id: adapter_info.device_pci_bus_id,
            limits: LimitSummary::from_limits(&limits),
            vram,
        };

        Ok(Self {
            device,
            queue,
            info,
            limits,
            budget,
        })
    }

    /// Crea un `CommandEncoder` nuevo. Es un objeto de control del host (no
    /// asigna VRAM de la arena ni tensores); el loop de entrenamiento crea uno
    /// por paso.
    pub fn begin_commands(&self) -> wgpu::CommandEncoder {
        self.device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ra-lora.commands"),
            })
    }

    /// Finaliza el encoder, envía el command buffer a la cola Vulkan y espera
    /// (`PollType::Wait`) a que el GPU termine.
    pub fn submit(&self, encoder: wgpu::CommandEncoder) -> Result<()> {
        self.queue.submit(Some(encoder.finish()));
        self.wait_idle()
    }

    /// Bloquea hasta que todo el trabajo enviado a la cola haya terminado.
    pub fn wait_idle(&self) -> Result<()> {
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map(|_| ())
            .map_err(|e| EngineError::Map(format!("poll del device: {e}")))
    }
}

fn adapter_rank(device_type: wgpu::DeviceType) -> u8 {
    match device_type {
        wgpu::DeviceType::DiscreteGpu => 4,
        wgpu::DeviceType::IntegratedGpu => 3,
        wgpu::DeviceType::VirtualGpu => 2,
        wgpu::DeviceType::Other => 1,
        wgpu::DeviceType::Cpu => 0,
    }
}

fn pick_adapter(adapters: &[wgpu::Adapter], allow_cpu: bool) -> Option<usize> {
    let mut best: Option<(usize, u8)> = None;
    for (idx, adapter) in adapters.iter().enumerate() {
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu && !allow_cpu {
            continue;
        }
        let rank = adapter_rank(info.device_type);
        if best.is_none_or(|(_, best_rank)| rank > best_rank) {
            best = Some((idx, rank));
        }
    }
    best.map(|(idx, _)| idx)
}

// ---------------------------------------------------------------------------
// Helpers de validación / compilación de shaders
// ---------------------------------------------------------------------------

/// Ejecuta `f` dentro de un error scope de validación de wgpu y convierte
/// cualquier error de validación en [`EngineError::Validation`] en vez de dejar
/// que wgpu aborte el proceso.
pub(crate) fn scoped_validation<T>(device: &wgpu::Device, f: impl FnOnce() -> T) -> Result<T> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let out = f();
    match pollster::block_on(scope.pop()) {
        Some(err) => Err(EngineError::Validation(err.to_string())),
        None => Ok(out),
    }
}

/// Compila un módulo WGSL comprobando errores de compilación explícitamente.
pub(crate) fn create_shader_module_checked(
    device: &wgpu::Device,
    label: &str,
    source: &'static str,
) -> Result<wgpu::ShaderModule> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(source)),
    });
    let compile_errors = |module: &wgpu::ShaderModule| -> Vec<String> {
        let compilation = pollster::block_on(module.get_compilation_info());
        compilation
            .messages
            .iter()
            .filter(|m| m.message_type == wgpu::CompilationMessageType::Error)
            .map(|m| match &m.location {
                Some(loc) => format!("{}:{}: {}", loc.line_number, loc.line_position, m.message),
                None => m.message.clone(),
            })
            .collect()
    };
    let scoped_err = pollster::block_on(scope.pop());
    if let Some(err) = scoped_err {
        let detail = compile_errors(&module);
        return Err(EngineError::ShaderCompilation {
            label: label.to_string(),
            message: if detail.is_empty() {
                err.to_string()
            } else {
                format!("{}\n{}", err, detail.join("\n"))
            },
        });
    }
    let errors = compile_errors(&module);
    if !errors.is_empty() {
        return Err(EngineError::ShaderCompilation {
            label: label.to_string(),
            message: errors.join("\n"),
        });
    }
    Ok(module)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_hard_cap_mb() {
        let b = VramBudget::hard_cap_mb(256).unwrap();
        assert_eq!(b.limit_bytes(), 256 * MIB);
        assert_eq!(b.origin(), BudgetOrigin::HardCapMb(256));
        assert!((b.limit_mib() - 256.0).abs() < 1e-12);
        assert!(VramBudget::hard_cap_mb(0).is_err());
    }

    #[test]
    fn budget_default_is_60_percent() {
        let total = 4096 * MIB;
        let b = VramBudget::default_for_detected(Some(total)).unwrap();
        assert_eq!(b.limit_bytes(), (total as f64 * 0.60) as u64);
        assert!(
            matches!(b.origin(), BudgetOrigin::Fraction { fraction, .. } if (fraction - 0.6).abs() < 1e-12)
        );
    }

    #[test]
    fn budget_unknown_vram_is_an_error() {
        let err = VramBudget::default_for_detected(None).unwrap_err();
        assert!(matches!(err, EngineError::VramUnknown(_)));
        assert!(VramBudget::fraction_of_total(0, 0.6).is_err());
        assert!(VramBudget::fraction_of_total(1024, 0.0).is_err());
        assert!(VramBudget::fraction_of_total(1024, 1.5).is_err());
        assert!(VramBudget::fraction_of_total(1024, f64::NAN).is_err());
    }
}
