//! Errores del motor.

use thiserror::Error;

/// Bytes en un MiB (el presupuesto de VRAM se expresa en MiB).
pub const MIB: u64 = 1024 * 1024;

/// Resultado del motor.
pub type Result<T> = std::result::Result<T, EngineError>;

/// Todos los modos de fallo del motor. `init()` falla de forma explícita y
/// temprana (nunca a mitad del hot path).
#[derive(Debug, Error)]
pub enum EngineError {
    #[error("no se encontró ningún adaptador Vulkan: {0}")]
    NoAdapter(String),

    #[error("no se pudo seleccionar el adaptador Vulkan: {0}")]
    AdapterRequest(String),

    #[error("no se pudo crear el device Vulkan: {0}")]
    DeviceRequest(String),

    #[error(
        "presupuesto de VRAM excedido al asignar '{label}': se pidieron {requested} bytes, \
         ya hay {current} bytes y el límite es {limit} bytes"
    )]
    VramBudgetExceeded {
        label: String,
        requested: u64,
        current: u64,
        limit: u64,
    },

    #[error("no se pudo determinar la VRAM del dispositivo: {0}")]
    VramUnknown(String),

    #[error("configuración inválida: {0}")]
    InvalidConfig(String),

    #[error("límite del dispositivo excedido: {0}")]
    LimitExceeded(String),

    #[error("error de validación de wgpu: {0}")]
    Validation(String),

    #[error("error compilando shader '{label}': {message}")]
    ShaderCompilation { label: String, message: String },

    #[error("error mapeando buffer a CPU: {0}")]
    Map(String),
}

impl EngineError {
    /// `true` si el error es (directa o indirectamente) un exceso de presupuesto
    /// de VRAM. Útil para tests y para el diagnóstico de `init()`.
    pub fn is_vram_budget_exceeded(&self) -> bool {
        matches!(self, EngineError::VramBudgetExceeded { .. })
    }

    /// Mensaje de error con los tamaños también expresados en MiB.
    pub fn describe_mib(&self) -> String {
        match self {
            EngineError::VramBudgetExceeded {
                label,
                requested,
                current,
                limit,
            } => format!(
                "presupuesto de VRAM excedido al asignar '{label}': se pidieron {:.3} MiB, \
                 ya hay {:.3} MiB y el límite es {:.3} MiB",
                *requested as f64 / MIB as f64,
                *current as f64 / MIB as f64,
                *limit as f64 / MIB as f64
            ),
            other => other.to_string(),
        }
    }
}
