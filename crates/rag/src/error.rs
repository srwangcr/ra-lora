//! Errores del crate RAG.

use thiserror::Error;

/// Error de configuración u operación del índice.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum RagError {
    #[error("configuración RAG inválida: {0}")]
    InvalidConfig(String),
    #[error("documento inválido: {0}")]
    InvalidDocument(String),
}

pub type Result<T> = std::result::Result<T, RagError>;
