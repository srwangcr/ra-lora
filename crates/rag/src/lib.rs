//! # RA-LoRA RAG
//!
//! Memoria externa **en CPU**, desacoplada por completo del motor GPU
//! (`ra-lora-engine` no depende de este crate y viceversa).
//!
//! ## Piezas
//!
//! * [`tokenizer`] — trait [`tokenizer::Tokenizer`] enchufable (BPE cargado de
//!   `safetensors` en el futuro) y [`tokenizer::SimpleTokenizer`] determinista.
//! * [`chunk`] — troceado determinista por ventanas de palabras con
//!   solapamiento ([`chunk::chunk_text`]).
//! * [`embed`] — trait [`embed::Embedder`] y [`embed::HashingEmbedder`]
//!   (feature hashing con signo + normalización L2).
//! * [`index`] — [`index::MemoryIndex`]: índice vectorial en memoria con
//!   búsqueda híbrida **BM25 + coseno** y fusión lineal configurable.
//! * [`queue`] — [`queue::SpscQueue`]: cola lock-free SPSC de capacidad fija
//!   para desacoplar la ingesta de documentos del indexado en CPU.
//!
//! ## Ejemplo
//!
//! ```
//! use ra_lora_rag::{IndexConfig, MemoryIndex};
//!
//! let mut index = MemoryIndex::new(IndexConfig::default())?;
//! index.upsert_document(
//!     "doc-1",
//!     Some("LoRA en Vulkan".into()),
//!     "RA-LoRA entrena adaptadores LoRA con compute shaders WGSL sobre Vulkan.",
//! )?;
//! let hits = index.search("adaptadores lora vulkan", 3);
//! assert_eq!(hits[0].doc_id, "doc-1");
//! # Ok::<(), ra_lora_rag::RagError>(())
//! ```
//!
//! ## Persistencia
//!
//! El índice vive en memoria. La persistencia en SQLite (una tabla de
//! documentos/chunks + FTS5 para BM25 y un blob `f32` para los embeddings) es
//! una extensión natural que respetaría las mismas estructuras
//! [`index::SearchHit`] y [`index::DocumentSummary`]; no se incluye aquí para
//! mantener el crate sin dependencias nativas.

pub mod chunk;
pub mod embed;
pub mod error;
pub mod index;
pub mod queue;
pub mod tokenizer;

pub use chunk::{chunk_text, Chunk, ChunkConfig};
pub use embed::{cosine_similarity, Embedder, HashingEmbedder};
pub use error::{RagError, Result};
pub use index::{DocumentSummary, IndexConfig, IndexStats, MemoryIndex, SearchHit, UpsertResult};
pub use queue::SpscQueue;
pub use tokenizer::{SimpleTokenizer, Tokenizer};
