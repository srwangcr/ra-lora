//! Índice vectorial en memoria con búsqueda híbrida BM25 + coseno.
//!
//! * **BM25** (Okapi, `k1 = 1.2`, `b = 0.75`) sobre los tokens de cada
//!   fragmento (`chunk`).
//! * **Coseno** entre el embedding por hashing de la consulta y el del
//!   fragmento.
//! * **Fusión lineal**: `score = alpha · bm25_norm + (1 − alpha) · coseno`,
//!   con `bm25_norm = bm25 / max(bm25)` en `[0, 1]` y `coseno` recortado a
//!   `[0, 1]`. `alpha = 1` ⇒ sólo léxica; `alpha = 0` ⇒ sólo vectorial.
//!
//! El índice es 100 % CPU, determinista y sin dependencias externas. La
//! persistencia en SQLite (y la ingesta asíncrona desde el motor) se deja como
//! extensión: este tipo es la implementación en memoria de referencia.

use std::collections::{BTreeMap, HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::chunk::{chunk_text, ChunkConfig};
use crate::embed::{cosine_similarity, Embedder, HashingEmbedder};
use crate::error::{RagError, Result};
use crate::tokenizer::{SimpleTokenizer, Tokenizer};

/// Configuración del índice híbrido.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IndexConfig {
    pub chunk: ChunkConfig,
    /// Parámetro `k1` de BM25 (saturación de tf).
    pub k1: f32,
    /// Parámetro `b` de BM25 (normalización por longitud).
    pub b: f32,
    /// Peso de BM25 en la fusión; `1 - alpha` es el peso del coseno.
    pub alpha: f32,
    /// Dimensión del embedding por hashing.
    pub embed_dim: usize,
}

impl Default for IndexConfig {
    fn default() -> Self {
        Self {
            chunk: ChunkConfig::default(),
            k1: 1.2,
            b: 0.75,
            alpha: 0.5,
            embed_dim: 256,
        }
    }
}

impl IndexConfig {
    pub fn validate(&self) -> Result<()> {
        self.chunk.validate()?;
        if !self.k1.is_finite() || self.k1 < 0.0 {
            return Err(RagError::InvalidConfig(format!(
                "k1 debe ser finito y >= 0 (recibido {})",
                self.k1
            )));
        }
        if !self.b.is_finite() || !(0.0..=1.0).contains(&self.b) {
            return Err(RagError::InvalidConfig(format!(
                "b debe estar en [0, 1] (recibido {})",
                self.b
            )));
        }
        if !self.alpha.is_finite() || !(0.0..=1.0).contains(&self.alpha) {
            return Err(RagError::InvalidConfig(format!(
                "alpha debe estar en [0, 1] (recibido {})",
                self.alpha
            )));
        }
        if self.embed_dim == 0 {
            return Err(RagError::InvalidConfig("embed_dim debe ser > 0".into()));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct StoredChunk {
    text: String,
    tf: HashMap<String, u32>,
    len: usize,
    emb: Vec<f32>,
}

#[derive(Debug, Clone)]
struct StoredDoc {
    title: Option<String>,
    text: String,
    chunks: Vec<StoredChunk>,
}

/// Resumen de un documento indexado.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DocumentSummary {
    pub id: String,
    pub title: Option<String>,
    pub chars: usize,
    pub words: usize,
    pub chunks: usize,
}

/// Resultado de un `upsert_document`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpsertResult {
    pub id: String,
    pub title: Option<String>,
    pub chars: usize,
    pub words: usize,
    pub chunks: usize,
    /// `true` si ya existía un documento con ese id y fue reemplazado.
    pub replaced: bool,
}

/// Estadísticas globales del índice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexStats {
    pub documents: usize,
    pub chunks: usize,
    pub vocabulary: usize,
    pub total_words: usize,
}

/// Resultado de una búsqueda híbrida.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchHit {
    pub doc_id: String,
    pub title: Option<String>,
    pub chunk_index: usize,
    /// Puntuación fusionada (ranking principal).
    pub score: f32,
    /// BM25 crudo (sin normalizar).
    pub bm25: f32,
    /// BM25 normalizado por el máximo de la consulta, en `[0, 1]`.
    pub bm25_norm: f32,
    /// Similitud coseno (recortada a `[0, 1]` en `score`).
    pub cosine: f32,
    pub text: String,
}

/// Índice híbrido en memoria.
pub struct MemoryIndex {
    cfg: IndexConfig,
    tokenizer: SimpleTokenizer,
    embedder: HashingEmbedder,
    docs: BTreeMap<String, StoredDoc>,
    df: HashMap<String, u32>,
    n_chunks: usize,
    total_words: usize,
}

impl MemoryIndex {
    /// Crea un índice vacío con la configuración dada (validada).
    pub fn new(cfg: IndexConfig) -> Result<Self> {
        cfg.validate()?;
        let tokenizer = SimpleTokenizer::default();
        let embedder = HashingEmbedder::with_tokenizer(cfg.embed_dim, tokenizer.clone());
        Ok(Self {
            cfg,
            tokenizer,
            embedder,
            docs: BTreeMap::new(),
            df: HashMap::new(),
            n_chunks: 0,
            total_words: 0,
        })
    }

    /// Crea un índice vacío con la configuración por defecto.
    pub fn with_default_config() -> Self {
        Self::new(IndexConfig::default()).expect("configuración por defecto válida")
    }

    pub fn config(&self) -> &IndexConfig {
        &self.cfg
    }

    pub fn len(&self) -> usize {
        self.docs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.docs.is_empty()
    }

    pub fn stats(&self) -> IndexStats {
        IndexStats {
            documents: self.docs.len(),
            chunks: self.n_chunks,
            vocabulary: self.df.len(),
            total_words: self.total_words,
        }
    }

    /// Inserta o reemplaza un documento y lo trocea en fragmentos.
    ///
    /// Falla con [`RagError::InvalidDocument`] si `id` está vacío o si `text`
    /// no contiene ninguna palabra.
    pub fn upsert_document(
        &mut self,
        id: &str,
        title: Option<String>,
        text: &str,
    ) -> Result<UpsertResult> {
        let id = id.trim();
        if id.is_empty() {
            return Err(RagError::InvalidDocument(
                "el id del documento no puede estar vacío".into(),
            ));
        }
        if text.split_whitespace().next().is_none() {
            return Err(RagError::InvalidDocument(
                "el texto del documento no puede estar vacío".into(),
            ));
        }

        let replaced = self.remove_document(id);
        let chunks_text = chunk_text(text, &self.cfg.chunk)?;

        let mut stored_chunks = Vec::with_capacity(chunks_text.len());
        let mut words = 0usize;
        for chunk in chunks_text {
            let tokens: Vec<String> = self.tokenizer.tokenize(&chunk.text);
            let mut tf: HashMap<String, u32> = HashMap::new();
            for token in &tokens {
                *tf.entry(token.clone()).or_insert(0) += 1;
            }
            let len = tokens.len();
            words += len;
            for term in tf.keys() {
                *self.df.entry(term.clone()).or_insert(0) += 1;
            }
            let emb = self.embedder.embed_tokens(&tokens);
            self.n_chunks += 1;
            self.total_words += len;
            stored_chunks.push(StoredChunk {
                text: chunk.text,
                tf,
                len,
                emb,
            });
        }

        let summary = UpsertResult {
            id: id.to_string(),
            title: title.clone(),
            chars: text.chars().count(),
            words,
            chunks: stored_chunks.len(),
            replaced,
        };
        self.docs.insert(
            id.to_string(),
            StoredDoc {
                title,
                text: text.to_string(),
                chunks: stored_chunks,
            },
        );
        Ok(summary)
    }

    /// Elimina un documento y devuelve `true` si existía.
    pub fn remove_document(&mut self, id: &str) -> bool {
        let Some(doc) = self.docs.remove(id) else {
            return false;
        };
        for chunk in &doc.chunks {
            self.n_chunks = self.n_chunks.saturating_sub(1);
            self.total_words = self.total_words.saturating_sub(chunk.len);
            for term in chunk.tf.keys() {
                let mut drop_term = false;
                if let Some(count) = self.df.get_mut(term) {
                    *count = count.saturating_sub(1);
                    drop_term = *count == 0;
                }
                if drop_term {
                    self.df.remove(term);
                }
            }
        }
        true
    }

    /// Lista los documentos en orden determinista (por id).
    pub fn documents(&self) -> Vec<DocumentSummary> {
        self.docs
            .iter()
            .map(|(id, doc)| DocumentSummary {
                id: id.clone(),
                title: doc.title.clone(),
                chars: doc.text.chars().count(),
                words: doc.chunks.iter().map(|c| c.len).sum(),
                chunks: doc.chunks.len(),
            })
            .collect()
    }

    /// Resumen de un documento concreto.
    pub fn document(&self, id: &str) -> Option<DocumentSummary> {
        self.docs.get(id).map(|doc| DocumentSummary {
            id: id.to_string(),
            title: doc.title.clone(),
            chars: doc.text.chars().count(),
            words: doc.chunks.iter().map(|c| c.len).sum(),
            chunks: doc.chunks.len(),
        })
    }

    /// Búsqueda híbrida BM25 + coseno. Devuelve como mucho `top_k` resultados
    /// ordenados por `score` descendente (desempate determinista por `doc_id` y
    /// `chunk_index`).
    ///
    /// Si `query` no produce tokens o el índice está vacío devuelve `vec![]`.
    pub fn search(&self, query: &str, top_k: usize) -> Vec<SearchHit> {
        if top_k == 0 || self.n_chunks == 0 {
            return Vec::new();
        }
        let q_tokens = self.tokenizer.tokenize(query);
        if q_tokens.is_empty() {
            return Vec::new();
        }
        // Términos únicos de la consulta (cada uno pondera una vez).
        let mut seen = HashSet::new();
        let mut query_terms: Vec<&str> = Vec::new();
        for t in &q_tokens {
            if seen.insert(t.as_str()) {
                query_terms.push(t.as_str());
            }
        }

        let n = self.n_chunks as f32;
        let avgdl = if self.n_chunks > 0 {
            (self.total_words as f32 / n).max(1.0)
        } else {
            1.0
        };
        let k1 = self.cfg.k1;
        let b = self.cfg.b;
        let q_emb = self.embedder.embed(query);

        struct Cand<'a> {
            doc_id: &'a str,
            title: Option<&'a str>,
            chunk_index: usize,
            bm25: f32,
            cosine: f32,
            text: &'a str,
        }

        let mut cands: Vec<Cand<'_>> = Vec::with_capacity(self.n_chunks);
        let mut max_bm25 = 0.0f32;

        for (doc_id, doc) in &self.docs {
            for (chunk_index, chunk) in doc.chunks.iter().enumerate() {
                let mut bm25 = 0.0f32;
                if self.cfg.alpha > 0.0 {
                    let dl = chunk.len as f32;
                    for term in &query_terms {
                        let tf = chunk.tf.get(*term).copied().unwrap_or(0) as f32;
                        if tf == 0.0 {
                            continue;
                        }
                        let df = self.df.get(*term).copied().unwrap_or(0) as f32;
                        let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
                        let denom = tf + k1 * (1.0 - b + b * dl / avgdl);
                        bm25 += idf * tf * (k1 + 1.0) / denom;
                    }
                }
                max_bm25 = max_bm25.max(bm25);
                let cosine = if self.cfg.alpha < 1.0 {
                    cosine_similarity(&q_emb, &chunk.emb)
                } else {
                    0.0
                };
                cands.push(Cand {
                    doc_id: doc_id.as_str(),
                    title: doc.title.as_deref(),
                    chunk_index,
                    bm25,
                    cosine,
                    text: chunk.text.as_str(),
                });
            }
        }

        let alpha = self.cfg.alpha;
        let mut hits: Vec<SearchHit> = cands
            .into_iter()
            .filter_map(|c| {
                let bm25_norm = if max_bm25 > 0.0 {
                    c.bm25 / max_bm25
                } else {
                    0.0
                };
                let cos_pos = c.cosine.max(0.0);
                let score = alpha * bm25_norm + (1.0 - alpha) * cos_pos;
                if score <= 0.0 {
                    return None;
                }
                Some(SearchHit {
                    doc_id: c.doc_id.to_string(),
                    title: c.title.map(|s| s.to_string()),
                    chunk_index: c.chunk_index,
                    score,
                    bm25: c.bm25,
                    bm25_norm,
                    cosine: c.cosine,
                    text: c.text.to_string(),
                })
            })
            .collect();

        hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.doc_id.cmp(&b.doc_id))
                .then_with(|| a.chunk_index.cmp(&b.chunk_index))
        });
        hits.truncate(top_k);
        hits
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_index() -> MemoryIndex {
        let mut idx = MemoryIndex::with_default_config();
        idx.upsert_document(
            "gpu",
            Some("GPU legacy".into()),
            "RA-LoRA entrena adaptadores LoRA sobre Vulkan y WGSL en GPUs legacy con poca VRAM. \
             El forward y el backward se ejecutan con compute shaders.",
        )
        .unwrap();
        idx.upsert_document(
            "rag",
            Some("Memoria RAG".into()),
            "La memoria RAG usa BM25 y búsqueda vectorial por coseno en CPU. \
             El índice guarda documentos troceados en fragmentos deterministas.",
        )
        .unwrap();
        idx.upsert_document(
            "cocina",
            None,
            "Receta de tortilla de patatas con huevo, cebolla y aceite de oliva.",
        )
        .unwrap();
        idx
    }

    #[test]
    fn hybrid_search_ranks_relevant_document_first() {
        let idx = sample_index();
        let hits = idx.search("backward en GPU con shaders", 3);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].doc_id, "gpu");
        // Orden descendente por score.
        for w in hits.windows(2) {
            assert!(w[0].score >= w[1].score);
        }
        // El score fusionado respeta la fórmula con alpha = 0.5.
        for h in &hits {
            let expected = 0.5 * h.bm25_norm + 0.5 * h.cosine.max(0.0);
            assert!((h.score - expected).abs() < 1e-5);
        }
    }

    #[test]
    fn lexical_and_vectorial_modes_are_available() {
        let mut cfg = IndexConfig::default();
        cfg.alpha = 1.0; // sólo BM25
        let mut lex = MemoryIndex::new(cfg).unwrap();
        lex.upsert_document("a", None, "vulkan wgsl gpu shader")
            .unwrap();
        lex.upsert_document("b", None, "bootstrap lora training gpu rank")
            .unwrap();
        let hits = lex.search("wgsl vulkan", 5);
        assert_eq!(hits[0].doc_id, "a");
        assert!(hits.iter().all(|h| h.cosine == 0.0));
        assert!((hits[0].bm25_norm - 1.0).abs() < 1e-6);

        let mut cfg = IndexConfig::default();
        cfg.alpha = 0.0; // sólo coseno
        let mut vec_idx = MemoryIndex::new(cfg).unwrap();
        vec_idx
            .upsert_document("a", None, "vulkan wgsl gpu shader")
            .unwrap();
        vec_idx
            .upsert_document("b", None, "receta de tortilla de patatas")
            .unwrap();
        let hits = vec_idx.search("gpu vulkan", 5);
        assert_eq!(hits[0].doc_id, "a");
        assert!(hits.iter().all(|h| h.bm25 == 0.0));
    }

    #[test]
    fn upsert_replaces_and_remove_updates_stats() {
        let mut idx = sample_index();
        let before = idx.stats();
        assert_eq!(before.documents, 3);
        assert!(before.chunks >= 3);

        let up = idx
            .upsert_document("cocina", None, "Tortilla francesa sin cebolla.")
            .unwrap();
        assert!(up.replaced);
        assert_eq!(idx.stats().documents, 3);
        assert_eq!(idx.document("cocina").unwrap().words, 4);
        assert!(idx
            .search("patatas", 5)
            .iter()
            .all(|h| h.doc_id != "cocina"));
        assert_eq!(idx.search("francesa", 5)[0].doc_id, "cocina");

        assert!(idx.remove_document("cocina"));
        assert!(!idx.remove_document("cocina"));
        assert_eq!(idx.stats().documents, 2);
        assert!(idx.document("cocina").is_none());
        assert_eq!(idx.stats().vocabulary, idx.df.len());
        // Eliminar todo deja el índice vacío y consistente.
        assert!(idx.remove_document("gpu"));
        assert!(idx.remove_document("rag"));
        let empty = idx.stats();
        assert_eq!(
            (
                empty.documents,
                empty.chunks,
                empty.vocabulary,
                empty.total_words
            ),
            (0, 0, 0, 0)
        );
        assert!(idx.search("vulkan", 5).is_empty());
    }

    #[test]
    fn search_is_deterministic_and_respects_top_k() {
        let idx = sample_index();
        let a = idx.search("gpu vulkan memoria", 10);
        let b = idx.search("gpu vulkan memoria", 10);
        assert_eq!(a, b);
        assert_eq!(idx.search("gpu vulkan memoria", 1).len(), 1);
        assert!(idx.search("gpu", 0).is_empty());
        assert!(idx.search("!!! ...", 5).is_empty());
    }

    #[test]
    fn chunking_splits_long_documents() {
        let mut cfg = IndexConfig::default();
        cfg.chunk = ChunkConfig {
            max_words: 5,
            overlap_words: 1,
        };
        let mut idx = MemoryIndex::new(cfg).unwrap();
        let text = (0..12)
            .map(|i| format!("palabra{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let up = idx.upsert_document("largo", None, &text).unwrap();
        // Ventanas de 5 con stride 4 sobre 12 palabras: [0,5) [4,9) [8,12).
        // `words` suma los tokens de todos los fragmentos (incluye solapamiento).
        assert_eq!(up.chunks, 3);
        assert_eq!(up.words, 14);
        let hits = idx.search("palabra0", 5);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].doc_id, "largo");
        assert_eq!(hits[0].chunk_index, 0);
        assert!(hits[0].bm25_norm > 0.0);
    }

    #[test]
    fn rejects_invalid_input_and_config() {
        let mut idx = MemoryIndex::with_default_config();
        assert!(idx.upsert_document("", None, "hola mundo").is_err());
        assert!(idx.upsert_document("x", None, "   ").is_err());
        assert!(MemoryIndex::new(IndexConfig {
            embed_dim: 0,
            ..Default::default()
        })
        .is_err());
        assert!(MemoryIndex::new(IndexConfig {
            alpha: 1.5,
            ..Default::default()
        })
        .is_err());
        assert!(MemoryIndex::new(IndexConfig {
            k1: -1.0,
            ..Default::default()
        })
        .is_err());
        assert!(MemoryIndex::new(IndexConfig {
            b: 2.0,
            ..Default::default()
        })
        .is_err());
        // Un documento rechazado no altera el índice.
        assert!(idx.is_empty());
    }
}
