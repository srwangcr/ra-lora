//! Embeddings dispersos por hashing (feature hashing) para búsqueda por coseno
//! sin descargar modelos externos ni depender de red.
//!
//! El trait [`Embedder`] queda abierto para enchufar embeddings densos reales
//! (p. ej. un encoder ONNX/GGML en CPU) sin tocar el índice.

use crate::tokenizer::{SimpleTokenizer, Tokenizer};

/// Trait enchufable de embeddings de texto.
pub trait Embedder: Send + Sync {
    /// Dimensión del vector devuelto (siempre `Self::dim()`).
    fn dim(&self) -> usize;
    /// Vector de embedding del texto.
    fn embed(&self, text: &str) -> Vec<f32>;
}

/// Embedding por hashing con signo y normalización L2:
///
/// Cada token se proyecta con FNV-1a a un bucket `[0, dim)`; el bit alto del
/// hash decide el signo (+1 / −1). El vector resultante se normaliza a norma
/// L2 = 1 (o queda a cero si el texto no produce tokens).
#[derive(Debug, Clone)]
pub struct HashingEmbedder {
    dim: usize,
    tokenizer: SimpleTokenizer,
}

impl HashingEmbedder {
    pub fn new(dim: usize) -> Self {
        Self {
            dim: dim.max(1),
            tokenizer: SimpleTokenizer::default(),
        }
    }

    pub fn with_tokenizer(dim: usize, tokenizer: SimpleTokenizer) -> Self {
        Self {
            dim: dim.max(1),
            tokenizer,
        }
    }

    pub fn embed_tokens(&self, tokens: &[String]) -> Vec<f32> {
        let mut v = vec![0.0f32; self.dim];
        // Frecuencia de términos con saturación logarítmica: 1 + ln(tf).
        let mut counts: std::collections::HashMap<&str, u32> = std::collections::HashMap::new();
        for t in tokens {
            *counts.entry(t.as_str()).or_insert(0) += 1;
        }
        for (token, count) in counts {
            let h = fnv1a64(token.as_bytes());
            let bucket = (h % self.dim as u64) as usize;
            let sign = if (h >> 63) & 1 == 0 { 1.0f32 } else { -1.0f32 };
            let weight = 1.0 + (count as f32).ln();
            v[bucket] += sign * weight;
        }
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for x in &mut v {
                *x /= norm;
            }
        }
        v
    }
}

impl Default for HashingEmbedder {
    fn default() -> Self {
        Self::new(256)
    }
}

impl Embedder for HashingEmbedder {
    fn dim(&self) -> usize {
        self.dim
    }

    fn embed(&self, text: &str) -> Vec<f32> {
        let tokens = self.tokenizer.tokenize(text);
        self.embed_tokens(&tokens)
    }
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

/// Similitud coseno entre dos vectores (0 si alguno es nulo o de dimensión 0).
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom > 0.0 {
        dot / denom
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedding_is_deterministic_and_l2_normalized() {
        let e = HashingEmbedder::new(64);
        let v1 = e.embed("el gato duerme sobre la GPU");
        let v2 = e.embed("el gato duerme sobre la GPU");
        assert_eq!(v1, v2);
        assert_eq!(v1.len(), 64);
        let norm = v1.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
        // Texto sin tokens → vector nulo.
        let zero = e.embed("... !!!");
        assert!(zero.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn similar_texts_have_higher_cosine_than_unrelated() {
        let e = HashingEmbedder::new(256);
        let q = e.embed("entrenamiento lora en gpu vulkan");
        let close = e.embed("entrenamiento lora sobre gpu vulkan legacy");
        let far = e.embed("receta de tortilla de patatas con cebolla");
        let c_close = cosine_similarity(&q, &close);
        let c_far = cosine_similarity(&q, &far);
        assert!(c_close > c_far, "cerca={c_close} lejos={c_far}");
        assert!(c_close > 0.0);
    }

    #[test]
    fn cosine_handles_edge_cases() {
        assert_eq!(cosine_similarity(&[], &[]), 0.0);
        assert_eq!(cosine_similarity(&[1.0, 0.0], &[1.0]), 0.0);
        assert_eq!(cosine_similarity(&[0.0, 0.0], &[1.0, 0.0]), 0.0);
        assert!((cosine_similarity(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-6);
    }
}
