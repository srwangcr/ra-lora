//! Chunking determinista por ventanas de palabras con solapamiento.

use serde::{Deserialize, Serialize};

use crate::error::{RagError, Result};

/// Configuración de troceado.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkConfig {
    /// Máximo de palabras por fragmento.
    pub max_words: usize,
    /// Palabras que comparte cada fragmento con el siguiente (< `max_words`).
    pub overlap_words: usize,
}

impl Default for ChunkConfig {
    fn default() -> Self {
        Self {
            max_words: 120,
            overlap_words: 24,
        }
    }
}

impl ChunkConfig {
    pub fn validate(&self) -> Result<()> {
        if self.max_words == 0 {
            return Err(RagError::InvalidConfig(
                "chunking: max_words debe ser > 0".into(),
            ));
        }
        if self.overlap_words >= self.max_words {
            return Err(RagError::InvalidConfig(format!(
                "chunking: overlap_words ({}) debe ser < max_words ({})",
                self.overlap_words, self.max_words
            )));
        }
        Ok(())
    }

    /// Número de palabras que avanza la ventana entre fragmentos.
    pub fn stride(&self) -> usize {
        self.max_words - self.overlap_words
    }
}

/// Fragmento de documento.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Chunk {
    /// Índice 0-based dentro del documento.
    pub index: usize,
    /// Texto del fragmento (palabras separadas por un espacio).
    pub text: String,
    /// Posición de la primera palabra (inclusive) en el documento.
    pub start_word: usize,
    /// Posición de la última palabra (exclusiva) en el documento.
    pub end_word: usize,
}

/// Divide `text` en fragmentos deterministas de como mucho `max_words`
/// palabras, con `overlap_words` de solapamiento.
///
/// Las "palabras" son las separadas por espacios en blanco; el texto del
/// fragmento se reconstruye uniendo esas palabras con un único espacio.
/// Un texto vacío o sólo con espacios produce `vec![]`.
pub fn chunk_text(text: &str, cfg: &ChunkConfig) -> Result<Vec<Chunk>> {
    cfg.validate()?;
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.is_empty() {
        return Ok(Vec::new());
    }
    let stride = cfg.stride();
    let mut chunks = Vec::new();
    let mut start = 0usize;
    let mut index = 0usize;
    loop {
        let end = (start + cfg.max_words).min(words.len());
        let chunk = Chunk {
            index,
            text: words[start..end].join(" "),
            start_word: start,
            end_word: end,
        };
        chunks.push(chunk);
        index += 1;
        if end == words.len() {
            break;
        }
        start += stride;
    }
    Ok(chunks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_windows_with_overlap() {
        let text = (0..10)
            .map(|i| format!("w{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let cfg = ChunkConfig {
            max_words: 4,
            overlap_words: 1,
        };
        let chunks = chunk_text(&text, &cfg).unwrap();
        let spans: Vec<_> = chunks
            .iter()
            .map(|c| (c.index, c.start_word, c.end_word, c.text.as_str()))
            .collect();
        assert_eq!(
            spans,
            vec![
                (0, 0, 4, "w0 w1 w2 w3"),
                (1, 3, 7, "w3 w4 w5 w6"),
                (2, 6, 10, "w6 w7 w8 w9"),
            ]
        );
        // Repetible byte a byte.
        assert_eq!(chunks, chunk_text(&text, &cfg).unwrap());
    }

    #[test]
    fn short_and_empty_texts() {
        let cfg = ChunkConfig::default();
        assert!(chunk_text("   \n\t ", &cfg).unwrap().is_empty());
        let one = chunk_text("hola   mundo", &cfg).unwrap();
        assert_eq!(one.len(), 1);
        assert_eq!(one[0].text, "hola mundo");
        assert_eq!((one[0].start_word, one[0].end_word), (0, 2));
    }

    #[test]
    fn rejects_invalid_config() {
        let bad = ChunkConfig {
            max_words: 2,
            overlap_words: 2,
        };
        assert!(bad.validate().is_err());
        assert!(ChunkConfig {
            max_words: 0,
            overlap_words: 0
        }
        .validate()
        .is_err());
    }
}
