//! Tokenizador minimalista enchufable.
//!
//! El motor de entrenamiento no depende de este crate y el índice RAG no
//! depende del motor: se comunican sólo por datos. Para sustituir este
//! tokenizador por un BPE cargado de `safetensors` (u otro) basta implementar
//! [`Tokenizer`] y pasarlo a [`crate::index::MemoryIndex`] (o construir un
//! `Embedder` propio).

/// Trait enchufable de tokenización.
pub trait Tokenizer: Send + Sync {
    /// Convierte un texto en una secuencia de tokens (términos normalizados).
    /// El orden y la repetición de tokens se conservan.
    fn tokenize(&self, text: &str) -> Vec<String>;
}

/// Tokenizador simple y determinista:
///
/// * opcionalmente pasa a minúsculas,
/// * parte en cualquier carácter no alfanumérico (Unicode),
/// * descarta tokens de longitud inferior a `min_len`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimpleTokenizer {
    lowercase: bool,
    min_len: usize,
}

impl Default for SimpleTokenizer {
    fn default() -> Self {
        Self {
            lowercase: true,
            min_len: 1,
        }
    }
}

impl SimpleTokenizer {
    pub fn new(lowercase: bool, min_len: usize) -> Self {
        Self {
            lowercase,
            min_len: min_len.max(1),
        }
    }

    pub fn lowercase(&self) -> bool {
        self.lowercase
    }

    pub fn min_len(&self) -> usize {
        self.min_len
    }
}

impl Tokenizer for SimpleTokenizer {
    fn tokenize(&self, text: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut current = String::new();
        let flush = |current: &mut String, out: &mut Vec<String>| {
            if !current.is_empty() {
                if current.chars().count() >= self.min_len {
                    out.push(std::mem::take(current));
                } else {
                    current.clear();
                }
            }
        };
        for ch in text.chars() {
            if ch.is_alphanumeric() {
                if self.lowercase {
                    for lc in ch.to_lowercase() {
                        current.push(lc);
                    }
                } else {
                    current.push(ch);
                }
            } else {
                flush(&mut current, &mut out);
            }
        }
        flush(&mut current, &mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_on_punctuation_and_lowercases() {
        let t = SimpleTokenizer::default();
        assert_eq!(
            t.tokenize("Hola, mundo--GPU! 2ª edición"),
            vec!["hola", "mundo", "gpu", "2ª", "edición"]
        );
        assert!(t.tokenize("   ").is_empty());
    }

    #[test]
    fn respects_min_len_and_case_flag() {
        let t = SimpleTokenizer::new(false, 3);
        assert_eq!(t.tokenize("RA LoRA de la GPU"), vec!["LoRA", "GPU"]);
    }
}
