//! Datos, vocabulario, batches y productor CPU para `ra-lora train`/`infer`.
//!
//! El vocabulario es a nivel de palabra usando [`SimpleTokenizer`] (mismo
//! tokenizador que el índice RAG): tres tokens especiales fijos
//! (`<pad>=0`, `<unk>=1`, `<eos>=2`) más las palabras más frecuentes del
//! corpus hasta `vocab_size`. Se guarda en `extra.vocab` del checkpoint para
//! que `infer` reconstruya exactamente la misma codificación.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use ra_lora_engine::reference_transformer::IGNORE_TARGET;
use ra_lora_rag::{MemoryIndex, SimpleTokenizer, SpscQueue, Tokenizer};
use serde_json::{json, Value};

pub const PAD_ID: u32 = 0;
pub const UNK_ID: u32 = 1;
pub const EOS_ID: u32 = 2;
pub const SPECIAL_TOKENS: [&str; 3] = ["<pad>", "<unk>", "<eos>"];

/// Vocabulario palabra → id. El índice del vector es el id.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Vocab {
    tokens: Vec<String>,
    index: HashMap<String, u32>,
}

impl Vocab {
    pub fn from_tokens(tokens: Vec<String>) -> Result<Self> {
        if tokens.len() < SPECIAL_TOKENS.len() {
            bail!("vocabulario con menos de 3 tokens especiales");
        }
        let mut index = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            if index.insert(t.clone(), i as u32).is_some() {
                bail!("token duplicado en vocabulario: '{t}'");
            }
        }
        Ok(Self { tokens, index })
    }

    /// Construye el vocabulario a partir del texto: especiales fijos + las
    /// `max_vocab - 3` palabras más frecuentes (desempate lexicográfico).
    pub fn build_from_text(text: &str, max_vocab: usize) -> Result<Self> {
        if max_vocab < SPECIAL_TOKENS.len() + 1 {
            bail!(
                "vocab_size={max_vocab} demasiado pequeño: se necesitan al menos {} tokens",
                SPECIAL_TOKENS.len() + 1
            );
        }
        let tokenizer = SimpleTokenizer::default();
        let mut counts: HashMap<String, u64> = HashMap::new();
        for t in tokenizer.tokenize(text) {
            if SPECIAL_TOKENS.contains(&t.as_str()) {
                continue;
            }
            *counts.entry(t).or_default() += 1;
        }
        let mut items: Vec<(String, u64)> = counts.into_iter().collect();
        items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut tokens: Vec<String> = SPECIAL_TOKENS.iter().map(|s| s.to_string()).collect();
        tokens.extend(
            items
                .into_iter()
                .take(max_vocab - SPECIAL_TOKENS.len())
                .map(|(t, _)| t),
        );
        Self::from_tokens(tokens)
    }

    #[allow(dead_code)]
    pub fn tokens(&self) -> &[String] {
        &self.tokens
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn id_of(&self, token: &str) -> u32 {
        *self.index.get(token).unwrap_or(&UNK_ID)
    }

    pub fn token_of(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }

    /// Tokeniza con `SimpleTokenizer` y mapea a ids (`<unk>` si falta).
    pub fn encode_text(&self, text: &str) -> Vec<u32> {
        let tokenizer = SimpleTokenizer::default();
        tokenizer
            .tokenize(text)
            .into_iter()
            .map(|t| self.id_of(&t))
            .collect()
    }

    /// Decodifica ids a texto separado por espacios; omite especiales.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut out = Vec::new();
        for &id in ids {
            match id {
                PAD_ID | UNK_ID | EOS_ID => continue,
                _ => {
                    if let Some(t) = self.token_of(id) {
                        out.push(t);
                    }
                }
            }
        }
        out.join(" ")
    }

    pub fn to_extra(&self) -> Value {
        json!({ "vocab": self.tokens })
    }

    pub fn from_extra(extra: &Value) -> Option<Self> {
        let arr = extra.get("vocab")?.as_array()?;
        let tokens: Vec<String> = arr
            .iter()
            .map(|v| v.as_str().map(|s| s.to_string()))
            .collect::<Option<Vec<_>>>()?;
        Self::from_tokens(tokens).ok()
    }
}

/// Lee un archivo de texto UTF-8.
pub fn read_text_file(path: &Path) -> Result<String> {
    fs::read_to_string(path).with_context(|| format!("no se pudo leer '{}'", path.display()))
}

/// Tokeniza el dataset reutilizando un vocabulario existente (p. ej. el
/// cargado de `extra.vocab` de un checkpoint base). Las palabras fuera del
/// vocabulario se mapean a `<unk>` y se añade `<eos>` al final de cada línea no
/// vacía, igual que en [`build_dataset`].
pub fn encode_dataset_with_vocab(path: &Path, vocab: &Vocab) -> Result<Vec<u32>> {
    let raw = read_text_file(path)?;
    let tokenizer = SimpleTokenizer::default();
    let mut ids = Vec::new();
    for line in raw.lines() {
        let toks = tokenizer.tokenize(line);
        if toks.is_empty() {
            continue;
        }
        for t in toks {
            ids.push(vocab.id_of(&t));
        }
        ids.push(EOS_ID);
    }
    if ids.is_empty() {
        bail!("el dataset '{}' no contiene tokens", path.display());
    }
    Ok(ids)
}

/// Construye vocabulario + flujo de ids del dataset. Añade `<eos>` al final de
/// cada línea no vacía para que el modelo aprenda separación de documentos.
pub fn build_dataset(path: &Path, max_vocab: usize) -> Result<(Vocab, Vec<u32>)> {
    let raw = read_text_file(path)?;
    let vocab = Vocab::build_from_text(&raw, max_vocab)?;
    let ids = encode_dataset_with_vocab(path, &vocab)?;
    Ok((vocab, ids))
}

/// Como [`build_dataset`], pero reutiliza un vocabulario ya conocido (por
/// ejemplo el de un checkpoint base) en vez de construir uno nuevo.
pub fn build_dataset_with_vocab(path: &Path, vocab: Vocab) -> Result<(Vocab, Vec<u32>)> {
    let ids = encode_dataset_with_vocab(path, &vocab)?;
    Ok((vocab, ids))
}

/// Un lote de entrenamiento (ya en CPU, listo para `write_input_ids`/`targets`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Batch {
    pub input: Vec<u32>,
    pub target: Vec<u32>,
}

/// Número de ventanas no solapadas por época (al menos 1).
pub fn steps_per_epoch(num_tokens: usize, seq_len: usize) -> usize {
    if num_tokens < 2 {
        1
    } else {
        (num_tokens - 1).div_ceil(seq_len)
    }
}

/// Número total de pasos: `steps > 0` manda sobre `epochs`.
pub fn total_steps(
    epochs: usize,
    steps: usize,
    num_tokens: usize,
    seq_len: usize,
) -> Result<u64> {
    if seq_len == 0 {
        bail!("seq_len debe ser > 0");
    }
    let total = if steps > 0 {
        steps as u64
    } else {
        if epochs == 0 {
            bail!("--epochs debe ser >= 1 (o usar --steps N > 0)");
        }
        (epochs as u64)
            .checked_mul(steps_per_epoch(num_tokens, seq_len) as u64)
            .ok_or_else(|| anyhow!("--epochs desborda el número de pasos"))?
    };
    if total == 0 {
        bail!("el número total de pasos es 0");
    }
    Ok(total)
}

/// Causal LM: `input[i] = ids[pos + i]`, `target[i] = ids[pos + i + 1]`.
/// Fuera de rango: `input = <pad>`, `target = IGNORE_TARGET` (`u32::MAX`).
pub fn make_batch(ids: &[u32], seq_len: usize, pos: usize) -> Batch {
    let mut input = vec![PAD_ID; seq_len];
    let mut target = vec![IGNORE_TARGET; seq_len];
    for i in 0..seq_len {
        if let Some(&tok) = ids.get(pos + i) {
            input[i] = tok;
        }
        if let Some(&tok) = ids.get(pos + i + 1) {
            target[i] = tok;
        }
    }
    Batch { input, target }
}

/// Arranca el productor CPU de batches: recorre las épocas generando ventanas
/// y las empuja a la cola SPSC lock-free. Marca `done` al terminar.
pub fn spawn_producer(
    ids: Arc<Vec<u32>>,
    seq_len: usize,
    total_steps: u64,
    queue: Arc<SpscQueue<Batch>>,
    done: Arc<AtomicBool>,
    cancel: Arc<AtomicBool>,
) -> Result<std::thread::JoinHandle<()>> {
    let per_epoch = steps_per_epoch(ids.len(), seq_len) as u64;
    let handle = std::thread::Builder::new()
        .name("ra-lora-data".into())
        .spawn(move || {
            for step in 0..total_steps {
                if cancel.load(Ordering::Acquire) {
                    break;
                }
                let idx = (step % per_epoch) as usize;
                let pos = idx.saturating_mul(seq_len);
                let mut batch = make_batch(&ids, seq_len, pos);
                loop {
                    match queue.try_push(batch) {
                        Ok(()) => break,
                        Err(returned) => {
                            batch = returned;
                            if cancel.load(Ordering::Acquire) {
                                done.store(true, Ordering::Release);
                                return;
                            }
                            std::thread::yield_now();
                        }
                    }
                }
            }
            done.store(true, Ordering::Release);
        })
        .context("no se pudo crear el hilo productor de datos")?;
    Ok(handle)
}

/// Consume el siguiente batch de la cola (espera activa breve / yield).
pub fn next_batch(queue: &SpscQueue<Batch>, done: &AtomicBool) -> Result<Batch> {
    let mut spins = 0u32;
    loop {
        if let Some(b) = queue.try_pop() {
            return Ok(b);
        }
        if done.load(Ordering::Acquire) {
            if let Some(b) = queue.try_pop() {
                return Ok(b);
            }
            bail!("el productor de datos terminó antes de completar los pasos");
        }
        spins = spins.wrapping_add(1);
        if spins % 64 == 0 {
            std::thread::yield_now();
        } else {
            std::hint::spin_loop();
        }
    }
}

// ---------------------------------------------------------------------------
// RAG: carga de documentos y contexto
// ---------------------------------------------------------------------------

fn collect_doc_files(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    if path.is_dir() {
        let mut files = Vec::new();
        for entry in fs::read_dir(path)
            .with_context(|| format!("no se pudo leer el directorio '{}'", path.display()))?
        {
            let entry = entry?;
            let p = entry.path();
            if p.is_file() {
                files.push(p);
            }
        }
        files.sort();
        return Ok(files);
    }
    bail!("--rag-docs: '{}' no existe", path.display());
}

/// Carga documentos de texto desde `--rag-docs`: un archivo = un documento, o
/// un directorio = un documento por archivo (orden estable). Devuelve cuántos
/// documentos no vacíos se indexaron.
pub fn load_rag_docs(path: &Path, index: &mut MemoryIndex) -> Result<usize> {
    let files = collect_doc_files(path)?;
    let mut used: HashSet<String> = HashSet::new();
    let mut loaded = 0usize;
    for file in files {
        let text = match fs::read_to_string(&file) {
            Ok(t) => t,
            Err(_) => continue, // ignora binarios/no UTF-8 en un directorio
        };
        if text.trim().is_empty() {
            continue;
        }
        let stem = file
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("doc")
            .trim()
            .to_string();
        let base = if stem.is_empty() {
            "doc".to_string()
        } else {
            stem
        };
        let mut id = base.clone();
        let mut n = 1usize;
        while !used.insert(id.clone()) {
            id = format!("{base}-{n}");
            n += 1;
        }
        let title = file
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(&id)
            .to_string();
        index
            .upsert_document(&id, Some(title), &text)
            .map_err(|e| anyhow!("RAG upsert '{}': {e}", file.display()))?;
        loaded += 1;
    }
    Ok(loaded)
}

/// Recupera los `top_k` fragmentos más relevantes y los concatena como
/// contexto (truncado a `max_chars` caracteres en frontera Unicode).
pub fn rag_context(index: &MemoryIndex, query: &str, top_k: usize, max_chars: usize) -> String {
    let hits = index.search(query, top_k);
    let mut out = String::new();
    for hit in hits {
        let text = hit.text.trim();
        if text.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(text);
        if out.chars().count() >= max_chars {
            break;
        }
    }
    if out.chars().count() > max_chars {
        out = out.chars().take(max_chars).collect();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use ra_lora_engine::rng::Rng;

    #[test]
    fn vocab_specials_roundtrip_and_cap() {
        let text = "hola mundo mundo gpu vulkan lora gpu mundo";
        let v = Vocab::build_from_text(text, 6).unwrap();
        assert_eq!(v.len(), 6);
        assert_eq!(&v.tokens()[..3], &["<pad>", "<unk>", "<eos>"]);
        // "mundo" (3) y "gpu" (2) son las más frecuentes.
        assert_eq!(v.id_of("mundo"), 3);
        assert_eq!(v.id_of("gpu"), 4);
        assert_eq!(v.id_of("desconocido"), UNK_ID);
        let ids = v.encode_text("Hola, GPU y mundo.");
        assert_eq!(ids[0], v.id_of("hola"));
        assert_eq!(ids[1], 4);
        assert_eq!(ids[2], UNK_ID);
        assert_eq!(ids[3], 3);
        assert_eq!(v.decode(&[PAD_ID, 3, UNK_ID, 4, EOS_ID]), "mundo gpu");
        let json = v.to_extra();
        assert_eq!(Vocab::from_extra(&json).unwrap(), v);
        assert!(Vocab::build_from_text(text, 3).is_err());
    }

    #[test]
    fn encode_dataset_reuses_vocab_and_maps_unknown_to_unk() {
        let dir = std::env::temp_dir().join(format!(
            "ra_lora_cli_vocab_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("data.txt");
        fs::write(&path, "mundo nuevo gpu\n\nmundo\n").unwrap();
        let vocab = Vocab::from_tokens(vec![
            "<pad>".into(),
            "<unk>".into(),
            "<eos>".into(),
            "mundo".into(),
        ])
        .unwrap();
        let (reused, ids) = build_dataset_with_vocab(&path, vocab.clone()).unwrap();
        assert_eq!(reused, vocab);
        let mundo = vocab.id_of("mundo");
        assert_ne!(mundo, UNK_ID);
        assert_eq!(ids, vec![mundo, UNK_ID, UNK_ID, EOS_ID, mundo, EOS_ID]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn batches_shift_targets_and_ignore_padding() {
        let ids = vec![10u32, 11, 12, 13, 14];
        assert_eq!(steps_per_epoch(ids.len(), 4), 1);
        let b = make_batch(&ids, 4, 0);
        assert_eq!(b.input, vec![10, 11, 12, 13]);
        assert_eq!(b.target, vec![11, 12, 13, 14]);
        let b2 = make_batch(&ids, 4, 4);
        assert_eq!(b2.input, vec![14, PAD_ID, PAD_ID, PAD_ID]);
        assert_eq!(b2.target, vec![IGNORE_TARGET; 4]);
        // Ventana final mixta: sólo las posiciones reales tienen target; el
        // relleno queda en IGNORE_TARGET (nunca PAD_ID).
        let b3 = make_batch(&ids, 4, 2);
        assert_eq!(b3.input, vec![12, 13, 14, PAD_ID]);
        assert_eq!(b3.target, vec![13, 14, IGNORE_TARGET, IGNORE_TARGET]);
        assert!(b3.target.iter().all(|&t| t != PAD_ID));
        assert_eq!(steps_per_epoch(ids.len(), 2), 2);
        assert_eq!(steps_per_epoch(1, 4), 1);
        assert_eq!(total_steps(2, 0, ids.len(), 2).unwrap(), 4);
        assert_eq!(total_steps(99, 5, ids.len(), 2).unwrap(), 5);
        assert!(total_steps(0, 0, ids.len(), 2).is_err());
    }

    #[test]
    fn producer_streams_all_steps_in_order() {
        let ids: Arc<Vec<u32>> = Arc::new((0..40u32).collect());
        let seq_len = 8usize;
        let total = 6u64;
        let queue = Arc::new(SpscQueue::<Batch>::new(4));
        let done = Arc::new(AtomicBool::new(false));
        let cancel = Arc::new(AtomicBool::new(false));
        let handle = spawn_producer(
            ids.clone(),
            seq_len,
            total,
            queue.clone(),
            done.clone(),
            cancel.clone(),
        )
        .unwrap();
        let per_epoch = steps_per_epoch(ids.len(), seq_len) as u64;
        for step in 0..total {
            let b = next_batch(&queue, &done).unwrap();
            let pos = ((step % per_epoch) as usize) * seq_len;
            assert_eq!(b, make_batch(&ids, seq_len, pos));
        }
        assert!(next_batch(&queue, &done).is_err());
        handle.join().unwrap();
    }

    #[test]
    fn rag_docs_loading_and_context() {
        let dir = std::env::temp_dir().join(format!(
            "ra_lora_cli_rag_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("gpu.txt"),
            "RA-LoRA entrena adaptadores LoRA sobre Vulkan y WGSL en GPUs legacy.",
        )
        .unwrap();
        fs::write(
            dir.join("receta.txt"),
            "Receta de tortilla de patatas con huevo y cebolla.",
        )
        .unwrap();
        fs::write(dir.join("vacio.txt"), "   \n").unwrap();

        let mut index = MemoryIndex::with_default_config();
        let n = load_rag_docs(&dir, &mut index).unwrap();
        assert_eq!(n, 2);
        assert_eq!(index.len(), 2);
        let ctx = rag_context(&index, "lora vulkan gpu", 1, 200);
        assert!(ctx.contains("LoRA"), "ctx={ctx}");
        assert!(!ctx.contains("tortilla"));
        let truncated = rag_context(&index, "lora vulkan gpu", 1, 10);
        assert_eq!(truncated.chars().count(), 10);

        // Archivo único.
        let mut index2 = MemoryIndex::with_default_config();
        assert_eq!(load_rag_docs(&dir.join("gpu.txt"), &mut index2).unwrap(), 1);
        assert_eq!(index2.document("gpu").unwrap().title.as_deref(), Some("gpu.txt"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn next_batch_fails_cleanly_when_done_and_empty() {
        let q = SpscQueue::<Batch>::new(2);
        let done = AtomicBool::new(true);
        assert!(next_batch(&q, &done).is_err());
        let _ = Rng::new(1);
    }
}
