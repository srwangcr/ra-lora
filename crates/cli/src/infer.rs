//! `ra-lora infer`: generación autoregresiva con el `TinyModel` entrenado.
//!
//! Usa KV-cache preasignada: `prefill` procesa la ventana inicial del prompt
//! (hasta `seq_len` tokens) y cada token siguiente se genera con `decode_step`
//! sobre la posición actual. Si la ventana alcanza `seq_len`, se reconstruye el
//! caché con los últimos `seq_len` tokens (ventana deslizante). La generación
//! es greedy con `--temperature 0` (default) o muestreo softmax con temperatura.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use clap::Args;
use ra_lora_engine::checkpoint::{load_checkpoint_inference, read_checkpoint_header};
use ra_lora_engine::memory::VramArena;
use ra_lora_engine::rng::Rng;
use ra_lora_engine::tiny_model::TinyModel;
use ra_lora_engine::{ContextOptions, GpuContext, VramBudget};
use ra_lora_rag::MemoryIndex;

use crate::data::{
    load_rag_docs, rag_context, Vocab, EOS_ID, PAD_ID, UNK_ID,
};

#[derive(Debug, Clone, Args)]
pub struct InferArgs {
    /// Checkpoint guardado por `ra-lora train`
    #[arg(long)]
    pub checkpoint: PathBuf,
    /// Prompt de texto para continuar
    #[arg(long)]
    pub prompt: String,
    /// Número máximo de tokens a generar
    #[arg(long, default_value_t = 32)]
    pub max_tokens: usize,
    /// Archivo o directorio de documentos RAG: recupera contexto y lo antepone al prompt
    #[arg(long)]
    pub rag_docs: Option<PathBuf>,
    /// Temperatura de muestreo (0 = greedy/argmax)
    #[arg(long, default_value_t = 0.0)]
    pub temperature: f32,
    /// Mínimo de tokens a generar antes de aceptar `<eos>` (0 = sin mínimo)
    #[arg(long, default_value_t = 0)]
    pub min_tokens: usize,
    /// Ignorar `<eos>` y generar hasta `--max-tokens`
    #[arg(long, default_value_t = false)]
    pub ignore_eos: bool,
    /// Semilla para el muestreo con temperatura
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Tope duro de VRAM en MiB (por defecto 60% de la VRAM detectada)
    #[arg(long)]
    pub vram_mb: Option<u64>,
    /// Índice de adaptador Vulkan (ver `ra-lora info`)
    #[arg(long)]
    pub adapter: Option<usize>,
    /// Permitir adaptador Vulkan de tipo CPU (p. ej. lavapipe)
    #[arg(long)]
    pub allow_cpu: bool,
}

/// Construye la ventana de entrada de longitud `seq_len` con los últimos
/// `seq_len` tokens (o todos si son menos, rellenando con `<pad>` al final).
/// Devuelve también el índice de la última posición real (cuyos logits se leen).
#[allow(dead_code)]
pub fn make_input_window(tokens: &[u32], seq_len: usize) -> (Vec<u32>, usize) {
    assert!(seq_len > 0);
    if tokens.len() >= seq_len {
        let start = tokens.len() - seq_len;
        (tokens[start..].to_vec(), seq_len - 1)
    } else {
        let mut out = vec![PAD_ID; seq_len];
        out[..tokens.len()].copy_from_slice(tokens);
        (out, tokens.len().saturating_sub(1))
    }
}

/// Elige el siguiente token de una fila de logits. Enmascara `<pad>`, `<unk>` y
/// cualquier id fuera de `vocab_limit`. Si `mask_eos` es true, también enmascara
/// `<eos>`. Con `temperature <= 0` es argmax; con temperatura muestrea
/// `softmax(logits / T)`.
pub fn sample_next_with_options(
    logits: &mut [f32],
    vocab_limit: usize,
    temperature: f32,
    rng: &mut Rng,
    mask_eos: bool,
) -> u32 {
    let limit = vocab_limit.min(logits.len());
    if limit == 0 {
        return PAD_ID;
    }
    for (i, l) in logits.iter_mut().enumerate() {
        if i >= limit
            || i == PAD_ID as usize
            || i == UNK_ID as usize
            || (mask_eos && i == EOS_ID as usize)
            || !l.is_finite()
        {
            *l = f32::NEG_INFINITY;
        }
    }
    if temperature <= 1e-6 {
        let mut best = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &l) in logits.iter().enumerate().take(limit) {
            if l > best_val {
                best_val = l;
                best = i;
            }
        }
        return best as u32;
    }
    let max = logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return PAD_ID;
    }
    let inv_t = 1.0 / temperature;
    let mut sum = 0.0f64;
    let mut probs = vec![0.0f64; limit];
    for i in 0..limit {
        let l = logits[i];
        if l.is_finite() {
            let p = ((l - max) as f64 * inv_t as f64).exp();
            probs[i] = p;
            sum += p;
        }
    }
    if sum <= 0.0 {
        return PAD_ID;
    }
    let r = rng.next_f32() as f64 * sum;
    let mut acc = 0.0f64;
    for (i, p) in probs.iter().enumerate() {
        acc += *p;
        if acc > r {
            return i as u32;
        }
    }
    // Fallback numérico: último token con probabilidad > 0.
    (0..limit)
        .rev()
        .find(|&i| probs[i] > 0.0)
        .unwrap_or(0) as u32
}

/// Elige el siguiente token sin restricciones adicionales sobre `<eos>`.
#[allow(dead_code)]
pub fn sample_next(logits: &mut [f32], vocab_limit: usize, temperature: f32, rng: &mut Rng) -> u32 {
    sample_next_with_options(logits, vocab_limit, temperature, rng, false)
}

struct GenerationResult {
    generated: Vec<u32>,
    text: String,
    forwards: usize,
    prefill_calls: usize,
    prefill_tokens: usize,
    prefill_secs: f64,
    decode_calls: usize,
    decode_tokens: usize,
    decode_secs: f64,
    total_secs: f64,
}

fn ms_per_token(tokens: usize, secs: f64) -> f64 {
    if tokens > 0 {
        secs * 1000.0 / tokens as f64
    } else {
        0.0
    }
}

fn tokens_per_sec(tokens: usize, secs: f64) -> f64 {
    if secs > 0.0 {
        tokens as f64 / secs
    } else {
        0.0
    }
}

#[allow(clippy::too_many_arguments)]
fn run_generation(
    ctx: &GpuContext,
    model: &TinyModel,
    vocab: &Vocab,
    prompt_ids: &[u32],
    max_tokens: usize,
    temperature: f32,
    min_tokens: usize,
    ignore_eos: bool,
    seed: u64,
) -> Result<GenerationResult> {
    let cfg = model.config();
    let seq_len = cfg.seq_len;
    let vocab_size = cfg.vocab_size;
    let vocab_limit = vocab.len().min(vocab_size);
    if vocab_limit == 0 {
        bail!("vocabulario vacío en el checkpoint");
    }
    if prompt_ids.is_empty() {
        bail!("el prompt no produjo ningún token con el vocabulario del checkpoint");
    }
    let mut tokens = prompt_ids.to_vec();
    let mut generated = Vec::new();
    let mut rng = Rng::new(seed);
    let started = Instant::now();

    let mut prefill_calls = 0usize;
    let mut prefill_tokens = 0usize;
    let mut prefill_secs = 0.0f64;
    let mut decode_calls = 0usize;
    let mut decode_tokens = 0usize;
    let mut decode_secs = 0.0f64;

    // Ventana inicial: últimos `seq_len` tokens del prompt (sin padding).
    let initial_start = tokens.len().saturating_sub(seq_len);
    let initial_len = tokens.len() - initial_start;
    let t0 = Instant::now();
    let mut logits = model
        .prefill(ctx, &prompt_ids[initial_start..])
        .map_err(|e| anyhow!("prefill: {e}"))?;
    prefill_secs += t0.elapsed().as_secs_f64();
    prefill_calls += 1;
    prefill_tokens += initial_len;
    let mut cache_len = initial_len;

    for step in 0..max_tokens {
        let mask_eos = ignore_eos || generated.len() < min_tokens;
        let next = sample_next_with_options(&mut logits, vocab_limit, temperature, &mut rng, mask_eos);
        if next == PAD_ID || next == UNK_ID {
            break;
        }
        if next == EOS_ID {
            break;
        }
        generated.push(next);
        tokens.push(next);
        if step + 1 >= max_tokens {
            break;
        }

        if cache_len < seq_len {
            let pos = cache_len;
            let t = Instant::now();
            logits = model
                .decode_step(ctx, next, pos)
                .map_err(|e| anyhow!("decode_step(pos={pos}): {e}"))?;
            decode_secs += t.elapsed().as_secs_f64();
            decode_calls += 1;
            decode_tokens += 1;
            cache_len += 1;
        } else {
            // Ventana llena: reconstruye el caché con los últimos `seq_len`.
            let start = tokens.len() - seq_len;
            let t = Instant::now();
            logits = model
                .prefill(ctx, &tokens[start..])
                .map_err(|e| anyhow!("prefill (ventana deslizante): {e}"))?;
            prefill_secs += t.elapsed().as_secs_f64();
            prefill_calls += 1;
            prefill_tokens += seq_len;
            cache_len = seq_len;
        }
    }
    let total_secs = started.elapsed().as_secs_f64();
    let text = vocab.decode(&generated);
    Ok(GenerationResult {
        generated,
        text,
        forwards: prefill_calls + decode_calls,
        prefill_calls,
        prefill_tokens,
        prefill_secs,
        decode_calls,
        decode_tokens,
        decode_secs,
        total_secs,
    })
}

pub fn run(args: InferArgs) -> Result<()> {
    if args.max_tokens == 0 {
        bail!("--max-tokens debe ser >= 1");
    }
    if !args.temperature.is_finite() || args.temperature < 0.0 {
        bail!("--temperature debe ser finito y >= 0");
    }
    if args.prompt.trim().is_empty() {
        bail!("--prompt no puede estar vacío");
    }

    // Cabecera primero para fallar rápido si el checkpoint no es válido.
    let header = read_checkpoint_header(&args.checkpoint)
        .with_context(|| format!("leyendo cabecera de '{}'", args.checkpoint.display()))?;
    let cfg_preview = header.config.clone();
    let vocab = Vocab::from_extra(&header.extra)
        .ok_or_else(|| anyhow!("el checkpoint no contiene 'extra.vocab' (¿no lo creó ra-lora train?)"))?;
    if vocab.len() > cfg_preview.vocab_size {
        bail!(
            "vocab del checkpoint ({}) > vocab_size del modelo ({})",
            vocab.len(),
            cfg_preview.vocab_size
        );
    }

    // RAG en CPU: recuperar contexto y anteponerlo al prompt.
    let mut rag_summary: Option<(usize, usize)> = None;
    let mut rag_ctx = String::new();
    if let Some(path) = &args.rag_docs {
        let mut index = MemoryIndex::with_default_config();
        let loaded = load_rag_docs(path, &mut index)
            .with_context(|| format!("cargando --rag-docs '{}'", path.display()))?;
        rag_ctx = rag_context(&index, &args.prompt, 3, 512);
        rag_summary = Some((loaded, rag_ctx.chars().count()));
    }
    let full_prompt = if rag_ctx.is_empty() {
        args.prompt.clone()
    } else {
        format!("{rag_ctx}\n{}", args.prompt)
    };

    // GPU + checkpoint.
    let budget = match args.vram_mb {
        Some(mb) => Some(VramBudget::hard_cap_mb(mb).map_err(|e| anyhow!("{e}"))?),
        None => None,
    };
    let ctx = GpuContext::new(&ContextOptions {
        budget,
        adapter_index: args.adapter,
        allow_cpu: args.allow_cpu,
    })
    .map_err(|e| anyhow!("init del motor falló: {}", e.describe_mib()))?;
    let mut arena = VramArena::with_budget(ctx.budget, &ctx.limits);
    let loaded_ckpt = load_checkpoint_inference(&ctx, &mut arena, &args.checkpoint, false)
        .with_context(|| format!("cargando checkpoint '{}'", args.checkpoint.display()))?;
    let cfg = loaded_ckpt.config.clone();
    let model = loaded_ckpt.model;
    let prompt_tokens_base = vocab.encode_text(&args.prompt).len();
    let prompt_ids = vocab.encode_text(&full_prompt);
    let prompt_tokens = prompt_ids.len();

    let res = run_generation(
        &ctx,
        &model,
        &vocab,
        &prompt_ids,
        args.max_tokens,
        args.temperature,
        args.min_tokens,
        args.ignore_eos,
        args.seed,
    )?;

    // --- Salida ---
    if let Some((docs, chars)) = rag_summary {
        println!(
            "RAG          : {} docs indexados · {} chars de contexto recuperados",
            docs, chars
        );
    } else {
        println!("RAG          : (sin --rag-docs)");
    }
    println!(
        "contexto_rag : {}",
        if rag_ctx.is_empty() {
            "(ninguno)".to_string()
        } else {
            rag_ctx.replace('\n', " ")
        }
    );
    println!("prompt       : {}", args.prompt.replace('\n', " "));
    println!(
        "prompt_final : {} tokens ({} sin RAG) · seq_len {} · vocab {}",
        prompt_tokens,
        prompt_tokens_base,
        cfg.seq_len,
        vocab.len()
    );
    let kv_mib = model.kv_cache_bytes() as f64 / (1024.0 * 1024.0);
    println!(
        "kv-cache     : {}",
        if model.has_kv_cache() {
            format!(
                "sí (prefill + decode_step, seq_len {} · {:.2} MiB)",
                cfg.seq_len, kv_mib
            )
        } else {
            "no".to_string()
        }
    );
    println!(
        "generado     : {} tokens · {} forwards · {:.2} ms/token · {:.1} tokens/s",
        res.generated.len(),
        res.forwards,
        ms_per_token(res.forwards, res.total_secs),
        tokens_per_sec(res.forwards, res.total_secs)
    );
    println!(
        "prefill      : {} pasada(s) · {} tokens · {:.2} ms · {:.2} ms/token · {:.1} tokens/s",
        res.prefill_calls,
        res.prefill_tokens,
        res.prefill_secs * 1000.0,
        ms_per_token(res.prefill_tokens, res.prefill_secs),
        tokens_per_sec(res.prefill_tokens, res.prefill_secs)
    );
    println!(
        "decode       : {} paso(s) · {} tokens · {:.2} ms · {:.2} ms/token · {:.1} tokens/s",
        res.decode_calls,
        res.decode_tokens,
        res.decode_secs * 1000.0,
        ms_per_token(res.decode_tokens, res.decode_secs),
        tokens_per_sec(res.decode_tokens, res.decode_secs)
    );
    println!("token_ids    : {:?}", res.generated);
    println!(
        "salida       : {}",
        if res.text.is_empty() { "(vacío)" } else { &res.text }
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_window_pads_and_slides() {
        let (w, last) = make_input_window(&[4, 5, 6], 6);
        assert_eq!(w, vec![4, 5, 6, PAD_ID, PAD_ID, PAD_ID]);
        assert_eq!(last, 2);
        let (w, last) = make_input_window(&[1, 2, 3, 4, 5], 3);
        assert_eq!(w, vec![3, 4, 5]);
        assert_eq!(last, 2);
        let (w, last) = make_input_window(&[7; 3], 3);
        assert_eq!(w, vec![7, 7, 7]);
        assert_eq!(last, 2);
        let (_, last) = make_input_window(&[], 4);
        assert_eq!(last, 0);
    }

    #[test]
    fn sample_next_greedy_and_temperature() {
        let mut logits = vec![0.1, 100.0, 0.5, 2.0, 3.0];
        // <unk>=1 tiene el logit más alto pero está enmascarado.
        let mut rng = Rng::new(1);
        let greedy = sample_next(&mut logits, 5, 0.0, &mut rng);
        assert_eq!(greedy, 4);
        // Si vocab_limit excluye el índice 4, gana el 3.
        let mut logits = vec![0.1, 100.0, 0.5, 2.0, 3.0];
        let g2 = sample_next(&mut logits, 4, 0.0, &mut rng);
        assert_eq!(g2, 3);

        // Con temperatura y semilla fija el resultado es determinista y válido.
        let base = vec![0.2, 0.0, 0.5, 1.5, 0.8, 0.1];
        let mut l1 = base.clone();
        let mut l2 = base.clone();
        let a = sample_next(&mut l1, base.len(), 0.7, &mut Rng::new(99));
        let b = sample_next(&mut l2, base.len(), 0.7, &mut Rng::new(99));
        assert_eq!(a, b);
        assert_ne!(a, PAD_ID);
        assert_ne!(a, UNK_ID);
        assert!((a as usize) < base.len());

        // Todo enmascarado (sólo vocab_limit=1 -> PAD) devuelve PAD sin panic.
        let mut l3 = vec![1.0; 4];
        assert_eq!(sample_next(&mut l3, 1, 0.0, &mut Rng::new(1)), PAD_ID);
    }

    #[test]
    fn sample_next_masks_pad_and_respects_min_tokens() {
        // <pad> tiene el logit más alto, luego <eos>, luego el token real 3.
        let base = vec![100.0, 0.0, 50.0, 1.0, 0.5];
        let mut rng = Rng::new(7);

        // Greedy y muestreo con temperatura nunca eligen <pad>.
        for &temp in &[0.0f32, 0.8] {
            for _ in 0..64 {
                let mut logits = base.clone();
                let tok = sample_next(&mut logits, base.len(), temp, &mut rng);
                assert_ne!(tok, PAD_ID);
                assert_ne!(tok, UNK_ID);
            }
        }

        // Con mínimo pendiente, <eos> queda enmascarado y gana el token real.
        for &temp in &[0.0f32, 0.8] {
            let mut logits = base.clone();
            let tok = sample_next_with_options(&mut logits, base.len(), temp, &mut rng, true);
            assert_eq!(tok, 3);
        }

        // Simula generación: con min_tokens=3, <eos> sólo se acepta al haber
        // generado ya 3 tokens (en el 4.º intento).
        let mut generated = Vec::new();
        let min_tokens = 3usize;
        for _ in 0..4 {
            let mask_eos = generated.len() < min_tokens;
            let mut logits = base.clone();
            let tok = sample_next_with_options(&mut logits, base.len(), 0.0, &mut rng, mask_eos);
            if tok == EOS_ID {
                break;
            }
            generated.push(tok);
        }
        assert_eq!(generated.len(), min_tokens);
        assert!(generated.iter().all(|&id| id == 3));
    }
}
