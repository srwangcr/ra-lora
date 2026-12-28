//! Checkpoint binario compacto de `TinyModel` + `AdamW`.
//!
//! ```text
//! [0..8)    magic "RALORAK1"
//! [8..16)   header_len (u64 LE)
//! [16..)    header JSON (config, estado AdamW, directorio de tensores, extra)
//! padding hasta múltiplo de 16
//! payload   tensores f32 little-endian (base + LoRA + adam.m.* + adam.v.*)
//! ```
//!
//! `extra` es un JSON opaco para el CLI (vocabulario, tokenizador, flags). El
//! motor no lo interpreta.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::device::GpuContext;
use crate::error::{EngineError, Result};
use crate::memory::{read_buffer_f32, VramArena};
use crate::optim::{AdamW, AdamWConfig, AdamWSnapshot};
use crate::tiny_model::{TinyModel, TinyModelConfig};

const MAGIC: &[u8; 8] = b"RALORAK1";
const FORMAT: &str = "ra-lora-checkpoint";
const VERSION: u32 = 1;
const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;

/// Entrada del directorio de tensores (`offset` en bytes desde el payload).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorEntry {
    pub name: String,
    pub shape: Vec<usize>,
    pub offset: u64,
    pub len: usize,
}

/// Estado AdamW serializado (el `step` va aquí).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdamMeta {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub step: u32,
}

impl AdamMeta {
    pub fn config(&self) -> AdamWConfig {
        AdamWConfig {
            lr: self.lr,
            beta1: self.beta1,
            beta2: self.beta2,
            eps: self.eps,
            weight_decay: self.weight_decay,
        }
    }
}

/// Cabecera JSON del checkpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointHeader {
    pub format: String,
    pub version: u32,
    pub config: TinyModelConfig,
    pub adam: Option<AdamMeta>,
    pub tensors: Vec<TensorEntry>,
    /// Metadatos opacos del CLI (vocabulario, tokenizador, datos de train).
    #[serde(default)]
    pub extra: serde_json::Value,
}

impl CheckpointHeader {
    pub fn tensor(&self, name: &str) -> Option<&TensorEntry> {
        self.tensors.iter().find(|t| t.name == name)
    }
}

/// Resultado de cargar un checkpoint.
pub struct LoadedCheckpoint {
    pub header: CheckpointHeader,
    pub config: TinyModelConfig,
    pub model: TinyModel,
    pub optimizer: Option<AdamW>,
}

fn align_up(v: u64, a: u64) -> u64 {
    (v + a - 1) & !(a - 1)
}

fn invalid(msg: impl Into<String>) -> EngineError {
    EngineError::InvalidConfig(format!("checkpoint: {}", msg.into()))
}

/// Directorio de parámetros con formas reales (mismo orden que
/// `TinyModel::named_parameters`).
pub fn parameter_shapes(cfg: &TinyModelConfig) -> Vec<(String, Vec<usize>)> {
    let d = cfg.d_model;
    let d_ff = cfg.d_ff();
    let r = cfg.lora_rank;
    let v = cfg.vocab_size;
    let mut out = Vec::new();
    out.push(("tok_emb".to_string(), vec![v, d]));
    for l in 0..cfg.n_layers {
        out.push((format!("layers.{l}.norm1.gamma"), vec![d]));
        out.push((format!("layers.{l}.norm2.gamma"), vec![d]));
        for (suffix, n, k) in [
            ("attn.wq", d, d),
            ("attn.wk", d, d),
            ("attn.wv", d, d),
            ("attn.wo", d, d),
            ("mlp.up", d_ff, d),
            ("mlp.down", d, d_ff),
        ] {
            out.push((format!("layers.{l}.{suffix}.w"), vec![n, k]));
            out.push((format!("layers.{l}.{suffix}.a"), vec![r, k]));
            out.push((format!("layers.{l}.{suffix}.b"), vec![n, r]));
        }
    }
    out.push(("norm_f.gamma".to_string(), vec![d]));
    out.push(("lm_head.w".to_string(), vec![v, d]));
    out.push(("lm_head.a".to_string(), vec![r, d]));
    out.push(("lm_head.b".to_string(), vec![v, r]));
    out
}

/// Guarda pesos base + LoRA y, si `optim` es `Some`, el estado de AdamW.
pub fn save_checkpoint<P: AsRef<Path>>(
    ctx: &GpuContext,
    model: &TinyModel,
    optim: Option<&AdamW>,
    extra: serde_json::Value,
    path: P,
) -> Result<()> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| invalid(format!("no se pudo crear {}: {e}", parent.display())))?;
        }
    }

    let cfg = model.config();
    let shapes: HashMap<String, Vec<usize>> = parameter_shapes(cfg).into_iter().collect();
    let named = model.named_parameters();

    // Recolecta tensores en CPU (fuera del hot path).
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    for (name, buf) in &named {
        let shape = shapes
            .get(name)
            .ok_or_else(|| invalid(format!("sin forma conocida para '{name}'")))?
            .clone();
        let expected: usize = shape.iter().product();
        if buf.size() != (expected as u64) * 4 {
            return Err(invalid(format!(
                "tensor '{name}': buffer de {} bytes pero la forma {shape:?} exige {}",
                buf.size(),
                expected * 4
            )));
        }
        let data = read_buffer_f32(ctx, buf, expected)?;
        tensors.push((name.clone(), shape, data));
    }

    let (adam_meta, snap) = match optim {
        Some(opt) => {
            let snap = opt.snapshot_state(ctx)?;
            let names = model.trainable_names();
            if names.len() != snap.m.len() {
                return Err(invalid(format!(
                    "AdamW tiene {} tensores y el modelo {} entrenables",
                    snap.m.len(),
                    names.len()
                )));
            }
            let meta = AdamMeta {
                lr: snap.config.lr,
                beta1: snap.config.beta1,
                beta2: snap.config.beta2,
                eps: snap.config.eps,
                weight_decay: snap.config.weight_decay,
                step: snap.step,
            };
            (Some(meta), Some((names, snap)))
        }
        None => (None, None),
    };

    if let Some((names, snap)) = &snap {
        for (i, name) in names.iter().enumerate() {
            let n = snap.m[i].len();
            tensors.push((format!("adam.m.{name}"), vec![n], snap.m[i].clone()));
            tensors.push((format!("adam.v.{name}"), vec![n], snap.v[i].clone()));
        }
    }

    // Directorio con offsets alineados a 4 bytes.
    let mut entries = Vec::with_capacity(tensors.len());
    let mut offset: u64 = 0;
    for (name, shape, data) in &tensors {
        entries.push(TensorEntry {
            name: name.clone(),
            shape: shape.clone(),
            offset,
            len: data.len(),
        });
        offset = align_up(offset + (data.len() as u64) * 4, 4);
    }

    let header = CheckpointHeader {
        format: FORMAT.to_string(),
        version: VERSION,
        config: cfg.clone(),
        adam: adam_meta,
        tensors: entries,
        extra,
    };
    let header_json = serde_json::to_vec(&header)
        .map_err(|e| invalid(format!("serializando cabecera: {e}")))?;

    let file = File::create(path)
        .map_err(|e| invalid(format!("no se pudo crear {}: {e}", path.display())))?;
    let mut w = BufWriter::new(file);
    let io = |e: std::io::Error| invalid(format!("escribiendo {}: {e}", path.display()));
    w.write_all(MAGIC).map_err(io)?;
    w.write_all(&(header_json.len() as u64).to_le_bytes()).map_err(io)?;
    w.write_all(&header_json).map_err(io)?;
    let prefix = 8 + 8 + header_json.len() as u64;
    let pad = align_up(prefix, 16) - prefix;
    w.write_all(&vec![0u8; pad as usize]).map_err(io)?;

    for (_, _, data) in &tensors {
        w.write_all(bytemuck::cast_slice(data)).map_err(io)?;
    }
    w.flush().map_err(io)?;
    Ok(())
}

fn read_magic_and_header(bytes: &[u8], path: &Path) -> Result<(CheckpointHeader, u64)> {
    if bytes.len() < 16 {
        return Err(invalid(format!(
            "{}: archivo demasiado corto ({} bytes)",
            path.display(),
            bytes.len()
        )));
    }
    if &bytes[0..8] != MAGIC {
        return Err(invalid(format!(
            "{}: magic inválido (se esperaba RALORAK1)",
            path.display()
        )));
    }
    let header_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    if header_len == 0 || header_len > MAX_HEADER_BYTES {
        return Err(invalid(format!("header_len fuera de rango: {header_len}")));
    }
    let header_end = 16u64
        .checked_add(header_len)
        .ok_or_else(|| invalid("header_len desborda"))?;
    if header_end > bytes.len() as u64 {
        return Err(invalid(format!(
            "{}: archivo truncado (cabecera declara {header_end} bytes, hay {})",
            path.display(),
            bytes.len()
        )));
    }
    let header: CheckpointHeader = serde_json::from_slice(&bytes[16..header_end as usize])
        .map_err(|e| invalid(format!("cabecera JSON inválida: {e}")))?;
    if header.format != FORMAT {
        return Err(invalid(format!("format desconocido '{}'", header.format)));
    }
    if header.version != VERSION {
        return Err(invalid(format!(
            "versión de checkpoint no soportada: {} (esperada {VERSION})",
            header.version
        )));
    }
    let payload_start = align_up(header_end, 16);
    Ok((header, payload_start))
}

/// Lee solo la cabecera (sin cargar tensores a GPU).
pub fn read_checkpoint_header<P: AsRef<Path>>(path: P) -> Result<CheckpointHeader> {
    let path = path.as_ref();
    let mut file = File::open(path)
        .map_err(|e| invalid(format!("no se pudo abrir {}: {e}", path.display())))?;
    let mut prefix = [0u8; 16];
    file.read_exact(&mut prefix)
        .map_err(|e| invalid(format!("leyendo {}: {e}", path.display())))?;
    if &prefix[0..8] != MAGIC {
        return Err(invalid(format!("{}: magic inválido", path.display())));
    }
    let header_len = u64::from_le_bytes(prefix[8..16].try_into().unwrap());
    if header_len == 0 || header_len > MAX_HEADER_BYTES {
        return Err(invalid(format!("header_len fuera de rango: {header_len}")));
    }
    let mut header_buf = vec![0u8; header_len as usize];
    file.read_exact(&mut header_buf)
        .map_err(|e| invalid(format!("leyendo cabecera: {e}")))?;
    let header: CheckpointHeader = serde_json::from_slice(&header_buf)
        .map_err(|e| invalid(format!("cabecera JSON inválida: {e}")))?;
    if header.format != FORMAT || header.version != VERSION {
        return Err(invalid(format!(
            "checkpoint no soportado: format='{}' version={}",
            header.format, header.version
        )));
    }
    Ok(header)
}

/// Carga pesos (y opcionalmente el optimizador AdamW) desde un checkpoint.
pub fn load_checkpoint<P: AsRef<Path>>(
    ctx: &GpuContext,
    arena: &mut VramArena,
    path: P,
    load_optimizer: bool,
) -> Result<LoadedCheckpoint> {
    load_checkpoint_with_config(ctx, arena, path, load_optimizer, None)
}

/// Igual que [`load_checkpoint`], pero construye el modelo en modo inferencia
/// (`TinyModel::new_inference`): asigna la KV-cache en la arena y deja listos
/// los bind groups de `prefill` + `decode_step`. El layout del checkpoint no
/// cambia (la KV-cache no es un parámetro).
pub fn load_checkpoint_inference<P: AsRef<Path>>(
    ctx: &GpuContext,
    arena: &mut VramArena,
    path: P,
    load_optimizer: bool,
) -> Result<LoadedCheckpoint> {
    load_checkpoint_impl(ctx, arena, path, load_optimizer, None, true)
}

/// Igual que [`load_checkpoint`], pero permite sustituir la configuración del
/// modelo. La sustitución sólo puede cambiar `full_ft`: el resto de la
/// arquitectura (`vocab_size`, `d_model`, `n_layers`, `n_heads`, `seq_len`,
/// `lora_rank`, `lora_alpha`, `rms_eps`, `rope_theta`) debe coincidir con la
/// cabecera del checkpoint.
///
/// Se usa, por ejemplo, para partir de un checkpoint entrenado con `full_ft`
/// y hacer fine-tuning LoRA (`full_ft = false`): los pesos base/LoRA se cargan
/// igual y el modelo sólo expone como entrenables los adaptadores LoRA.
pub fn load_checkpoint_with_config<P: AsRef<Path>>(
    ctx: &GpuContext,
    arena: &mut VramArena,
    path: P,
    load_optimizer: bool,
    config_override: Option<&TinyModelConfig>,
) -> Result<LoadedCheckpoint> {
    load_checkpoint_impl(ctx, arena, path, load_optimizer, config_override, false)
}

fn load_checkpoint_impl<P: AsRef<Path>>(
    ctx: &GpuContext,
    arena: &mut VramArena,
    path: P,
    load_optimizer: bool,
    config_override: Option<&TinyModelConfig>,
    with_inference: bool,
) -> Result<LoadedCheckpoint> {
    let path = path.as_ref();
    let mut bytes = Vec::new();
    File::open(path)
        .and_then(|mut f| f.read_to_end(&mut bytes))
        .map_err(|e| invalid(format!("no se pudo leer {}: {e}", path.display())))?;
    let (header, payload_start) = read_magic_and_header(&bytes, path)?;
    let payload = &bytes[payload_start as usize..];

    let cfg = match config_override {
        Some(ov) => {
            let expected = &header.config;
            let same_arch = ov.vocab_size == expected.vocab_size
                && ov.d_model == expected.d_model
                && ov.n_layers == expected.n_layers
                && ov.n_heads == expected.n_heads
                && ov.seq_len == expected.seq_len
                && ov.lora_rank == expected.lora_rank
                && ov.lora_alpha == expected.lora_alpha
                && ov.rms_eps == expected.rms_eps
                && ov.rope_theta == expected.rope_theta;
            if !same_arch {
                return Err(invalid(format!(
                    "la arquitectura solicitada no coincide con el checkpoint '{}'",
                    path.display()
                )));
            }
            if load_optimizer && ov.full_ft != expected.full_ft {
                return Err(invalid(
                    "no se puede cambiar full_ft al restaurar el estado de AdamW",
                ));
            }
            ov.clone()
        }
        None => header.config.clone(),
    };
    cfg.validate()?;
    let model = if with_inference {
        TinyModel::new_inference(ctx, arena, cfg.clone())?
    } else {
        TinyModel::new(ctx, arena, cfg.clone())?
    };

    // Índice de entradas por nombre.
    let mut entries: HashMap<&str, &TensorEntry> = HashMap::new();
    for e in &header.tensors {
        if entries.insert(e.name.as_str(), e).is_some() {
            return Err(invalid(format!("tensor duplicado '{}'", e.name)));
        }
    }

    let tensor_bytes = |e: &TensorEntry| -> Result<&[u8]> {
        let start = e.offset as usize;
        let end = start
            .checked_add(e.len.checked_mul(4).ok_or_else(|| invalid("tamaño desborda"))?)
            .ok_or_else(|| invalid("offset desborda"))?;
        if end > payload.len() {
            return Err(invalid(format!(
                "tensor '{}' fuera de rango (fin {end}, payload {})",
                e.name,
                payload.len()
            )));
        }
        Ok(&payload[start..end])
    };

    // Pesos del modelo.
    for (name, buf) in model.named_parameters() {
        let e = entries
            .get(name.as_str())
            .ok_or_else(|| invalid(format!("falta el tensor '{name}' en el checkpoint")))?;
        let expected = (buf.size() / 4) as usize;
        if e.len != expected {
            return Err(invalid(format!(
                "tensor '{name}': checkpoint con {} elementos y el modelo espera {expected}",
                e.len
            )));
        }
        let bytes = tensor_bytes(e)?;
        ctx.queue.write_buffer(&buf, 0, bytes);
    }

    // Optimizador.
    let optimizer = if load_optimizer {
        let adam = header
            .adam
            .as_ref()
            .ok_or_else(|| invalid("el checkpoint no contiene estado de AdamW"))?;
        adam.config().validate()?;
        let names = model.trainable_names();
        let mut m = Vec::with_capacity(names.len());
        let mut v = Vec::with_capacity(names.len());
        for name in &names {
            let read_vec = |prefix: &str| -> Result<Vec<f32>> {
                let key = format!("{prefix}.{name}");
                let e = entries
                    .get(key.as_str())
                    .ok_or_else(|| invalid(format!("falta '{key}' en el checkpoint")))?;
                let bytes = tensor_bytes(e)?;
                if bytes.len() % 4 != 0 {
                    return Err(invalid(format!("'{key}' no es múltiplo de 4 bytes")));
                }
                Ok(bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect())
            };
            m.push(read_vec("adam.m")?);
            v.push(read_vec("adam.v")?);
        }
        let opt = AdamW::new(ctx, arena, adam.config(), &model.trainable_pairs())?;
        opt.restore_state(
            ctx,
            &AdamWSnapshot {
                config: adam.config(),
                step: adam.step,
                m,
                v,
            },
        )?;
        Some(opt)
    } else {
        None
    };

    Ok(LoadedCheckpoint {
        header,
        config: cfg,
        model,
        optimizer,
    })
}
