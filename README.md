# RA-LoRA

Motor de entrenamiento **LoRA** (forward + backward + AdamW) en Rust puro sobre `wgpu` con backend **Vulkan exclusivo** y compute shaders **WGSL**, pensado para GPUs legacy de 2–4 GB de VRAM (AMD Polaris, NVIDIA Maxwell, …), acompañado de una memoria externa RAG en CPU (búsqueda híbrida BM25 + coseno) y una API local mínima con `axum`.

> **Cero CUDA, cero ROCm, cero DirectML, cero OpenGL/Metal/DX12.** El workspace compila `wgpu` con `default-features = false, features = ["vulkan", "wgsl", "std"]`; el árbol de dependencias del motor sólo incluye `wgpu` + `ash` (Vulkan) + `naga` (WGSL). Todo el cómputo ocurre en shaders WGSL sobre Vulkan.

---

## Estado: Hito 0 + MVP funcional

| Crate | Paquete | Qué hace |
|---|---|---|
| `crates/engine` | `ra-lora-engine` | Motor GPU: contexto Vulkan, detección de VRAM, presupuesto estricto, `VramArena`, capa LoRA (`forward.wgsl`, `backward.wgsl`), AdamW (`adamw.wgsl`), referencias CPU y gradientes numéricos. **MVP**: `TinyModel` configurable (RMSNorm, RoPE, atención causal, MLP GELU, `cross_entropy`), shaders `rmsnorm.wgsl` / `attention.wgsl` / `elementwise.wgsl` / `loss.wgsl` y checkpoint binario propio (`checkpoint.rs`). |
| `crates/cli` | `ra-lora-cli` (bin `ra-lora`) | Binario headless: `info`, `bench-h0` y el MVP **`train`** / **`infer`**. |
| `crates/rag` | `ra-lora-rag` | Tokenizador enchufable, chunking determinista, embeddings por hashing, índice híbrido BM25 + coseno y cola lock-free SPSC. |
| `crates/app` | `ra-lora-app` | API local `axum` **desacoplada del motor** (trait `TelemetryProvider`): VRAM, métricas de pérdida y documentos RAG. **MVP**: `AtomicTelemetry` lock-free (atomics + anillo de pérdidas con seqlock) y `spawn_server` en hilo dedicado. |

Verificado en una **AMD Radeon RX 460 (RADV POLARIS11, 4 GiB de VRAM)** con Mesa 26.3.3 y Rust 1.101.0. Los shaders compilan y ejecutan en Vulkan real; los gradientes GPU coinciden con la referencia numérica `f32` con error máximo ~`1e-5` (< `1e-4`). El MVP `ra-lora train` → checkpoint → `ra-lora infer` funciona de punta a punta en la misma GPU (ver [MVP](#3-mvp-ra-lora-train-e-ra-lora-infer)).

---

## Requisitos

* Rust estable ≥ 1.85 (edición 2021).
* Driver **Vulkan** (probado con RADV/Mesa; también debería funcionar con ANV/NVK/AMDVLK).
* Linux para la detección automática de VRAM vía `/sys/class/drm/card*/device/mem_info_vram_total` (y fallback en `/proc/driver/nvidia/gpus/*/information`). En otros SO hay que indicar `--vram-mb N` en `bench-h0`, `train` o `infer`; `info` sigue listando adaptadores.

```bash
cargo build --release
cargo test --workspace
```

---

## Uso rápido

### 1. `ra-lora info` — adaptadores Vulkan y límites

```bash
cargo run --release -p ra-lora-cli -- info
cargo run --release -p ra-lora-cli -- info --json
```

Salida real en la máquina de referencia:

```text
RA-LoRA · info  (backend compilado: VULKAN exclusivo + WGSL)

Adaptadores Vulkan detectados: 1

[0] AMD Radeon RX 460 Graphics (RADV POLARIS11)
    backend                               : Vulkan
    device_type                           : DiscreteGpu
    vendor_id                             : 0x1002  (device_id 0x67ef)
    driver                                : radv (Mesa 26.3.3-arch3.1)
    pci_bus_id                            : 0000:01:00.0
    límites relevantes:
      max_storage_buffer_binding_size     : 2147483644 bytes (2048.00 MiB)
      max_compute_workgroups_per_dimension: 65535
      max_compute_invocations_per_workgroup: 1024
      max_compute_workgroup_size          : 1024 × 1024 × 1024
      max_buffer_size                     : 2147483647 bytes (2048.00 MiB)
      max_storage_buffers_per_shader_stage: 2097150

VRAM detectada : 4096.0 MiB total, 1620.9 MiB en uso  (fuente: /sys/class/drm/card1/device/mem_info_vram_total)
Presupuesto por defecto (60%): 2457.6 MiB  (tope duro alternativo: --vram-mb N)
```

### 2. `ra-lora bench-h0` — 1000 iteraciones de entrenamiento LoRA en GPU

```bash
# Defaults: dim_in=512, dim_out=512, rank=8, seq_len=128, batch=1, 1000 iteraciones
cargo run --release -p ra-lora-cli -- bench-h0

# Tope duro de VRAM de 64 MiB, alpha explícito, salida JSON
cargo run --release -p ra-lora-cli -- bench-h0 --vram-mb 64 --alpha 16 --json

# Latencia con sincronización en cada iteración (en vez de throughput encolado)
cargo run --release -p ra-lora-cli -- bench-h0 --sync-each-iter

# Backward sin dX (omite el SGEMM dY·W y el buffer dX)
cargo run --release -p ra-lora-cli -- bench-h0 --no-dx
```

Flags disponibles (`ra-lora bench-h0 --help`):

| Flag | Default | Descripción |
|---|---|---|
| `--dim-in` | `512` | Dimensión de entrada `K`. |
| `--dim-out` | `512` | Dimensión de salida `N`. |
| `--rank` | `8` | Rango LoRA `r`. |
| `--seq-len` | `128` | Tokens por muestra. |
| `--batch` | `1` | Tamaño de batch (`tokens = batch × seq_len`). |
| `--iters` | `1000` | Iteraciones cronometradas. |
| `--warmup` | `10` | Iteraciones de calentamiento (compilación de pipelines en driver). |
| `--vram-mb` | — | Tope duro en MiB; **reemplaza** el 60 % por defecto. |
| `--alpha` | `2 × rank` | Alpha de LoRA (`scale = alpha / rank`). |
| `--lr` | `1e-3` | Learning rate de AdamW. |
| `--weight-decay` | `0.0` | Weight decay desacoplado de AdamW. |
| `--no-dx` | — | No calcular `dX` en el backward. |
| `--seed` | `42` | Semilla determinista (SplitMix64) para la inicialización. |
| `--adapter` | auto | Índice de adaptador Vulkan (ver `info`). |
| `--allow-cpu` | — | Permitir adaptador Vulkan de tipo CPU (p. ej. lavapipe). |
| `--sync-each-iter` | — | `poll(Wait)` tras cada iteración (latencia); por defecto se encolan los pasos y se espera una vez al final (throughput). |
| `--json` | — | Salida JSON estructurada. |

Salida real con los defaults (RX 460, perfil `release`, 1000 iteraciones, 10 de warmup):

```text
RA-LoRA · Hito 0 (bench-h0) · backend VULKAN / WGSL

device       : AMD Radeon RX 460 Graphics (RADV POLARIS11) [DiscreteGpu, Vulkan]
driver       : radv · Mesa 26.3.3-arch3.1
vram budget  : 2457.6 MiB (60% de 4096.0 MiB detectados)
config       : dim_in=512 dim_out=512 rank=8 alpha=16 scale=2.000 | seq_len=128 batch=1 tokens=128 | iters=1000 warmup=10 sync_each_iter=false
kernels      : forward_a, forward_b, loss_grad, grad_h, grad_b, grad_a, grad_x | adamw_inc_step, adamw_update
vram         : 18 buffers · live 2.383 MiB · peak 2.383 MiB · límite 2457.6 MiB (0.10% usado)
loss (MSE)   : 0.19088 (antes) → 0.16813 (después) · ||grad||₂ = 3.6556e-6

ms/iter             : 0.9620 ms
tokens/s            : 133059.6
peak_vram_mb        : 2.3829 MiB

leak check   : OK · asignaciones de arena 18 → 18 durante el loop (0 nuevas) · live_bytes 2498640 → 2498640 · peak 2498640 → 2498640
```

Otras mediciones en la misma máquina (misma configuración, 300 iteraciones cronometradas):

| Modo | `ms/iter` | `tokens/s` | `peak_vram_mb` |
|---|---:|---:|---:|
| `--sync-each-iter` | 1.2139 | 105 441 | 2.3829 |
| `--no-dx` (sin `grad_x`) | 0.7896 | 162 117 | 2.1329 |

Qué significa cada métrica:

* **`ms/iter`**: tiempo de pared medio por paso completo (`forward_a → forward_b → loss_grad → grad_h → grad_b → grad_a → grad_x → adamw_inc_step → adamw_update(A) → adamw_update(B)`), dividido por `--iters`. Por defecto cada iteración se envía a la cola Vulkan sin bloquear y se espera una sola vez al final; `--sync-each-iter` incluye la espera síncrona de cada paso.
* **`tokens/s`**: `tokens_por_iter × iters / tiempo_total` con `tokens_por_iter = batch × seq_len`.
* **`peak_vram_mb`**: pico de bytes vivos en la `VramArena` (`peak_bytes / 1024²`), **no** la VRAM total del driver. Incluye parámetros, gradientes, activaciones, parámetros del kernel y el estado de AdamW (`m`, `v`, `step`). En la configuración por defecto son 18 buffers y 2.383 MiB. El benchmark también imprime `live` y el límite del presupuesto.

**Validación de no fugas**: antes y después del loop cronometrado se comparan `allocations`, `live_bytes`, `live_buffers` y `peak_bytes` de la arena; si algo cambia el proceso termina con error. Además se comprueba que la pérdida, `A`, `B`, `dA` y `dB` sean finitos, y que la pérdida de hecho evolucione (con `lr = 1e-3` baja de `0.19088` a `0.16813`). La pérdida se calcula en CPU por readback sólo **antes y después** del loop, nunca dentro.

**Presupuesto de VRAM**: si no se pasa `--vram-mb`, se usa el 60 % de la VRAM detectada; si no se detecta VRAM el motor devuelve error (`VramUnknown`) pidiendo un tope explícito. Si una asignación de `init()` no cabe, falla antes de entrenar:

```text
$ ra-lora bench-h0 --vram-mb 1 --iters 2
Error: init de la capa LoRA falló: presupuesto de VRAM excedido al asignar 'lora.W': se pidieron 1.000 MiB, ya hay 0.312 MiB y el límite es 1.000 MiB
```

### 3. MVP: `ra-lora train` e `ra-lora infer`

Entrenamiento y generación de punta a punta con un Transformer decoder mínimo (`TinyModel`) y adaptadores LoRA, todo en GPU con los shaders WGSL ya descritos más los kernels nuevos.

#### Arquitectura de `TinyModel`

* **Configuración** (`TinyModelConfig`): `vocab_size = 4096`, `d_model = 256`, `n_layers = 4`, `n_heads = 4` (`head_dim = 64`), `seq_len = 256` (ajustable con `--seq-len`, `2..=512`), `lora_rank = 8`, `lora_alpha = 16`, `rms_eps = 1e-5`, `rope_theta = 10000`. Por defecto son **5 245 184 parámetros base + 182 272 de LoRA ≈ 5.43 M**.
* **Bloque decoder** (estilo Llama, sin biases): pre-norm `RMSNorm` → atención multi-cabeza causal con **RoPE half-split** (`T ≤ 512`) → residual → `RMSNorm` → MLP `up` (`d_ff = 4·d_model`) + GELU tanh-aprox + `down` → residual; `lm_head` **no atado** a los embeddings.
* **LoRA en todas las lineales**: `wq`, `wk`, `wv`, `wo`, `mlp.up`, `mlp.down` por capa y `lm_head` (2 matrices `A`, `B` por sitio). Quedan **congelados** los pesos base, `tok_emb`, `lm_head.W` y las γ de RMSNorm.
* **Pérdida**: `cross_entropy` sobre logits `[T, vocab]` con `target` desplazado; el relleno usa `IGNORE_TARGET = u32::MAX` y no contribuye. El forward/backward de cada lineal LoRA reutiliza sin cambios `forward.wgsl` (`forward_a`, `forward_b`) y `backward.wgsl` (`grad_h`, `grad_b`, `grad_a`, `grad_x`).
* **Kernels nuevos** (cada uno con referencia CPU `f32` y test GPU `< 1e-4`):
  * `shaders/rmsnorm.wgsl`: `rmsnorm_fwd`, `rmsnorm_bwd_dx`, `rmsnorm_bwd_dgamma`.
  * `shaders/attention.wgsl`: tablas/rotación RoPE y atención causal Q·Kᵀ/√d · softmax · V con `T ≤ 512` (tiles en LDS), más su backward.
  * `shaders/elementwise.wgsl`: `embedding_gather`, `ew_add`, `ew_add_assign`, `ew_copy`, `gelu_fwd`, `gelu_bwd`.
  * `shaders/loss.wgsl`: `cross_entropy_fwd`, `cross_entropy_bwd`, `loss_reduce`.
* **Grafo estático**: cada buffer (pesos, LoRA, gradientes, activaciones, logits, pérdida, bind groups) se crea **una sola vez** en `TinyModel::new` dentro de `VramArena`. `init_random` y la referencia CPU usan el mismo `Rng` SplitMix64, de modo que los pesos iniciales coinciden bit a bit.

#### `ra-lora train`

```bash
cargo run --release -p ra-lora-cli -- train \
  --data corpus.txt --out model.ckpt \
  --steps 300 --seq-len 128 --lr 3e-3 --vram-mb 512 \
  --rag-docs docs/ --api-port 8787
```

Flags (`ra-lora train --help`):

| Flag | Default | Descripción |
|---|---|---|
| `--data` | — | Archivo de texto UTF-8 de entrenamiento. |
| `--out` | — | Checkpoint de salida (pesos base + LoRA + estado AdamW + vocabulario). |
| `--epochs` | `1` | Épocas sobre el dataset (se ignora si `--steps > 0`). |
| `--steps` | `0` | Pasos totales; si es `> 0` **manda** sobre `--epochs`. |
| `--seq-len` | `256` | Longitud de secuencia (`2..=512`) y ventana de contexto. |
| `--vocab-size` | `4096` | Tamaño máximo del vocabulario del modelo. |
| `--full-ft` | `false` | Full fine-tuning: entrena pesos base, embeddings y γ de RMSNorm además de LoRA. |
| `--lr` | `3e-3` | Learning rate de AdamW. |
| `--vram-mb` | 60 % detectado | Tope duro de VRAM en MiB (`VramBudget::hard_cap_mb`). |
| `--rag-docs` | — | Archivo o directorio indexado en el RAG de la API en vivo (no son datos de entrenamiento). |
| `--api-port` | — | Levanta la API de telemetría en `127.0.0.1:PUERTO` durante el entrenamiento. |
| `--log-every` | `10` | Cadencia de líneas de log (pasos). |
| `--seed` | `42` | Semilla de inicialización determinista. |
| `--adapter` / `--allow-cpu` | auto / — | Selección de adaptador Vulkan (ver `info`). |

**Datos y productor CPU**: `--data` se tokeniza con `SimpleTokenizer` (palabras en minúsculas). El vocabulario son 3 especiales fijos (`<pad>=0`, `<unk>=1`, `<eos>=2`) más las palabras más frecuentes del corpus hasta `vocab_size`; se guarda en `extra.vocab` del checkpoint. Cada paso es una ventana causal `inputs[i] = ids[pos+i]`, `targets[i] = ids[pos+i+1]`, con `<pad>` / `IGNORE_TARGET` fuera de rango. Un hilo productor recorre las épocas y empuja `Batch` a una `SpscQueue<Batch>` lock-free de capacidad 64; el hilo principal (consumidor GPU) la vacía y ejecuta el paso.

**Contrato de cero asignaciones en el loop**: el init asigna todo (en la corrida de abajo: **520 buffers, 50.40 MiB vivos**, `seq_len=128`); en cada paso sólo se hace `queue.write_buffer` de `input_ids`/`target_ids` (~1 KiB sobre buffers preasignados), se codifica `forward + cross_entropy + backward` (`TinyModel::encode_step`) y `AdamW::encode_step` en un `CommandEncoder`, y se lee la pérdida con un staging persistente de 4 bytes (`LossReader`, también en la arena). Al terminar se comparan `ArenaStats` antes/después y el proceso **falla** si cambió `allocations`, `live_bytes`, `live_buffers` o `peak_bytes`. Matiz honesto: siguen creándose el `CommandEncoder` de cada paso y el callback/canal efímero de `map_async` (objetos de control del host, no buffers GPU de la arena); el heap de tensores del loop es cero.

**Checkpoint binario propio** (`ra-lora-engine::checkpoint`, sin `safetensors`): magic `RALORAK1`, versión `1`, cabecera JSON con `format`, `version`, `config` (`TinyModelConfig`), `adam` (`AdamWConfig`, `step`), `tensors` (nombre, offset, longitud, forma) y `extra` JSON opaco (aquí `vocab`, `tokenizer`, `dataset`, losses…); payload de `f32` little-endian alineado a 16 bytes. Incluye pesos base, adaptadores LoRA y los momentos `m`/`v` + contador `step` de AdamW, por lo que reanudar es `load_checkpoint(..., true)`. `infer` carga sin optimizador (`false`).

**Salida real en la RX 460** (corpus de ejemplo de 307 tokens / 163 palabras, 300 pasos, perfil `debug`):

```text
RA-LoRA · train (TinyModel + LoRA, Vulkan/WGSL)
device      : AMD Radeon RX 460 Graphics (RADV POLARIS11) [DiscreteGpu] · radv
config      : vocab=4096 d_model=256 n_layers=4 n_heads=4 seq_len=128 lora_rank=8 (base 5245184 + LoRA 182272 params)
dataset     : /tmp/opencode/smoke.txt · 307 tokens · 163 tokens en vocab · 3 ventanas/época · 300 pasos
vram        : límite 512.0 MiB · live 50.40 MiB · peak 50.40 MiB · 520 buffers
api         : http://127.0.0.1:8787 (telemetría en vivo)
rag docs    : 1 documentos indexados desde /tmp/opencode/smoke.txt

step     1/300  loss 8.327100  tokens/s   4601.6  arena_vram_mb 50.40
step    50/300  loss 4.624499  tokens/s   3493.2  arena_vram_mb 50.40
step   100/300  loss 4.025872  tokens/s   3723.7  arena_vram_mb 50.40
step   150/300  loss 1.172127  tokens/s   3433.0  arena_vram_mb 50.40
step   200/300  loss 2.479228  tokens/s   3897.3  arena_vram_mb 50.40
step   250/300  loss 2.197062  tokens/s   4221.9  arena_vram_mb 50.40
step   300/300  loss 0.393122  tokens/s   3058.4  arena_vram_mb 50.40

resumen     : 300 pasos · loss 8.327100 → 0.393122 · 11.15 s · 3443.6 tokens/s
vram arena  : alloc 520 → 520 (0 nuevas) · live 52847408 → 52847408 bytes · peak 50.40 MiB
checkpoint  : /tmp/opencode/mvp.ckpt (22.11 MiB, 300 pasos AdamW, vocab 163 tokens)
```

La loss por paso oscila porque cada paso es una ventana distinta (la tercera ventana del corpus es más corta); la tendencia es clara desde `ln(4096) ≈ 8.32` hasta valores `< 1`. `arena_vram_mb` permanece constante y `alloc 520 → 520`.

**API en vivo durante `train --api-port 8787`** (consultada con `curl` mientras corría el entrenamiento anterior):

```text
$ curl -s http://127.0.0.1:8787/api/vram
{"source":"motor","budget_bytes":536870912,"live_bytes":52847408,"peak_bytes":52847408,"budget_mib":512.0,"live_mib":50.39921569824219,"peak_mib":50.39921569824219,"usage_pct":9.843596816062927,"allocations":520,"live_buffers":520}

$ curl -s 'http://127.0.0.1:8787/api/metrics/loss?limit=2'
{"source":"motor","count":2,"points":[{"step":88,"loss":4.208672523498535,"lr":0.003000000026077032,"tokens_per_s":4286.531740712651,"timestamp_ms":1798431789106,"source":"motor"},{"step":89,"loss":4.264867782592773,"lr":0.003000000026077032,"tokens_per_s":3489.2852092934604,"timestamp_ms":1798431789143,"source":"motor"}]}

$ curl -s -X POST -H 'content-type: application/json' \
    -d '{"query":"lora vulkan vram","top_k":1}' http://127.0.0.1:8787/api/search
{"query":"lora vulkan vram","alpha":0.5,"count":1,"hits":[{"doc_id":"smoke","title":"smoke.txt","chunk_index":0,"score":0.5909363,…}]}
```

#### `ra-lora infer`

```bash
cargo run --release -p ra-lora-cli -- infer \
  --checkpoint model.ckpt --prompt "ra-lora entrena" --max-tokens 24 --vram-mb 512

# Con contexto RAG recuperado en CPU y antepuesto al prompt
cargo run --release -p ra-lora-cli -- infer \
  --checkpoint model.ckpt --prompt "que es la atencion causal" --rag-docs docs/ --max-tokens 20

# Muestreo softmax con temperatura (0 = greedy/argmax, por defecto)
cargo run --release -p ra-lora-cli -- infer \
  --checkpoint model.ckpt --prompt "la gpu" --temperature 0.8 --seed 7
```

| Flag | Default | Descripción |
|---|---|---|
| `--checkpoint` | — | Checkpoint generado por `ra-lora train` (de ahí salen config, pesos, vocabulario y `seq_len`). |
| `--prompt` | — | Texto de partida. |
| `--max-tokens` | `32` | Máximo de tokens nuevos (se detiene antes en `<eos>`). |
| `--rag-docs` | — | Archivo o directorio; recupera los 3 mejores fragmentos (hasta 512 chars) y los antepone al prompt. |
| `--temperature` | `0.0` | `0` = greedy; `> 0` muestrea `softmax(logits / T)`. Se enmascaran `<pad>`, `<unk>` y ids fuera del vocabulario. |
| `--min-tokens` | `0` | Enmascara `<eos>` hasta haber generado al menos `N` tokens. |
| `--ignore-eos` | `false` | Ignora `<eos>` y genera hasta `--max-tokens`. |
| `--seed` | `42` | Semilla del muestreo con temperatura. |
| `--vram-mb`, `--adapter`, `--allow-cpu` | igual que `train`. | |

Sin KV-cache en este MVP: cada token generado ejecuta un forward completo sobre la ventana (últimos `seq_len` tokens, relleno `<pad>` al final) y lee sólo la fila de logits de la última posición real. En la RX 460 (perfil `debug`) son ~15 ms/token (~65 tokens/s) con `seq_len=128`.

Salida real (checkpoint de 300 pasos del smoke):

```text
$ ra-lora infer --checkpoint /tmp/opencode/mvp.ckpt --prompt "ra-lora entrena" --max-tokens 24 --vram-mb 512
RAG          : (sin --rag-docs)
contexto_rag : (ninguno)
prompt       : ra-lora entrena
prompt_final : 3 tokens (3 sin RAG) · seq_len 128 · vocab 163
generado     : 24 tokens · 24 forwards · 14.97 ms/token · 66.8 tokens/s
token_ids    : [13, 8, 25, 13, 8, 144, 13, 8, 25, 5, 144, 5, 28, 7, 5, 108, 6, 38, 3, 8, 25, 5, 3, 4]
salida       : adaptadores lora entrena adaptadores lora sobre adaptadores lora entrena el sobre el guarda en el loop de tokens y lora entrena el y con
```

Con `--rag-docs` el prompt pasa de 5 a 93 tokens (contexto recuperado por BM25 + coseno) antes de generar; por ejemplo `--prompt "que es la atencion causal"` produce `lora una en el el el gpus con el sin bloqueos de el sin bloqueos`. Son salidas de un **modelo de juguete entrenado 300 pasos sobre 307 tokens**: aprende el dominio y la plantilla del corpus, no es un LM de calidad; el objetivo del MVP es validar el pipeline completo (datos → forward/backward GPU → AdamW → checkpoint → inferencia → API).

### 4. `ra-lora-app` — API local

```bash
cargo run --release -p ra-lora-app -- --addr 127.0.0.1:8787 --demo
```

`--demo` sirve telemetría **simulada** marcada con `"source": "demo-simulado"` (para probar la API sin GPU). Sin `--demo` la API arranca en modo offline (`"source": "sin-motor"`, ceros) hasta que se conecte un `TelemetryProvider` real del motor.

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/health` | `{"status":"ok","service":"ra-lora-app","version":"0.1.0"}` |
| `GET` | `/api/vram` | Instantánea de VRAM: `budget_bytes`, `live_bytes`, `peak_bytes`, MiB, `usage_pct`, `allocations`, `live_buffers`, `source`. |
| `GET` | `/api/metrics/loss?limit=N` | Últimas `N` pérdidas (1–5000, default 100) en orden cronológico; cada punto incluye `step`, `loss`, `lr`, `tokens_per_s`, `timestamp_ms`, `source`. |
| `GET` | `/api/documents` | Lista de documentos (`count`, `stats`, `documents`). |
| `GET` | `/api/documents/{id}` | Resumen de un documento (404 JSON si no existe). |
| `POST` | `/api/documents` | Inserta (`201`) o reemplaza (`200`) un documento: `{"id":"…","title":"…","text":"…"}`. |
| `DELETE` | `/api/documents/{id}` | Elimina (`204`) o `404`. |
| `POST` | `/api/search` | Búsqueda híbrida: `{"query":"…","top_k":5}` → `hits` con `score`, `bm25`, `bm25_norm`, `cosine`, `text`. |

Ejemplo con `curl` (salida recortada):

```bash
curl -s -X POST -H 'content-type: application/json' \
  -d '{"id":"gpu","title":"GPU legacy","text":"RA-LoRA entrena adaptadores LoRA sobre Vulkan y WGSL en GPUs legacy con poca VRAM."}' \
  http://127.0.0.1:8787/api/documents
# {"id":"gpu","title":"GPU legacy","chars":82,"words":15,"chunks":1,"replaced":false,"source":"cpu-rag"}

curl -s -X POST -H 'content-type: application/json' \
  -d '{"query":"lora vulkan vram","top_k":2}' http://127.0.0.1:8787/api/search
# {"query":"lora vulkan vram","alpha":0.5,"count":1,"hits":[{"doc_id":"gpu",…,"score":0.7676468,"bm25":0.9709272,"bm25_norm":1.0,"cosine":0.53529364,…}]}
```

La API está **desacoplada del motor**: `ra-lora-app` no depende de `ra-lora-engine` ni de `wgpu`. Para conectar datos reales basta implementar el trait:

```rust
pub trait TelemetryProvider: Send + Sync + 'static {
    fn vram(&self) -> VramSnapshot;
    fn loss_series(&self, limit: usize) -> Vec<LossPoint>;
}
```

Para el motor real, `ra-lora-app` incluye `AtomicTelemetry` (`source: "motor"`), el proveedor **lock-free** que usa `ra-lora train` con `--api-port`:

* VRAM en `AtomicU64` (`budget`, `live`, `peak`, `allocations`, `live_buffers`) actualizados con stores atómicos desde el hilo de entrenamiento, sin `Mutex`.
* Anillo fijo de **4096** puntos de pérdida con un **seqlock por slot** (`seq` impar = escritura en curso; `seq` par con `Release` publica `step`, `loss`, `lr`, `tokens_per_s`, `timestamp_ms`). El escritor es único (el loop de entrenamiento) y no asigna memoria; los handlers HTTP leen con `Acquire` y reintento acotado. `lr`/`tokens_per_s` opcionales usan `NaN` como centinela en el bit pattern.
* `spawn_server(state, addr)` levanta `axum::serve` en un **hilo dedicado** con runtime tokio `current_thread` y apagado ordenado por `oneshot` (`ApiServer::shutdown`), de modo que `train` puede arrancar la API, entrenar con `ctx.submit`/poll en el hilo principal y apagarla limpiamente al terminar. El RAG del servidor se protege con su `Mutex` (fuera del hot path de GPU).

`DemoTelemetry` (modo `--demo` del binario `ra-lora-app`) se conserva con `"source": "demo-simulado"` y su `Mutex`; no se usa en el entrenamiento.

---

## Arquitectura del motor (`ra-lora-engine`)

### Matemática de la capa LoRA

Con `X [m, k]`, `W [n, k]` congelada, `A [r, k]`, `B [n, r]`, `scale = alpha / r` y pérdida MSE `L = mean((Y − T)²)`:

```text
H  = X · Aᵀ
Y  = X · Wᵀ + scale · H · Bᵀ

dY = 2/(m·n) · (Y − T)                 (loss_grad)
dH = scale · dY · B                    (grad_h)
dB = scale · dYᵀ · H                   (grad_b)   ∂L/∂B
dA = dHᵀ · X                           (grad_a)   ∂L/∂A
dX = dY · W + dH · A                   (grad_x, opcional)
```

`dA` y `dB` se **sobrescriben** en cada paso (no se acumulan): no hace falta zeroing entre iteraciones con un solo micro-batch.

### Shaders y entry points

| Archivo | Entry point | Workgroup / grid | Notas |
|---|---|---|---|
| `shaders/forward.wgsl` | `forward_a` | 16×16 · `(ceil(r/16), ceil(m/16))` | `H = X·Aᵀ`. |
| `shaders/forward.wgsl` | `forward_b` | 16×16 (tile 32×32, 2×2 salidas/hilo) · `(ceil(n/32), ceil(m/32))` | SGEMM `X·Wᵀ` con reducción `BK=16` y epílogo LoRA. Tiles en LDS con layout `k`-major y stride 33 para evitar conflictos de bancos. |
| `shaders/backward.wgsl` | `loss_grad` | 64 hilos · grid 2D lineal con `num_workgroups` | `dY` de la MSE. |
| `shaders/backward.wgsl` | `grad_h` | 8×8 · `(ceil(r/8), ceil(m/8))` | `dH = scale·dY·B`. |
| `shaders/backward.wgsl` | `grad_b` | 8×8 · `(ceil(r/8), ceil(n/8))` | `dB = scale·dYᵀ·H`. |
| `shaders/backward.wgsl` | `grad_a` | 64 hilos · `(ceil(k/64), r)` | `dA = dHᵀ·X`. |
| `shaders/backward.wgsl` | `grad_x` | 16×16 (tile 32(m)×32(k), `BN=16`, 2×2) · `(ceil(k/32), ceil(m/32))` | `dX = dY·W + dH·A`; se omite con `compute_dx = false`. |
| `shaders/adamw.wgsl` | `adamw_inc_step` | 1 workgroup | Incrementa `step` en GPU (sin `write_buffer` por paso). |
| `shaders/adamw.wgsl` | `adamw_update` | 64 hilos · grid 2D lineal | AdamW desacoplado sobre cada tensor (`arrayLength`). |

Los shaders usan sólo `f32`, sin extensiones, sin atomics y sin features opcionales. Todos los grids se validan contra `max_compute_workgroups_per_dimension` en `LoraLayer::new`/`AdamW::new` (devuelven `LimitExceeded` si no caben).

### Memoria: `VramArena` y contrato del hot path

* **`VramArena`**: asignador estático con contabilidad estricta (`limit_bytes`, `live_bytes`, `peak_bytes`, `allocations`, `live_buffers`) y alineación de 16 bytes. Cada `alloc` comprueba el presupuesto **antes** de crear el buffer; si no cabe devuelve `EngineError::VramBudgetExceeded { label, requested, current, limit }`. Los buffers viven hasta que se destruye la arena (sin fragmentación ni liberaciones durante el entrenamiento).
* **`VramBudget`**: `Fraction` (60 % de la VRAM detectada), `HardCapMb` (`--vram-mb`, reemplaza el 60 %) o `HardCapBytes`.
* **`init()`**: `LoraLayer::new` y `AdamW::new` asignan todos los tensores, gradientes, activaciones, parámetros del kernel, momentos de Adam y el contador de pasos; compilan los shaders y crean pipelines y bind groups una sola vez. Los datos iniciales se suben con `write_*` / `queue.write_buffer` también en init.
* **Hot path**: `layer.encode_step(&mut enc)` + `optim.encode_step(&mut enc)` sólo codifican dispatches sobre recursos existentes; no llaman a `create_buffer`, `write_buffer` ni asignan buffers en la arena. `bench-h0` lo verifica comparando `ArenaStats` antes/después del loop (18 → 18 asignaciones, `live_bytes` y `peak_bytes` idénticos).
* **Matiz honesto**: cada iteración crea un `wgpu::CommandEncoder`/command buffer (objeto de control del host que wgpu exige para enviar trabajo a la cola; no es un buffer de tensores ni consume presupuesto de la arena). El heap propio del loop de entrenamiento (Vec, HashMap, etc.) es cero.

### AdamW

`AdamWConfig { lr, beta1, beta2, eps, weight_decay }` (defaults `1e-3`, `0.9`, `0.999`, `1e-8`, `0.0`). Estado en GPU por tensor (`m`, `v`) y un `AdamState` global de 48 bytes que incluye el contador `step`. `AdamW::encode_step` emite `adamw_inc_step` (1 workgroup) seguido de `adamw_update` por cada tensor (A y B), en un único compute pass. El paso es totalmente compatible con el `adamw_step_cpu` de la referencia (verificado a 4 pasos en GPU con error < `5e-8`).

---

## Tests

```bash
cargo test --workspace
```

* **CPU (`crates/engine/src/cpu_tests.rs`)**: no necesitan GPU. Verifican la matemática espejo de los shaders (`reference.rs`) frente a una referencia numérica `f32` por diferencias finitas centrales (`eps = 1e-3`) para `dY`, `dA`, `dB` y `dX`, en formas `1×1`, primos/no múltiplos de tile (`5×19×14 r=3`, `11×23×9 r=4`, `7×9×13 r=16`) y múltiplos de tile (`16×32×16 r=8`), con tolerancia **< 1e-4** en todos los elementos. También comprueban el forward, `B = 0 ⇒ dA = 0`, la fórmula directa de `dA`/`dB` y el primer paso de AdamW.
* **GPU (`crates/engine/tests/gpu_lora.rs`)**: ejecutan los shaders reales en Vulkan y comparan `H`, `Y`, `dY`, `dH`, `dA`, `dB`, `dX` con la referencia CPU y con los gradientes numéricos `f32` (tol < `1e-4`), AdamW GPU vs CPU a 4 pasos, modo sin `dX`, loop de 25 pasos sin asignaciones nuevas ni fugas en la arena, y fallo limpio de `init()` con presupuesto insuficiente (1 byte menos de lo necesario, y presupuesto exacto que sí entra). Si no hay adaptador Vulkan disponible los tests se **omiten** con un mensaje `SKIP` en lugar de fallar.
* **TinyModel — CPU (`crates/engine/src/reference_transformer.rs`, `cpu_tests`)**: 21 tests en `ra-lora-engine --lib`; referencias `f32` de RMSNorm (fwd/bwd con diferencias finitas), RoPE + atención causal (fwd/bwd), GELU y `cross_entropy` (con `IGNORE_TARGET`), más los tests de la capa LoRA y AdamW.
* **TinyModel — GPU (`crates/engine/tests/gpu_tiny_model.rs`)**: 3 tests con shaders reales: (1) forward completo `TinyModel` (logits y loss) vs CPU con tolerancia `< 1e-4`, incluido target ignorado y round-trip de pesos; (2) gradientes LoRA `A`/`B` en varias capas y `lm_head` vs diferencias finitas; (3) 40 pasos AdamW que reducen la loss > 15 %, `ArenaStats` constante, y checkpoint con estado AdamW + `extra` con round-trip exacto. También se **omiten** con `SKIP` si no hay adaptador Vulkan (`EngineError::NoAdapter`).
* **Kernels nuevos (`crates/engine/src/gpu_kernel_tests.rs`)**: RMSNorm, RoPE + atención causal (`seq_len` hasta 512), GELU, elementwise y `cross_entropy` GPU vs referencia CPU (`< 1e-4`).
* **CLI**: 9 tests puros (vocabulario y especiales, batches desplazados/`IGNORE_TARGET`, productor SPSC en orden, carga RAG y truncado de contexto, ventana de inferencia, muestreo greedy/temperatura, defaults de config/telemetría).
* **RAG**: 18 tests de tokenizador, chunking, embeddings, búsqueda híbrida, reemplazo/borrado y cola SPSC (incluida prueba concurrente de 200 000 elementos).
* **App**: 6 tests: router con `tower::ServiceExt::oneshot` (health, VRAM, métricas, CRUD de documentos, búsqueda, errores 400/404, proveedor personalizado), anillo/seqlock de `AtomicTelemetry` (incluida vuelta completa del anillo) y servidor real `spawn_server` consultado por HTTP (`/api/vram` y `/api/metrics/loss`).

Resultado de `cargo test --workspace` en la RX 460: **engine** 21 CPU + 7 `gpu_lora` + 3 `gpu_tiny_model`; **rag** 18; **app** 6; **cli** 9; **doc-tests** 3; todos en verde.

Salida de los tests GPU en la RX 460 (extracto):

```text
shape m=5 n=19 k=13 r=3 · H: max|gpu-cpu| = 0.000e0 (idx 0)
...
numérico m=4 n=8 k=6 r=2: max|dA_gpu-num|=1.309e-5 (idx 9), max|dB_gpu-num|=4.408e-6 (idx 6), max|dX_gpu-num|=1.073e-5 (idx 20)
AdamW paso 4: max|A_gpu-A_cpu|=4.470e-8, max|B_gpu-B_cpu|=4.470e-8
zero-alloc OK: allocations 18 -> 18, live 0.036 MiB, peak 0.036 MiB, loss final 0.14478
```

---

## Memoria RAG (`ra-lora-rag`)

RAG corre **en CPU**, sin dependencias nativas y totalmente desacoplado del motor GPU (ningún crate depende del otro).

* **Tokenizador** (`tokenizer.rs`): trait `Tokenizer` enchufable (un BPE cargado de `safetensors` puede implementarlo en el futuro) y `SimpleTokenizer` (minúsculas + split por caracteres no alfanuméricos Unicode + longitud mínima).
* **Chunking** (`chunk.rs`): ventanas deterministas de `max_words` palabras con `overlap_words` de solapamiento (`ChunkConfig` default `120` / `24`); el texto se reconstruye uniendo palabras con un espacio.
* **Embeddings** (`embed.rs`): trait `Embedder` y `HashingEmbedder` (FNV-1a con signo, peso `1 + ln(tf)`, normalización L2; default `dim = 256`).
* **Índice** (`index.rs`): `MemoryIndex` con `upsert_document(id, title, text)`, `remove_document`, `documents()`, `document(id)`, `search(query, top_k)`. Mantiene `tf` por fragmento, `df`, número de fragmentos y longitud total para BM25 (`k1 = 1.2`, `b = 0.75`, `idf = ln(1 + (N − df + 0.5)/(df + 0.5))`). Fusión:

  ```text
  score = alpha · bm25_norm + (1 − alpha) · max(coseno, 0)
  bm25_norm = bm25 / max(bm25 de la consulta)
  ```

  `alpha = 0.5` por defecto; `alpha = 1` ⇒ sólo léxica, `alpha = 0` ⇒ sólo vectorial. Orden determinista por `score` descendente y desempate por `doc_id` y `chunk_index`.
* **Cola lock-free** (`queue.rs`): `SpscQueue<T>` de capacidad fija (potencia de dos) con contadores `AtomicUsize` (`Release`/`Acquire`) y `UnsafeCell<MaybeUninit<T>>`, para desacoplar la ingesta de documentos del indexado. `try_push` (un productor) y `try_pop` (un consumidor) no usan locks; el `Drop` destruye los elementos restantes.
* **SQLite**: no incluido todavía. El índice vive en memoria; la persistencia (tabla de documentos/chunks + FTS5 para BM25 + blob `f32` para embeddings) es la extensión natural manteniendo `SearchHit`/`DocumentSummary` (ver Roadmap).

---

## Estructura del repositorio

```text
.
├── Cargo.toml                     # workspace y dependencias fijadas
├── crates/
│   ├── engine/
│   │   ├── src/
│   │   │   ├── device.rs          # adaptadores Vulkan, límites, VRAM, presupuesto
│   │   │   ├── memory.rs          # VramArena, ArenaStats, readback (incl. por offset)
│   │   │   ├── lora.rs            # LoraConfig, LoraLayer (buffers + pipelines)
│   │   │   ├── tiny_model.rs      # TinyModel (grafo estático, forward/backward, LossReader)
│   │   │   ├── checkpoint.rs      # RALORAK1: pesos + LoRA + AdamW + extra JSON
│   │   │   ├── reference_transformer.rs # referencias CPU f32 (RMSNorm/RoPE/atención/GELU/CE)
│   │   │   ├── optim.rs           # AdamW en GPU + snapshot/restore
│   │   │   ├── pipeline.rs        # helpers de layouts/bind groups/pipelines
│   │   │   ├── reference.rs       # espejo CPU f32 + gradientes numéricos LoRA
│   │   │   ├── rng.rs             # SplitMix64 (+ Box–Muller)
│   │   │   ├── error.rs
│   │   │   ├── cpu_tests.rs       # tests CPU (gradientes < 1e-4)
│   │   │   ├── gpu_kernel_tests.rs # kernels nuevos vs CPU (< 1e-4)
│   │   │   └── shaders/
│   │   │       ├── forward.wgsl
│   │   │       ├── backward.wgsl
│   │   │       ├── adamw.wgsl
│   │   │       ├── rmsnorm.wgsl
│   │   │       ├── attention.wgsl
│   │   │       ├── elementwise.wgsl
│   │   │       └── loss.wgsl
│   │   └── tests/{gpu_lora,gpu_tiny_model}.rs # tests GPU Vulkan (auto-skip sin adaptador)
│   ├── cli/src/{main,info,bench_h0,data,train,infer}.rs
│   ├── rag/src/{lib,tokenizer,chunk,embed,index,queue,error}.rs
│   └── app/src/{lib,main}.rs
└── README.md
```

---

## Limitaciones honestas y roadmap

* **Persistencia RAG**: el índice es en memoria; falta el backend SQLite (FTS5 + blob de embeddings) y la reindexación incremental en disco.
* **Ingesta asíncrona en la API**: `ra-lora-app` protege el índice con un `Mutex` de sección corta (suficiente para una API local); `SpscQueue` ya está disponible y probada para montar un worker dedicado productor/consumidor que indexe sin bloquear los handlers.
* **Pre-entrenamiento completo (`--full-ft`)**: en este MVP los pesos base, `tok_emb` y las γ de RMSNorm están congelados y sólo se entrenan los adaptadores LoRA (y `lm_head` sólo vía LoRA). Está previsto añadir un flag **`--full-ft`** que descongele pesos base y embeddings para poder pre-entrenar desde cero. Requiere gradientes y estado AdamW para todos los tensores (más VRAM y tiempo), kernels de backward para `embedding_gather` y para las γ de RMSNorm, y decidir si `lm_head.W` se descongela o se ata a `tok_emb`; el diseño de grafo estático y `VramArena` ya lo soporta.
* **Inferencia sin KV-cache**: `ra-lora infer` rehace el forward completo por token (suficiente para el MVP); añadir caché de K/V reduciría el coste de generación a O(1) por token.
* **Calidad del modelo del MVP**: el CLI fija el `vocab_size = 4096` por defecto aunque el corpus tenga menos palabras (la softmax se hace sobre 4096 logits y se enmascara el resto al muestrear), y el smoke entrena en segundos; un `--vocab-size` derivado del corpus, más pasos y un corpus mayor mejorarían las muestras. Tampoco hay todavía BPE real (`SimpleTokenizer` es a nivel de palabra).
* **Conexión motor ↔ API fuera de `train`**: la API en vivo ya se alimenta de `AtomicTelemetry` cuando el servidor lo levanta `train --api-port`; falta persistir/servir métricas desde el binario `ra-lora-app` autónomo o vía IPC si el entrenamiento corre en otro proceso.
* **Benchmark de una sola capa**: `bench-h0` sigue midiendo una `LoraLayer` aislada; el entrenamiento multi-capa real se hace con `TinyModel` (4 capas + `lm_head`).
* **Rendimiento GEMM**: los shaders son SGEMM `f32` en tiles 32×32 con `BK=16` (sin `f16`, sin loaders vectoriales `vec4`, sin extensión de subgroup). En la RX 460 suponen ~0.42 ms el forward y ~0.50 ms el backward para 512×512×128; hay margen con tiles 64×64, doble buffer en LDS y cargas vectoriales.
* **Dependencia de Vulkan**: por requisito no hay fallback a otros backends; sin driver Vulkan el motor devuelve `NoAdapter`. Los tests GPU se omiten en ese caso.
* **VRAM**: `peak_vram_mb` mide la arena del motor (los tensores del benchmark), no el uso total reportado por el driver; los recursos internos de wgpu/Vulkan (command buffers, pipelines) quedan fuera de esa contabilidad.

## Licencia

Apache-2.0.
