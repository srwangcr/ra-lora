// Guía de uso — RA-LoRA (Rust + wgpu/Vulkan + WGSL)
#set page(
  paper: "a4",
  margin: (x: 1.8cm, y: 1.8cm),
  header: align(right)[
    #text(size: 8.5pt, fill: luma(110))[RA-LoRA · Guía Rápida de Uso (Vulkan / WGSL)]
  ],
  footer: context [
    #line(length: 100%, stroke: 0.4pt + luma(200))
    #v(0.2em)
    #grid(
      columns: (1fr, 1fr),
      align(left)[#text(size: 8.5pt, fill: luma(110))[Hardware ref.: AMD Radeon RX 460 (4 GiB VRAM)]],
      align(right)[#text(size: 8.5pt, fill: luma(110))[Página #counter(page).display()]],
    )
  ],
)

#set text(font: "Liberation Sans", size: 9.8pt, lang: "es")
#set par(justify: true, leading: 0.6em)
#set heading(numbering: "1.")

#show heading.where(level: 1): it => [
  #v(0.8em)
  #text(size: 13pt, weight: "bold", fill: rgb("#1f3a5f"))[#it]
  #v(0.15em)
  #line(length: 100%, stroke: 1pt + rgb("#1f3a5f"))
  #v(0.35em)
]

#show heading.where(level: 2): it => [
  #v(0.5em)
  #text(size: 10.8pt, weight: "bold", fill: rgb("#2c5282"))[#it]
  #v(0.2em)
]

#show raw.where(block: true): it => block(
  fill: rgb("#f4f6f9"),
  stroke: (left: 2.5pt + rgb("#2c5282")),
  inset: (x: 10pt, y: 8pt),
  radius: 2pt,
  width: 100%,
  text(font: "DejaVu Sans Mono", size: 8.5pt, it),
)

// Portada / Cabecera compacta
#rect(
  width: 100%,
  fill: rgb("#1f3a5f"),
  inset: 14pt,
  radius: 3pt,
)[
  #text(size: 19pt, weight: "bold", fill: white)[RA-LoRA — Guía de Uso]
  #v(0.25em)
  #text(size: 10pt, fill: rgb("#d9e4f1"))[
    Entrenamiento e inferencia LoRA en Rust puro sobre Vulkan/WGSL para GPUs legacy (2–4 GB VRAM) + RAG en CPU.
  ]
]

#v(0.5em)

= Compilación y verificación

El workspace compila `wgpu` exclusivamente con backend `vulkan` y shaders `wgsl` (cero CUDA, ROCm o DirectML).

```bash
cargo build --release
cargo test --workspace
```

= Comandos principales (`ra-lora`)

== `info` — Detectar GPU Vulkan y presupuesto de VRAM
Lista los adaptadores Vulkan disponibles, sus límites de cómputo y la VRAM detectada vía `/sys/class/drm/card*/device/mem_info_vram_total`.

```bash
cargo run --release -p ra-lora-cli -- info
cargo run --release -p ra-lora-cli -- info --json
```

== `bench-h0` — Benchmark de una capa LoRA (Hito 0)
Ejecuta forward + backward + AdamW sobre una `LoraLayer` aislada y verifica que la `VramArena` no haga asignaciones dentro del loop.

```bash
# Defaults: dim_in=512, dim_out=512, rank=8, seq_len=128, 1000 iters
cargo run --release -p ra-lora-cli -- bench-h0

# Con tope duro de VRAM y salida JSON
cargo run --release -p ra-lora-cli -- bench-h0 --vram-mb 64 --alpha 16 --json

# Medir latencia sincronizando en cada paso (en vez de throughput encolado)
cargo run --release -p ra-lora-cli -- bench-h0 --sync-each-iter

# Omitir cálculo de dX en backward (más rápido y menor VRAM)
cargo run --release -p ra-lora-cli -- bench-h0 --no-dx
```

== `train` — Entrenamiento end-to-end (`TinyModel` + LoRA)
Entrena el decoder Transformer (`d_model=256`, `n_layers=4`, `n_heads=4`, `lora_rank=8`, ~5.43 M parámetros totales) con `cross_entropy`, cola `SpscQueue` lock-free y checkpoint binario `RALORAK1`.

```bash
cargo run --release -p ra-lora-cli -- train \
  --data corpus.txt --out model.ckpt \
  --steps 300 --seq-len 128 --lr 3e-3 --vram-mb 512 \
  --rag-docs docs/ --api-port 8787
```

#table(
  columns: (auto, auto, 1fr),
  inset: 5pt,
  stroke: 0.4pt + luma(190),
  fill: (_, row) => if row == 0 { rgb("#e9eff6") } else { none },
  [*Flag*], [*Default*], [*Descripción*],
  [`--data`], [—], [Archivo de texto UTF-8 de entrenamiento.],
  [`--out`], [—], [Ruta del checkpoint de salida (`RALORAK1`).],
  [`--epochs`], [`1`], [Épocas sobre el dataset (se ignora si `--steps > 0`).],
  [`--steps`], [`0`], [Pasos totales; si es `> 0`, manda sobre `--epochs`.],
  [`--seq-len`], [`256`], [Longitud de secuencia (`2..=512`).],
  [`--lr`], [`3e-3`], [Learning rate de AdamW.],
  [`--vram-mb`], [`60%`], [Tope duro de VRAM en MiB (`VramBudget::hard_cap_mb`).],
  [`--rag-docs`], [—], [Archivo o directorio indexado en el RAG de la API en vivo.],
  [`--api-port`], [—], [Levanta telemetría lock-free en `127.0.0.1:PUERTO`.],
  [`--log-every`], [`10`], [Frecuencia de logs en consola (pasos).],
  [`--seed`], [`42`], [Semilla determinista SplitMix64.],
)

== `infer` — Generación de texto con o sin RAG
Carga el checkpoint `RALORAK1` (sin optimizador), recupera contexto opcional vía BM25 + coseno en CPU y genera token a token (sin KV-cache en el MVP).

```bash
# Greedy (temperature = 0.0)
cargo run --release -p ra-lora-cli -- infer \
  --checkpoint model.ckpt --prompt "ra-lora entrena" --max-tokens 24 --vram-mb 512

# Con contexto RAG antepuesto al prompt
cargo run --release -p ra-lora-cli -- infer \
  --checkpoint model.ckpt --prompt "que es la atencion causal" \
  --rag-docs docs/ --max-tokens 20

# Muestreo softmax con temperatura
cargo run --release -p ra-lora-cli -- infer \
  --checkpoint model.ckpt --prompt "la gpu" --temperature 0.8 --seed 7
```

= API de telemetría y RAG (`ra-lora-app`)

Durante `ra-lora train --api-port 8787`, el motor expone métricas lock-free usando `AtomicTelemetry` (atomics `AtomicU64` + anillo fijo de 4096 pérdidas con seqlock por slot). También puede levantarse en modo demo sin GPU:

```bash
cargo run --release -p ra-lora-app -- --addr 127.0.0.1:8787 --demo
```

#table(
  columns: (auto, auto, 1fr),
  inset: 5pt,
  stroke: 0.4pt + luma(190),
  fill: (_, row) => if row == 0 { rgb("#e9eff6") } else { none },
  [*Método*], [*Endpoint*], [*Uso*],
  [`GET`], [`/health`], [Estado del servicio y versión.],
  [`GET`], [`/api/vram`], [Presupuesto, bytes vivos, pico y asignaciones de `VramArena`.],
  [`GET`], [`/api/metrics/loss?limit=N`], [Últimas `N` pérdidas en orden cronológico (`1..=5000`).],
  [`GET/POST`], [`/api/documents`], [Listar o insertar/reemplazar documentos en el índice RAG.],
  [`GET/DELETE`], [`/api/documents/{id}`], [Consultar o eliminar un documento por ID.],
  [`POST`], [`/api/search`], [Búsqueda híbrida (`{"query":"...","top_k":5}`).],
)

```bash
curl -s [http://127.0.0.1:8787/api/vram](http://127.0.0.1:8787/api/vram)
curl -s '[http://127.0.0.1:8787/api/metrics/loss?limit=5](http://127.0.0.1:8787/api/metrics/loss?limit=5)'
curl -s -X POST -H 'content-type: application/json' \
  -d '{"query":"lora vulkan vram","top_k":3}' [http://127.0.0.1:8787/api/search](http://127.0.0.1:8787/api/search)
```

= Notas rápidas y próximos pasos
- *Presupuesto estricto:* Si una asignación no cabe en `--vram-mb`, el proceso falla en `init()` antes de entrenar.
- *Cero asignaciones en el loop:* `VramArena` verifica `allocations`, `live_bytes`, `live_buffers` y `peak_bytes` antes y después de entrenar.
- *Vocabulario actual:* `SimpleTokenizer` trabaja a nivel de palabra con `vocab_size = 4096` por defecto; ajustar `--vocab-size` al tamaño real del corpus reduce VRAM y tiempo por paso.
- *Roadmap:* soporte `--full-ft` para descongelar pesos base/embeddings en pre-entrenamiento desde cero, KV-cache para inferencia O(1) por token, BPE real y persistencia SQLite (FTS5) para RAG.
