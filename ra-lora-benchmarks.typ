// Reporte de Benchmarks Comparativos — RA-LoRA (Vulkan / WGSL)
#set page(
  paper: "a4",
  margin: (x: 1.8cm, y: 1.8cm),
  header: align(right)[
    #text(size: 8.5pt, fill: luma(110))[RA-LoRA · Reporte de Benchmarks Comparativos (RX 460)]
  ],
  footer: context [
    #line(length: 100%, stroke: 0.4pt + luma(200))
    #v(0.2em)
    #grid(
      columns: (1fr, 1fr),
      align(left)[#text(size: 8.5pt, fill: luma(110))[Hardware: AMD Radeon RX 460 (4 GiB VRAM) · RADV / Mesa 26.3.3]],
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

#rect(
  width: 100%,
  fill: rgb("#1f3a5f"),
  inset: 14pt,
  radius: 3pt,
)[
  #text(size: 19pt, weight: "bold", fill: white)[RA-LoRA — Benchmarks Comparativos]
  #v(0.25em)
  #text(size: 10pt, fill: rgb("#d9e4f1"))[
    Evaluación de rendimiento, consumo de VRAM, KV-cache y convergencia en hardware legacy (Rust + wgpu/Vulkan + WGSL).
  ]
]

#v(0.5em)

= Entorno de pruebas

Todas las mediciones se ejecutaron en perfil `--release` sobre el mismo equipo, con `VramArena` estricta (cero asignaciones dinámicas en el loop de entrenamiento e inferencia) y sin CUDA/ROCm:

#table(
  columns: (auto, 1fr),
  inset: 5pt,
  stroke: 0.4pt + luma(190),
  fill: (_, row) => if calc.even(row) { rgb("#f4f6f9") } else { none },
  [*Componente*], [*Especificación*],
  [GPU], [AMD Radeon RX 460 Graphics (RADV POLARIS11, 4096 MiB VRAM)],
  [Driver / Backend], [Mesa 26.3.3-arch3.1 · Vulkan exclusivo + shaders WGSL],
  [CPU / RAM], [AMD Ryzen 5 3400G (8 hilos) · 16 GiB RAM],
  [SO / Kernel], [CachyOS x86_64 · Linux 6.18.68-1-cachyos-lts],
  [Dataset principal], [`tinystories_3m.txt` (3.1 MiB · 636 513 tokens · 4973 ventanas/época)],
  [Arquitectura], [`TinyModel`: `d_model=256`, `n_layers=4`, `n_heads=4`, `seq_len=128`, `vocab=4096`, `rank=8`],
)

= Benchmark de capa aislada (`bench-h0`)

Medición sobre una `LoraLayer` aislada (`dim_in=512`, `dim_out=512`, `rank=8`, `alpha=16`, `seq_len=128`, `batch=1`):

#table(
  columns: (1.5fr, 1fr, 1fr, 1fr),
  inset: 5.5pt,
  stroke: 0.4pt + luma(190),
  fill: (_, row) => if row == 0 { rgb("#e9eff6") } else { none },
  [*Modo*], [*ms/iter*], [*tokens/s*], [*Peak VRAM (Arena)*],
  [Default (encolado, 1000 iters)], [0.9620 ms], [133 059.6], [2.3829 MiB],
  [`--vram-mb 64` (tope duro, 1000 iters)], [0.7875 ms], [162 535.3], [2.3829 MiB],
  [`--sync-each-iter` (300 iters)], [1.2139 ms], [105 441.0], [2.3829 MiB],
  [`--no-dx` (sin `grad_x`, 300 iters)], [0.7896 ms], [162 117.0], [2.1329 MiB],
)

*Verificación de fugas:* En todas las corridas, `VramArena` mantuvo `18 → 18` asignaciones (`live_bytes = peak_bytes = 2 498 640` bytes, 0 asignaciones nuevas en el loop).

= Comparativa de entrenamiento (`TinyStories` 3.1 MiB)

Entrenamiento end-to-end sobre `tinystories_3m.txt` (`vocab=4096`, `seq_len=128`, `--vram-mb 512`):

#table(
  columns: (1.2fr, 0.95fr, 0.95fr, 0.95fr, 1fr),
  inset: 5pt,
  stroke: 0.4pt + luma(190),
  fill: (_, row) => if row == 0 { rgb("#e9eff6") } else { none },
  [*Métrica*], [*LoRA (1k)*], [*FULL-FT (1k)*], [*FULL-FT (1 ep)*], [*LoRA FT (base 1ep)*],
  [Params entrenables], [182 272], [5 427 456], [5 427 456], [182 272],
  [Pasos / LR], [1000 / `3e-3`], [1000 / `3e-3`], [4973 / `1e-3`], [300 / `1e-3`],
  [Loss (inicio → fin)], [8.315 → 5.639], [8.315 → 5.134], [8.315 → 3.016], [4.854 → 4.968],
  [Loss mínima vista], [5.419 (p.500)], [4.730 (p.500)], [3.016 (p.4973)], [3.940 (p.100)],
  [Tiempo total], [24.73 s], [39.77 s], [198.46 s], [*7.51 s*],
  [Throughput (`train`)], [*5 175.9 tok/s*], [3 218.8 tok/s], [3 207.4 tok/s], [*5 113.9 tok/s*],
  [VRAM pico (`VramArena`)], [*50.40 MiB*], [110.43 MiB], [110.43 MiB], [*50.40 MiB*],
  [Buffers en arena], [520 → 520], [625 → 625], [625 → 625], [520 → 520],
  [Tamaño checkpoint], [*22.14 MiB*], [62.17 MiB], [62.17 MiB], [*22.14 MiB*],
)

= Rendimiento de inferencia: Sin KV-cache vs. Con KV-cache (`1.00 MiB`)

Comparativa directa de generación autoregresiva sobre la RX 460:

#table(
  columns: (1.55fr, 0.7fr, 0.9fr, 0.9fr, 0.95fr, 0.7fr),
  inset: 5pt,
  stroke: 0.4pt + luma(190),
  fill: (_, row) => if row == 0 { rgb("#e9eff6") } else { none },
  [*Escenario*], [*Prompt*], [*Sin KV-cache*], [*Con KV (decode)*], [*Con KV (total)*], [*Speedup*],
  [`tinystories_full_1ep.ckpt` (T=0.8)], [4 tok], [10.20 ms (`98.0 t/s`)], [*4.71 ms (`212.1 t/s`)*], [4.96 ms (`201.7 t/s`)], [*2.16×*],
  [`model.ckpt` + RAG `README.md`], [86→89 tok], [29.13 ms (`34.3 t/s`)], [*4.59 ms (`217.9 t/s`)*], [5.50 ms (`182.0 t/s`)], [*6.35×*],
)

*Desglose de prefill con KV-cache (`1.00 MiB` fijos en `VramArena`):*
- `tinystories_full_1ep.ckpt`: 1 pasada · 4 tokens · `15.60 ms` (`3.90 ms/tok` · `256.4 tok/s`).
- `model.ckpt` + RAG `README.md`: 1 pasada · 89 tokens · `19.57 ms` (`0.22 ms/tok` · `4 548.2 tok/s`).

= Conclusiones clave
- *Eficiencia de LoRA:* Tanto desde cero (`5 175.9 tok/s`) como con `--base-checkpoint` (`5 113.9 tok/s`), LoRA entrega *~60% más throughput* que `FULL-FT` (`3 218.8 tok/s`) y reduce la VRAM pico en *54.4%* (`50.40` vs `110.43 MiB`).
- *Impacto del KV-cache:* Por solo `1.00 MiB` pre-alocados en `VramArena`, el decode con RAG de 89 tokens pasa de `29.13 ms/tok` (`34.3 tok/s`) a `4.59 ms/tok` (`217.9 tok/s`), una mejora de *6.35×* con equivalencia numérica exacta (`token_ids` idénticos con `--seed 42`).
- *Estabilidad de memoria:* Cero asignaciones dinámicas en el loop tanto en entrenamiento (`520 → 520` en LoRA, `625 → 625` en `FULL-FT`) como en inferencia incremental (`prefill` + `decode_step`).
- *Convergencia y calidad:* Partir de `tinystories_full_1ep.ckpt` con `--base-checkpoint` baja la loss inicial de `8.315` a `4.854` (mínimo `3.940` en paso 100) y mantiene continuidad sintáctica del dominio.
