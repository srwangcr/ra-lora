//! # RA-LoRA App · API local mínima (axum)
//!
//! API HTTP local **desacoplada del motor** (`ra-lora-app` no depende de
//! `ra-lora-engine` ni de `wgpu`). El motor se conecta implementando el trait
//! [`TelemetryProvider`]; este crate expone:
//!
//! * `GET  /health` — estado del servicio.
//! * `GET  /api/vram` — instantánea de VRAM (presupuesto, uso, pico, buffers).
//! * `GET  /api/metrics/loss?limit=N` — últimas `N` pérdidas registradas.
//! * `GET  /api/documents` — documentos RAG indexados.
//! * `GET  /api/documents/{id}` — resumen de un documento.
//! * `POST /api/documents` — inserta o reemplaza un documento (`{id,title,text}`).
//! * `DELETE /api/documents/{id}` — elimina un documento.
//! * `POST /api/search` — búsqueda híbrida BM25 + coseno (`{query, top_k}`).
//!
//! El índice RAG se protege con un `Mutex` (sección crítica corta y en CPU);
//! para el modo de demostración se incluye [`DemoTelemetry`], que **simula**
//! métricas y lo indica con `"source": "demo-simulado"`.
//!
//! Para el motor real se incluye [`AtomicTelemetry`]: un proveedor
//! **lock-free** (atomics + anillo de puntos de pérdida con seqlock por slot)
//! que el hilo de entrenamiento actualiza sin bloquearse ni asignar memoria.
//! [`spawn_server`] levanta la API en un hilo dedicado con shutdown limpio.
//!
//! ## Ejemplo
//!
//! ```
//! use std::sync::Arc;
//! use ra_lora_app::{router, AppState, DemoTelemetry};
//!
//! let state = AppState::new(Arc::new(DemoTelemetry::new()));
//! let app = router(state);
//! # let _ = app;
//! ```

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use ra_lora_rag::{DocumentSummary, IndexStats, MemoryIndex, SearchHit};
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Telemetría (contrato con el motor, sin dependencia de wgpu)
// ---------------------------------------------------------------------------

/// Instantánea del estado de VRAM reportada por el motor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VramSnapshot {
    /// Origen de los datos: `"motor"`, `"demo-simulado"` o `"sin-motor"`.
    pub source: String,
    pub budget_bytes: u64,
    pub live_bytes: u64,
    pub peak_bytes: u64,
    pub budget_mib: f64,
    pub live_mib: f64,
    pub peak_mib: f64,
    /// Porcentaje del presupuesto ocupado por `live_bytes` (0–100).
    pub usage_pct: f64,
    pub allocations: u64,
    pub live_buffers: u64,
}

impl VramSnapshot {
    /// Construye la instantánea normalizando las unidades MiB.
    pub fn from_bytes(
        source: impl Into<String>,
        budget_bytes: u64,
        live_bytes: u64,
        peak_bytes: u64,
        allocations: u64,
        live_buffers: u64,
    ) -> Self {
        const MIB: f64 = 1024.0 * 1024.0;
        let usage_pct = if budget_bytes > 0 {
            live_bytes as f64 / budget_bytes as f64 * 100.0
        } else {
            0.0
        };
        Self {
            source: source.into(),
            budget_bytes,
            live_bytes,
            peak_bytes,
            budget_mib: budget_bytes as f64 / MIB,
            live_mib: live_bytes as f64 / MIB,
            peak_mib: peak_bytes as f64 / MIB,
            usage_pct,
            allocations,
            live_buffers,
        }
    }
}

/// Punto de la serie de pérdida de entrenamiento.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LossPoint {
    pub step: u64,
    /// Pérdida (p. ej. MSE).
    pub loss: f64,
    /// Learning rate efectivo en ese paso, si se conoce.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lr: Option<f64>,
    /// Throughput de ese paso, si se conoce.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens_per_s: Option<f64>,
    /// Marca de tiempo UNIX (ms) del registro.
    pub timestamp_ms: u64,
    /// `"motor"` o `"demo-simulado"`.
    pub source: String,
}

/// Contrato que implementa el motor (o un adaptador) para exponer su estado.
pub trait TelemetryProvider: Send + Sync + 'static {
    /// Estado actual de la arena de VRAM.
    fn vram(&self) -> VramSnapshot;
    /// Últimas `limit` pérdidas registradas, en orden cronológico ascendente.
    fn loss_series(&self, limit: usize) -> Vec<LossPoint>;
}

/// Proveedor neutro cuando el motor no está conectado: todo a cero y
/// `source = "sin-motor"`.
#[derive(Debug, Default)]
pub struct NullTelemetry;

impl TelemetryProvider for NullTelemetry {
    fn vram(&self) -> VramSnapshot {
        VramSnapshot::from_bytes("sin-motor", 0, 0, 0, 0, 0)
    }

    fn loss_series(&self, _limit: usize) -> Vec<LossPoint> {
        Vec::new()
    }
}

/// Telemetría **simulada** para `ra-lora-app --demo` (sin GPU ni motor).
///
/// Mantiene una serie sintética de pérdida decreciente y un uso de VRAM
/// sintético. Todos los datos llevan `source = "demo-simulado"` para que nunca
/// se confundan con mediciones reales.
pub struct DemoTelemetry {
    step: AtomicU64,
    history: Mutex<VecDeque<LossPoint>>,
}

impl DemoTelemetry {
    pub fn new() -> Self {
        let mut history = VecDeque::new();
        let now = now_ms();
        for step in 1..=32u64 {
            history.push_back(demo_point(step, now));
        }
        Self {
            step: AtomicU64::new(32),
            history: Mutex::new(history),
        }
    }

    fn advance(&self) -> LossPoint {
        let step = self.step.fetch_add(1, Ordering::Relaxed) + 1;
        let p = demo_point(step, now_ms());
        let mut hist = self.history.lock().expect("mutex de historial envenenado");
        hist.push_back(p.clone());
        while hist.len() > 2000 {
            hist.pop_front();
        }
        p
    }

    fn current_step(&self) -> u64 {
        self.step.load(Ordering::Relaxed)
    }
}

impl Default for DemoTelemetry {
    fn default() -> Self {
        Self::new()
    }
}

fn demo_point(step: u64, timestamp_ms: u64) -> LossPoint {
    let s = step as f64;
    let loss = 0.92 * (-s / 55.0).exp() + 0.08 + 0.012 * (s * 0.37).sin();
    LossPoint {
        step,
        loss: (loss * 1e6).round() / 1e6,
        lr: Some(1e-3 * (1.0 / (1.0 + s / 400.0))),
        tokens_per_s: Some(86_000.0 + 1800.0 * (s * 0.11).cos()),
        timestamp_ms,
        source: "demo-simulado".into(),
    }
}

impl TelemetryProvider for DemoTelemetry {
    fn vram(&self) -> VramSnapshot {
        let step = self.current_step();
        let live = 2_498_640u64 + (step % 24) * 1024;
        let peak = live + 65_536;
        VramSnapshot::from_bytes("demo-simulado", 2_457 * 1024 * 1024, live, peak, 18, 18)
    }

    fn loss_series(&self, limit: usize) -> Vec<LossPoint> {
        self.advance();
        let hist = self.history.lock().expect("mutex de historial envenenado");
        let limit = limit.max(1);
        let skip = hist.len().saturating_sub(limit);
        hist.iter().skip(skip).cloned().collect()
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Telemetría real lock-free (atomics + anillo con seqlock)
// ---------------------------------------------------------------------------

/// Capacidad del anillo de puntos de pérdida de [`AtomicTelemetry`].
pub const LOSS_RING_CAPACITY: usize = 4096;

/// Un punto del anillo. `seq` implementa un seqlock: impar = escritura en
/// curso, par = contenido estable. El escritor es el hilo de entrenamiento.
#[derive(Debug)]
struct LossSlot {
    seq: AtomicU64,
    step: AtomicU64,
    loss_bits: AtomicU64,
    lr_bits: AtomicU64,
    tokens_bits: AtomicU64,
    timestamp_ms: AtomicU64,
}

impl LossSlot {
    fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            step: AtomicU64::new(0),
            loss_bits: AtomicU64::new(0),
            lr_bits: AtomicU64::new(f64::NAN.to_bits()),
            tokens_bits: AtomicU64::new(f64::NAN.to_bits()),
            timestamp_ms: AtomicU64::new(0),
        }
    }

    fn write(&self, point: &LossPoint, lr: Option<f64>, tokens_per_s: Option<f64>) {
        // Seqlock: sólo hay un escritor (hilo de entrenamiento). Las escrituras
        // son stores atómicos relajados; los Release/Acquire publican el dato.
        let seq = self.seq.load(Ordering::Relaxed);
        self.seq.store(seq + 1, Ordering::Release);
        std::sync::atomic::fence(Ordering::Release);
        self.step.store(point.step, Ordering::Relaxed);
        self.loss_bits.store(point.loss.to_bits(), Ordering::Relaxed);
        self.lr_bits
            .store(lr.unwrap_or(f64::NAN).to_bits(), Ordering::Relaxed);
        self.tokens_bits.store(
            tokens_per_s.unwrap_or(f64::NAN).to_bits(),
            Ordering::Relaxed,
        );
        self.timestamp_ms
            .store(point.timestamp_ms, Ordering::Relaxed);
        self.seq.store(seq + 2, Ordering::Release);
    }

    fn try_read(&self) -> Option<LossPoint> {
        for _ in 0..32 {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 & 1 == 1 {
                std::hint::spin_loop();
                continue;
            }
            if s1 == 0 {
                return None;
            }
            let step = self.step.load(Ordering::Relaxed);
            let loss = f64::from_bits(self.loss_bits.load(Ordering::Relaxed));
            let lr_bits = self.lr_bits.load(Ordering::Relaxed);
            let tokens_bits = self.tokens_bits.load(Ordering::Relaxed);
            let timestamp_ms = self.timestamp_ms.load(Ordering::Relaxed);
            std::sync::atomic::fence(Ordering::Acquire);
            if self.seq.load(Ordering::Acquire) != s1 {
                continue;
            }
            let opt = |bits: u64| -> Option<f64> {
                let v = f64::from_bits(bits);
                if v.is_nan() {
                    None
                } else {
                    Some(v)
                }
            };
            return Some(LossPoint {
                step,
                loss,
                lr: opt(lr_bits),
                tokens_per_s: opt(tokens_bits),
                timestamp_ms,
                source: "motor".into(),
            });
        }
        None
    }
}

/// Telemetría real del motor: escritura lock-free en el hilo de entrenamiento
/// (`fetch_add`/stores atómicos, sin `Mutex` ni asignaciones) y lectura desde
/// los handlers HTTP.
pub struct AtomicTelemetry {
    budget_bytes: AtomicU64,
    live_bytes: AtomicU64,
    peak_bytes: AtomicU64,
    allocations: AtomicU64,
    live_buffers: AtomicU64,
    /// Número total de puntos reservados (uno por llamada a `record_loss`).
    next: AtomicU64,
    slots: Vec<LossSlot>,
}

impl std::fmt::Debug for AtomicTelemetry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AtomicTelemetry")
            .field("budget_bytes", &self.budget_bytes.load(Ordering::Relaxed))
            .field("live_bytes", &self.live_bytes.load(Ordering::Relaxed))
            .field("peak_bytes", &self.peak_bytes.load(Ordering::Relaxed))
            .field("next", &self.next.load(Ordering::Relaxed))
            .finish()
    }
}

impl AtomicTelemetry {
    pub fn new() -> Self {
        Self {
            budget_bytes: AtomicU64::new(0),
            live_bytes: AtomicU64::new(0),
            peak_bytes: AtomicU64::new(0),
            allocations: AtomicU64::new(0),
            live_buffers: AtomicU64::new(0),
            next: AtomicU64::new(0),
            slots: (0..LOSS_RING_CAPACITY).map(|_| LossSlot::new()).collect(),
        }
    }

    /// Publica la contabilidad de la arena (`ArenaStats` en bytes). Stores
    /// atómicos, sin locks; se puede llamar en cada paso o sólo al cambiar.
    pub fn update_vram(
        &self,
        budget_bytes: u64,
        live_bytes: u64,
        peak_bytes: u64,
        allocations: u64,
        live_buffers: u64,
    ) {
        self.budget_bytes.store(budget_bytes, Ordering::Relaxed);
        self.live_bytes.store(live_bytes, Ordering::Relaxed);
        self.peak_bytes.store(peak_bytes, Ordering::Relaxed);
        self.allocations.store(allocations, Ordering::Relaxed);
        self.live_buffers.store(live_buffers, Ordering::Relaxed);
    }

    /// Registra un punto de pérdida (sin alocar; sobrescribe el slot más
    /// antiguo al dar la vuelta al anillo).
    pub fn record_loss(
        &self,
        step: u64,
        loss: f64,
        lr: Option<f64>,
        tokens_per_s: Option<f64>,
    ) {
        let timestamp_ms = now_ms();
        let point = LossPoint {
            step,
            loss,
            lr: None,
            tokens_per_s: None,
            timestamp_ms,
            source: "motor".into(),
        };
        let n = self.next.fetch_add(1, Ordering::Relaxed);
        let slot = &self.slots[(n % LOSS_RING_CAPACITY as u64) as usize];
        slot.write(&point, lr, tokens_per_s);
    }

    /// Número total de puntos registrados desde la creación.
    pub fn points_recorded(&self) -> u64 {
        self.next.load(Ordering::Acquire)
    }
}

impl Default for AtomicTelemetry {
    fn default() -> Self {
        Self::new()
    }
}

impl TelemetryProvider for AtomicTelemetry {
    fn vram(&self) -> VramSnapshot {
        VramSnapshot::from_bytes(
            "motor",
            self.budget_bytes.load(Ordering::Acquire),
            self.live_bytes.load(Ordering::Acquire),
            self.peak_bytes.load(Ordering::Acquire),
            self.allocations.load(Ordering::Acquire),
            self.live_buffers.load(Ordering::Acquire),
        )
    }

    fn loss_series(&self, limit: usize) -> Vec<LossPoint> {
        let limit = limit.min(LOSS_RING_CAPACITY);
        if limit == 0 {
            return Vec::new();
        }
        let next = self.next.load(Ordering::Acquire);
        let start = next.saturating_sub(limit as u64);
        let mut out = Vec::with_capacity((next - start) as usize);
        for i in start..next {
            let slot = &self.slots[(i % LOSS_RING_CAPACITY as u64) as usize];
            if let Some(p) = slot.try_read() {
                out.push(p);
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Servidor HTTP en hilo dedicado
// ---------------------------------------------------------------------------

/// Handle del servidor API levantado por [`spawn_server`]. Al hacer `shutdown`
/// (o `drop`) se envía la señal de apagado y se une el hilo.
pub struct ApiServer {
    addr: std::net::SocketAddr,
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl ApiServer {
    /// Dirección real de escucha (útil con puerto 0).
    pub fn local_addr(&self) -> std::net::SocketAddr {
        self.addr
    }

    /// Apaga el servidor de forma ordenada y espera al hilo.
    pub fn shutdown(mut self) {
        self.stop();
    }

    fn stop(&mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for ApiServer {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Levanta la API axum en un hilo dedicado (runtime tokio current-thread) y
/// devuelve el handle cuando el socket ya está escuchando.
pub fn spawn_server(state: AppState, addr: std::net::SocketAddr) -> std::io::Result<ApiServer> {
    let listener = std::net::TcpListener::bind(addr)?;
    listener.set_nonblocking(true)?;
    let local_addr = listener.local_addr()?;
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();

    let join = std::thread::Builder::new()
        .name("ra-lora-api".into())
        .spawn(move || {
            let rt = match tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                Ok(rt) => rt,
                Err(e) => {
                    eprintln!("ra-lora-api: no se pudo crear el runtime tokio: {e}");
                    return;
                }
            };
            rt.block_on(async move {
                let listener = match tokio::net::TcpListener::from_std(listener) {
                    Ok(l) => l,
                    Err(e) => {
                        eprintln!("ra-lora-api: listener inválido: {e}");
                        return;
                    }
                };
                let app = router(state);
                if let Err(e) = axum::serve(listener, app)
                    .with_graceful_shutdown(async move {
                        let _ = rx.await;
                    })
                    .await
                {
                    eprintln!("ra-lora-api: error del servidor: {e}");
                }
            });
        })?;

    Ok(ApiServer {
        addr: local_addr,
        shutdown: Some(tx),
        join: Some(join),
    })
}

// ---------------------------------------------------------------------------
// Estado de la aplicación
// ---------------------------------------------------------------------------

struct Inner {
    telemetry: Arc<dyn TelemetryProvider>,
    rag: Mutex<MemoryIndex>,
}

/// Estado compartido por los handlers (clonable y barato: `Arc`).
#[derive(Clone)]
pub struct AppState {
    inner: Arc<Inner>,
}

impl AppState {
    /// Crea el estado con un proveedor de telemetría y un índice RAG vacío
    /// (configuración por defecto).
    pub fn new(telemetry: Arc<dyn TelemetryProvider>) -> Self {
        Self::with_index(telemetry, MemoryIndex::with_default_config())
    }

    /// Crea el estado con un índice RAG ya poblado.
    pub fn with_index(telemetry: Arc<dyn TelemetryProvider>, rag: MemoryIndex) -> Self {
        Self {
            inner: Arc::new(Inner {
                telemetry,
                rag: Mutex::new(rag),
            }),
        }
    }

    /// Estado en modo demostración con telemetría simulada.
    pub fn demo() -> Self {
        Self::new(Arc::new(DemoTelemetry::new()))
    }

    /// Estado sin motor conectado y con índice vacío.
    pub fn offline() -> Self {
        Self::new(Arc::new(NullTelemetry))
    }

    pub fn telemetry(&self) -> &Arc<dyn TelemetryProvider> {
        &self.inner.telemetry
    }
}

// ---------------------------------------------------------------------------
// Errores de la API
// ---------------------------------------------------------------------------

/// Error HTTP con cuerpo JSON `{"error": "...", "kind": "..."}`.
#[derive(Debug)]
pub struct ApiError {
    pub status: StatusCode,
    pub kind: &'static str,
    pub message: String,
}

impl ApiError {
    fn new(status: StatusCode, kind: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            kind,
            message: message.into(),
        }
    }

    fn bad_request(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, "bad_request", message)
    }

    fn not_found(message: impl Into<String>) -> Self {
        Self::new(StatusCode::NOT_FOUND, "not_found", message)
    }

    fn internal(message: impl Into<String>) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, "internal", message)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = serde_json::json!({
            "error": self.message,
            "kind": self.kind,
        });
        (self.status, Json(body)).into_response()
    }
}

// ---------------------------------------------------------------------------
// DTOs
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub struct LossQuery {
    pub limit: Option<usize>,
}

#[derive(Debug, Serialize)]
pub struct LossSeriesResponse {
    pub source: String,
    pub count: usize,
    pub points: Vec<LossPoint>,
}

#[derive(Debug, Serialize)]
pub struct DocumentsResponse {
    pub count: usize,
    pub stats: IndexStats,
    pub documents: Vec<DocumentSummary>,
}

#[derive(Debug, Deserialize)]
pub struct UpsertDocumentRequest {
    pub id: String,
    #[serde(default)]
    pub title: Option<String>,
    pub text: String,
}

#[derive(Debug, Serialize)]
pub struct UpsertDocumentResponse {
    pub id: String,
    pub title: Option<String>,
    pub chars: usize,
    pub words: usize,
    pub chunks: usize,
    pub replaced: bool,
    pub source: &'static str,
}

#[derive(Debug, Deserialize)]
pub struct SearchRequest {
    pub query: String,
    #[serde(default)]
    pub top_k: Option<usize>,
}

#[derive(Debug, Serialize)]
pub struct SearchResponse {
    pub query: String,
    pub alpha: f32,
    pub count: usize,
    pub hits: Vec<SearchHit>,
}

// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

async fn health() -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "status": "ok",
        "service": "ra-lora-app",
        "version": env!("CARGO_PKG_VERSION"),
    }))
}

async fn get_vram(State(state): State<AppState>) -> Json<VramSnapshot> {
    Json(state.inner.telemetry.vram())
}

async fn get_loss_metrics(
    State(state): State<AppState>,
    Query(q): Query<LossQuery>,
) -> Result<Json<LossSeriesResponse>, ApiError> {
    let limit = q.limit.unwrap_or(100);
    if limit == 0 || limit > 5000 {
        return Err(ApiError::bad_request("limit debe estar entre 1 y 5000"));
    }
    let points = state.inner.telemetry.loss_series(limit);
    let source = points
        .first()
        .map(|p| p.source.clone())
        .unwrap_or_else(|| "sin-datos".to_string());
    Ok(Json(LossSeriesResponse {
        source,
        count: points.len(),
        points,
    }))
}

async fn list_documents(
    State(state): State<AppState>,
) -> Result<Json<DocumentsResponse>, ApiError> {
    let rag = state
        .inner
        .rag
        .lock()
        .map_err(|_| ApiError::internal("índice RAG bloqueado"))?;
    Ok(Json(DocumentsResponse {
        count: rag.len(),
        stats: rag.stats(),
        documents: rag.documents(),
    }))
}

async fn get_document(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<DocumentSummary>, ApiError> {
    let rag = state
        .inner
        .rag
        .lock()
        .map_err(|_| ApiError::internal("índice RAG bloqueado"))?;
    rag.document(&id)
        .map(Json)
        .ok_or_else(|| ApiError::not_found(format!("documento '{id}' no encontrado")))
}

async fn post_document(
    State(state): State<AppState>,
    Json(req): Json<UpsertDocumentRequest>,
) -> Result<impl IntoResponse, ApiError> {
    if req.id.trim().is_empty() {
        return Err(ApiError::bad_request("el campo 'id' es obligatorio"));
    }
    if req.text.trim().is_empty() {
        return Err(ApiError::bad_request(
            "el campo 'text' no puede estar vacío",
        ));
    }
    let mut rag = state
        .inner
        .rag
        .lock()
        .map_err(|_| ApiError::internal("índice RAG bloqueado"))?;
    let up = rag
        .upsert_document(req.id.trim(), req.title, &req.text)
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    let status = if up.replaced {
        StatusCode::OK
    } else {
        StatusCode::CREATED
    };
    Ok((
        status,
        Json(UpsertDocumentResponse {
            id: up.id,
            title: up.title,
            chars: up.chars,
            words: up.words,
            chunks: up.chunks,
            replaced: up.replaced,
            source: "cpu-rag",
        }),
    ))
}

async fn delete_document(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<StatusCode, ApiError> {
    let mut rag = state
        .inner
        .rag
        .lock()
        .map_err(|_| ApiError::internal("índice RAG bloqueado"))?;
    if rag.remove_document(&id) {
        Ok(StatusCode::NO_CONTENT)
    } else {
        Err(ApiError::not_found(format!(
            "documento '{id}' no encontrado"
        )))
    }
}

async fn post_search(
    State(state): State<AppState>,
    Json(req): Json<SearchRequest>,
) -> Result<Json<SearchResponse>, ApiError> {
    if req.query.trim().is_empty() {
        return Err(ApiError::bad_request(
            "el campo 'query' no puede estar vacío",
        ));
    }
    let top_k = req.top_k.unwrap_or(5);
    if top_k == 0 || top_k > 100 {
        return Err(ApiError::bad_request("top_k debe estar entre 1 y 100"));
    }
    let rag = state
        .inner
        .rag
        .lock()
        .map_err(|_| ApiError::internal("índice RAG bloqueado"))?;
    let hits = rag.search(&req.query, top_k);
    Ok(Json(SearchResponse {
        query: req.query,
        alpha: rag.config().alpha,
        count: hits.len(),
        hits,
    }))
}

// ---------------------------------------------------------------------------
// Router
// ---------------------------------------------------------------------------

/// Construye el router axum con todas las rutas de la API local.
pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/api/vram", get(get_vram))
        .route("/api/metrics/loss", get(get_loss_metrics))
        .route("/api/documents", get(list_documents).post(post_document))
        .route(
            "/api/documents/{id}",
            get(get_document).delete(delete_document),
        )
        .route("/api/search", post(post_search))
        .with_state(state)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::{Method, Request};
    use tower::ServiceExt;

    async fn send(app: &Router, req: Request<Body>) -> (StatusCode, serde_json::Value) {
        let resp = app.clone().oneshot(req).await.unwrap();
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let json = if bytes.is_empty() {
            serde_json::json!(null)
        } else {
            serde_json::from_slice(&bytes).unwrap()
        };
        (status, json)
    }

    fn req(method: Method, uri: &str, body: Option<serde_json::Value>) -> Request<Body> {
        let mut b = Request::builder().method(method).uri(uri);
        let body = match body {
            Some(v) => {
                b = b.header("content-type", "application/json");
                Body::from(v.to_string())
            }
            None => Body::empty(),
        };
        b.body(body).unwrap()
    }

    #[tokio::test]
    async fn health_vram_and_loss_metrics() {
        let app = router(AppState::demo());

        let (status, body) = send(&app, req(Method::GET, "/health", None)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["status"], "ok");
        assert_eq!(body["service"], "ra-lora-app");

        let (status, body) = send(&app, req(Method::GET, "/api/vram", None)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["source"], "demo-simulado");
        assert!(body["budget_mib"].as_f64().unwrap() > 0.0);
        assert!(body["usage_pct"].as_f64().unwrap() >= 0.0);

        let (status, body) = send(&app, req(Method::GET, "/api/metrics/loss?limit=5", None)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["count"], 5);
        assert_eq!(body["source"], "demo-simulado");
        let pts = body["points"].as_array().unwrap();
        assert_eq!(pts.len(), 5);
        // Serie creciente en step.
        for w in pts.windows(2) {
            assert!(w[0]["step"].as_u64().unwrap() < w[1]["step"].as_u64().unwrap());
        }

        // Límite inválido → 400 con JSON de error.
        let (status, body) = send(&app, req(Method::GET, "/api/metrics/loss?limit=0", None)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["kind"], "bad_request");
    }

    #[tokio::test]
    async fn offline_state_reports_no_motor() {
        let app = router(AppState::offline());
        let (status, body) = send(&app, req(Method::GET, "/api/vram", None)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["source"], "sin-motor");
        assert_eq!(body["live_bytes"], 0);
        let (status, body) = send(&app, req(Method::GET, "/api/metrics/loss", None)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["count"], 0);
    }

    #[tokio::test]
    async fn documents_crud_and_hybrid_search() {
        let app = router(AppState::offline());

        // POST crear
        let (status, body) = send(
            &app,
            req(
                Method::POST,
                "/api/documents",
                Some(serde_json::json!({
                    "id": "gpu",
                    "title": "GPU legacy",
                    "text": "RA-LoRA entrena adaptadores LoRA sobre Vulkan y WGSL en GPUs legacy."
                })),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED);
        assert_eq!(body["id"], "gpu");
        assert_eq!(body["replaced"], false);
        assert_eq!(body["chunks"], 1);

        // POST crear otro
        let (status, _) = send(
            &app,
            req(
                Method::POST,
                "/api/documents",
                Some(serde_json::json!({
                    "id": "cocina",
                    "text": "Receta de tortilla de patatas con huevo y cebolla."
                })),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED);

        // POST reemplazar → 200
        let (status, body) = send(
            &app,
            req(
                Method::POST,
                "/api/documents",
                Some(serde_json::json!({
                    "id": "gpu",
                    "title": "GPU legacy (v2)",
                    "text": "RA-LoRA entrena adaptadores LoRA sobre Vulkan y WGSL en GPUs legacy. Usa compute shaders."
                })),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["replaced"], true);

        // GET lista
        let (status, body) = send(&app, req(Method::GET, "/api/documents", None)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["count"], 2);
        assert_eq!(body["stats"]["documents"], 2);
        let ids: Vec<&str> = body["documents"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d["id"].as_str().unwrap())
            .collect();
        assert_eq!(ids, vec!["cocina", "gpu"]);

        // GET por id
        let (status, body) = send(&app, req(Method::GET, "/api/documents/gpu", None)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["title"], "GPU legacy (v2)");

        // POST búsqueda
        let (status, body) = send(
            &app,
            req(
                Method::POST,
                "/api/search",
                Some(serde_json::json!({"query": "compute shaders vulkan lora", "top_k": 3})),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["query"], "compute shaders vulkan lora");
        assert_eq!(body["hits"][0]["doc_id"], "gpu");
        assert!(body["hits"][0]["score"].as_f64().unwrap() > 0.0);

        // GET inexistente → 404
        let (status, body) = send(&app, req(Method::GET, "/api/documents/nope", None)).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(body["kind"], "not_found");

        // DELETE
        let (status, body) = send(&app, req(Method::DELETE, "/api/documents/cocina", None)).await;
        assert_eq!(status, StatusCode::NO_CONTENT);
        assert_eq!(body, serde_json::Value::Null);
        let (status, _) = send(&app, req(Method::DELETE, "/api/documents/cocina", None)).await;
        assert_eq!(status, StatusCode::NOT_FOUND);

        // Validaciones de entrada
        let (status, body) = send(
            &app,
            req(
                Method::POST,
                "/api/documents",
                Some(serde_json::json!({"id": "x", "text": "  "})),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["kind"], "bad_request");
        let (status, _) = send(
            &app,
            req(
                Method::POST,
                "/api/search",
                Some(serde_json::json!({"query": "  "})),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let (status, _) = send(
            &app,
            req(
                Method::POST,
                "/api/search",
                Some(serde_json::json!({"query": "gpu", "top_k": 0})),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn custom_telemetry_provider_is_used() {
        struct Fixed;
        impl TelemetryProvider for Fixed {
            fn vram(&self) -> VramSnapshot {
                VramSnapshot::from_bytes(
                    "motor",
                    64 * 1024 * 1024,
                    1 * 1024 * 1024,
                    2 * 1024 * 1024,
                    18,
                    18,
                )
            }
            fn loss_series(&self, limit: usize) -> Vec<LossPoint> {
                vec![LossPoint {
                    step: 7,
                    loss: 0.25,
                    lr: Some(1e-3),
                    tokens_per_s: Some(1000.0),
                    timestamp_ms: 0,
                    source: "motor".into(),
                }]
                .into_iter()
                .take(limit)
                .collect()
            }
        }
        let app = router(AppState::new(Arc::new(Fixed)));
        let (_, body) = send(&app, req(Method::GET, "/api/vram", None)).await;
        assert_eq!(body["source"], "motor");
        assert_eq!(body["budget_mib"], 64.0);
        assert_eq!(body["live_mib"], 1.0);
        let (_, body) = send(&app, req(Method::GET, "/api/metrics/loss?limit=10", None)).await;
        assert_eq!(body["count"], 1);
        assert_eq!(body["points"][0]["loss"], 0.25);
    }

    #[test]
    fn atomic_telemetry_ring_and_snapshot() {
        let t = AtomicTelemetry::new();
        t.update_vram(64 << 20, 8 << 20, 12 << 20, 42, 17);
        let snap = t.vram();
        assert_eq!(snap.source, "motor");
        assert_eq!(snap.budget_bytes, 64 << 20);
        assert_eq!(snap.live_bytes, 8 << 20);
        assert_eq!(snap.peak_bytes, 12 << 20);
        assert_eq!(snap.allocations, 42);
        assert_eq!(snap.live_buffers, 17);
        assert!((snap.budget_mib - 64.0).abs() < 1e-9);
        assert!((snap.usage_pct - 12.5).abs() < 1e-9);

        assert!(t.loss_series(10).is_empty());
        for step in 1..=5u64 {
            t.record_loss(
                step,
                1.0 / step as f64,
                Some(3e-3),
                if step == 5 { None } else { Some(100.0) },
            );
        }
        let last = t.loss_series(3);
        assert_eq!(last.len(), 3);
        assert_eq!(last[0].step, 3);
        assert_eq!(last[1].step, 4);
        assert_eq!(last[2].step, 5);
        assert_eq!(last[0].source, "motor");
        assert!((last[0].loss - 1.0 / 3.0).abs() < 1e-12);
        assert_eq!(last[0].lr, Some(3e-3));
        assert_eq!(last[0].tokens_per_s, Some(100.0));
        assert_eq!(last[2].tokens_per_s, None);
        assert!(last[0].timestamp_ms > 0);
        assert!(t.loss_series(0).is_empty());

        // Vuelta completa del anillo: quedan los últimos LOSS_RING_CAPACITY.
        for step in 6..=(LOSS_RING_CAPACITY as u64 + 100) {
            t.record_loss(step, 0.5, None, None);
        }
        let all = t.loss_series(usize::MAX);
        assert_eq!(all.len(), LOSS_RING_CAPACITY);
        assert_eq!(all[0].step, 101);
        assert_eq!(all.last().unwrap().step, LOSS_RING_CAPACITY as u64 + 100);
        assert_eq!(all.last().unwrap().lr, None);

        // La API usa el proveedor real.
        let state = AppState::new(Arc::new(t));
        let app = router(state);
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let (_, body) = send(&app, req(Method::GET, "/api/vram", None)).await;
            assert_eq!(body["source"], "motor");
            assert_eq!(body["allocations"], 42);
            let (_, body) =
                send(&app, req(Method::GET, "/api/metrics/loss?limit=2", None)).await;
            assert_eq!(body["source"], "motor");
            assert_eq!(body["count"], 2);
            assert_eq!(
                body["points"][1]["step"],
                LOSS_RING_CAPACITY as u64 + 100
            );
        });
    }

    #[test]
    fn spawn_server_serves_real_telemetry_over_http() {
        use std::io::{Read, Write};
        use std::net::TcpStream;

        fn get(addr: std::net::SocketAddr, path: &str) -> (u16, serde_json::Value) {
            let mut stream = TcpStream::connect(addr).unwrap();
            write!(
                stream,
                "GET {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"
            )
            .unwrap();
            let mut raw = String::new();
            stream.read_to_string(&mut raw).unwrap();
            let (head, body) = raw.split_once("\r\n\r\n").unwrap();
            let status: u16 = head.split_whitespace().nth(1).unwrap().parse().unwrap();
            // axum puede usar Transfer-Encoding: chunked; decodificarlo simple.
            let json_text = if head.to_ascii_lowercase().contains("transfer-encoding: chunked") {
                let mut out = String::new();
                let mut rest = body;
                while let Some((size_line, tail)) = rest.split_once("\r\n") {
                    let size = usize::from_str_radix(size_line.trim(), 16).unwrap();
                    if size == 0 {
                        break;
                    }
                    out.push_str(&tail[..size]);
                    rest = &tail[size + 2..];
                }
                out
            } else {
                body.to_string()
            };
            (status, serde_json::from_str(&json_text).unwrap())
        }

        let telemetry = Arc::new(AtomicTelemetry::new());
        telemetry.update_vram(128 << 20, 16 << 20, 20 << 20, 30, 28);
        telemetry.record_loss(1, 0.9, Some(1e-3), Some(1234.5));
        telemetry.record_loss(2, 0.7, Some(1e-3), Some(1300.0));
        let server = spawn_server(
            AppState::new(telemetry.clone()),
            "127.0.0.1:0".parse().unwrap(),
        )
        .expect("spawn_server");
        let addr = server.local_addr();
        assert_ne!(addr.port(), 0);

        let (status, body) = get(addr, "/api/vram");
        assert_eq!(status, 200);
        assert_eq!(body["source"], "motor");
        assert_eq!(body["budget_bytes"], 128 << 20);
        assert_eq!(body["live_bytes"], 16 << 20);

        let (status, body) = get(addr, "/api/metrics/loss?limit=10");
        assert_eq!(status, 200);
        assert_eq!(body["source"], "motor");
        assert_eq!(body["count"], 2);
        assert_eq!(body["points"][0]["step"], 1);
        assert_eq!(body["points"][1]["step"], 2);

        // Un punto más escrito en vivo aparece en la siguiente consulta.
        telemetry.record_loss(3, 0.5, None, None);
        let (status, body) = get(addr, "/api/metrics/loss?limit=10");
        assert_eq!(status, 200);
        assert_eq!(body["count"], 3);
        assert_eq!(body["points"][2]["step"], 3);

        server.shutdown();
    }
}
