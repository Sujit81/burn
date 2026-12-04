//! Loopback HTTP generation through the bounded RACE scheduler.

use std::{
    error::Error,
    io::{self, Write},
    net::SocketAddr,
    path::Path,
    sync::Arc,
};

use axum::{
    Json, Router,
    extract::{State, rejection::JsonRejection},
    http::StatusCode,
    response::{IntoResponse, Response, Sse, sse::Event},
    routing::{get, post},
};
use burn::serde::{Deserialize, Serialize};
use futures_util::stream;
use tokio::sync::{Notify, Semaphore, mpsc, oneshot};

use crate::{
    cache::{CacheReadoutPreference, SessionId, VerifiedRaceModel},
    inference::{
        BosPolicy, GenerationCursor, GenerationPrompt, GenerationReport, GenerationStep,
        SamplingPolicy,
    },
    scheduler::{BatchCompletion, RequestOutcome, RequestScheduler, SchedulerError, SlotHandle},
};

/// Limits for admitted requests, pending ingress, and queued events per stream.
pub struct ServiceLimits {
    pub max_sessions: usize,
    pub queue_capacity: usize,
    pub stream_capacity: usize,
}

/// Listen on the loopback interface and print the actual socket address once it is bound.
pub fn serve(
    directory: &Path,
    listen: SocketAddr,
    limits: ServiceLimits,
) -> Result<(), Box<dyn Error>> {
    serve_with_readout(directory, listen, limits, CacheReadoutPreference::Composed)
}

/// Listen on loopback with one verified cache readout for all requests.
pub fn serve_with_readout(
    directory: &Path,
    listen: SocketAddr,
    limits: ServiceLimits,
    readout: CacheReadoutPreference,
) -> Result<(), Box<dyn Error>> {
    if !listen.ip().is_loopback() {
        return Err("the local RACE service requires a loopback listen address".into());
    }
    if !(1..=Semaphore::MAX_PERMITS).contains(&limits.queue_capacity)
        || !(1..=Semaphore::MAX_PERMITS).contains(&limits.stream_capacity)
    {
        return Err("queue and stream capacities must be positive and fit channel limits".into());
    }
    let model = VerifiedRaceModel::load_with_preference(directory, readout)?;
    let worker = Worker::new(model.clone(), limits.max_sessions)?;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_io()
        .enable_time()
        .build()?;
    runtime.block_on(async move {
        let listener = tokio::net::TcpListener::bind(listen).await?;
        let bound = listener.local_addr()?;
        let (inbox, pending) = mpsc::channel(limits.queue_capacity);
        let wake = Arc::new(Notify::new());
        let worker_wake = Arc::clone(&wake);
        tokio::spawn(async move {
            if let Err(error) = worker.drive(pending, worker_wake).await {
                eprintln!("RACE generation worker stopped: {error}");
            }
        });
        let router = Router::new()
            .route("/health", get(health))
            .route("/generate", post(generate))
            .with_state(Api {
                model,
                inbox,
                wake,
                stream_capacity: limits.stream_capacity,
            });
        {
            let mut stdout = io::stdout().lock();
            writeln!(stdout, "{bound}")?;
            stdout.flush()?;
        }
        axum::serve(listener, router).await?;
        Ok(())
    })
}

#[derive(Clone)]
struct Api {
    model: VerifiedRaceModel,
    inbox: mpsc::Sender<Ingress>,
    wake: Arc<Notify>,
    stream_capacity: usize,
}

async fn health(State(api): State<Api>) -> Result<Json<serde_json::Value>, ApiError> {
    if api.inbox.is_closed() {
        return Err(ApiError::unavailable());
    }
    Ok(Json(serde_json::json!({"status": "ok"})))
}

#[derive(Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
struct GenerateRequest {
    prompt: Option<String>,
    tokens: Option<Vec<u32>>,
    #[serde(default)]
    prepend_bos: bool,
    max_new_tokens: usize,
    temperature: Option<f64>,
    top_k: Option<usize>,
    top_p: Option<f64>,
    seed: Option<u64>,
    #[serde(default)]
    stop: Vec<String>,
    #[serde(default)]
    stream: bool,
}

impl GenerateRequest {
    fn prepare(self, model: &VerifiedRaceModel) -> Result<(GenerationCursor, Vec<u32>), ApiError> {
        let prompt = match (self.prompt.as_deref(), self.tokens.as_deref()) {
            (Some(text), None) => GenerationPrompt::Text(text),
            (None, Some(ids)) => GenerationPrompt::Tokens {
                ids,
                bos: if self.prepend_bos {
                    BosPolicy::PrependIfMissing
                } else {
                    BosPolicy::AsProvided
                },
            },
            _ => {
                return Err(ApiError::bad_request(
                    "provide exactly one of prompt or tokens",
                ));
            }
        };
        let policy = match (self.temperature, self.seed) {
            (Some(temperature), Some(seed)) => SamplingPolicy::Temperature {
                temperature,
                seed,
                top_k: self.top_k,
                top_p: self.top_p,
            },
            (None, None) if self.top_k.is_none() && self.top_p.is_none() => SamplingPolicy::Greedy,
            _ => {
                return Err(ApiError::bad_request(
                    "stochastic sampling requires temperature and seed",
                ));
            }
        };
        GenerationCursor::new(model, prompt, self.max_new_tokens, policy, self.stop)
            .map_err(|error| ApiError::bad_request(error.to_string()))
    }
}

async fn generate(
    State(api): State<Api>,
    request: Result<Json<GenerateRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(request) = request.map_err(|error| {
        let status = if error.status() == StatusCode::PAYLOAD_TOO_LARGE {
            StatusCode::PAYLOAD_TOO_LARGE
        } else {
            StatusCode::BAD_REQUEST
        };
        ApiError::new(status, error.body_text())
    })?;
    let permit = api.inbox.try_reserve().map_err(|error| match error {
        mpsc::error::TrySendError::Full(_) => {
            ApiError::new(StatusCode::TOO_MANY_REQUESTS, "generation queue is full")
        }
        mpsc::error::TrySendError::Closed(_) => ApiError::unavailable(),
    })?;
    let streaming = request.stream;
    let (cursor, tokens) = request.prepare(&api.model)?;
    let (accepted, admitted) = oneshot::channel();
    if streaming {
        let (sender, receiver) = mpsc::channel(api.stream_capacity);
        let receiver = EventReceiver {
            receiver,
            wake: WakeOnDrop(api.wake),
        };
        permit.send(Ingress {
            cursor,
            tokens,
            sink: ReplySink::Events(sender),
            accepted,
        });
        admitted.await.map_err(|_| ApiError::unavailable())??;
        let events = stream::unfold(receiver, |mut state| async move {
            let item = state.receiver.recv().await?;
            state.wake.0.notify_one();
            Some((item.into_event(), state))
        });
        Ok(Sse::new(events).into_response())
    } else {
        let (sender, receiver) = oneshot::channel();
        let mut receiver = ReportReceiver {
            receiver,
            _wake: WakeOnDrop(api.wake),
        };
        permit.send(Ingress {
            cursor,
            tokens,
            sink: ReplySink::Report(sender),
            accepted,
        });
        admitted.await.map_err(|_| ApiError::unavailable())??;
        let report = (&mut receiver.receiver)
            .await
            .map_err(|_| ApiError::unavailable())??;
        Ok(Json(report).into_response())
    }
}

struct WakeOnDrop(Arc<Notify>);

impl Drop for WakeOnDrop {
    fn drop(&mut self) {
        self.0.notify_one();
    }
}

// Receiver fields drop before the notification guard, so wakeups see closed channels.
struct EventReceiver {
    receiver: mpsc::Receiver<StreamItem>,
    wake: WakeOnDrop,
}

struct ReportReceiver {
    receiver: oneshot::Receiver<Result<GenerationReport, ApiError>>,
    _wake: WakeOnDrop,
}

#[derive(Debug)]
struct ApiError {
    status: StatusCode,
    message: String,
}

impl ApiError {
    fn new(status: StatusCode, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }

    fn bad_request(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, message)
    }

    fn unavailable() -> Self {
        Self::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "generation worker unavailable",
        )
    }

    fn execution(message: impl Into<String>) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, message)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (
            self.status,
            Json(ErrorBody {
                error: self.message,
            }),
        )
            .into_response()
    }
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct ErrorBody {
    error: String,
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct DeltaBody {
    text: String,
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct DoneBody {
    delta: String,
    report: GenerationReport,
}

enum StreamItem {
    Delta(DeltaBody),
    Done(DoneBody),
    Error(ErrorBody),
}

impl StreamItem {
    fn into_event(self) -> Result<Event, axum::Error> {
        match self {
            Self::Delta(body) => Event::default().event("delta").json_data(body),
            Self::Done(body) => Event::default().event("done").json_data(body),
            Self::Error(body) => Event::default().event("error").json_data(body),
        }
    }
}

enum ReplySink {
    Report(oneshot::Sender<Result<GenerationReport, ApiError>>),
    Events(mpsc::Sender<StreamItem>),
}

enum Delivery {
    Report,
    Event(mpsc::OwnedPermit<StreamItem>),
}

impl ReplySink {
    fn is_closed(&self) -> bool {
        match self {
            Self::Report(sender) => sender.is_closed(),
            Self::Events(sender) => sender.is_closed(),
        }
    }

    fn reserve(&self) -> Option<Delivery> {
        match self {
            Self::Report(sender) => (!sender.is_closed()).then_some(Delivery::Report),
            Self::Events(sender) => sender.clone().try_reserve_owned().ok().map(Delivery::Event),
        }
    }

    fn finish(self, delivery: Delivery, result: Result<(String, GenerationReport), ApiError>) {
        match (self, delivery) {
            (Self::Report(sender), Delivery::Report) => {
                let _ = sender.send(result.map(|(_, report)| report));
            }
            (Self::Events(_), Delivery::Event(permit)) => {
                let item = match result {
                    Ok((delta, report)) => StreamItem::Done(DoneBody { delta, report }),
                    Err(error) => StreamItem::Error(ErrorBody {
                        error: error.message,
                    }),
                };
                permit.send(item);
            }
            _ => unreachable!("the reservation belongs to this reply channel"),
        }
    }
}

impl Delivery {
    fn delta(self, text: String) {
        if let Self::Event(permit) = self
            && !text.is_empty()
        {
            permit.send(StreamItem::Delta(DeltaBody { text }));
        }
    }
}

struct Ingress {
    cursor: GenerationCursor,
    tokens: Vec<u32>,
    sink: ReplySink,
    accepted: oneshot::Sender<Result<(), ApiError>>,
}

struct ActiveRequest {
    slot: SlotHandle,
    cursor: GenerationCursor,
    sink: ReplySink,
    next: Option<Vec<u32>>,
    delivery: Option<Delivery>,
}

struct Worker {
    scheduler: RequestScheduler,
    active: Vec<Option<ActiveRequest>>,
    next_request: u64,
}

impl Worker {
    fn new(model: VerifiedRaceModel, capacity: usize) -> Result<Self, Box<dyn Error>> {
        let max_context = model.run_config().model.max_positions;
        let scheduler = RequestScheduler::new(model, capacity, max_context)?;
        let mut active = Vec::new();
        active.try_reserve_exact(capacity)?;
        active.resize_with(capacity, || None);
        Ok(Self {
            scheduler,
            active,
            next_request: 0,
        })
    }

    async fn drive(
        mut self,
        mut inbox: mpsc::Receiver<Ingress>,
        wake: Arc<Notify>,
    ) -> Result<(), Box<dyn Error>> {
        loop {
            self.prune_disconnected()?;
            // Drain a bounded snapshot so continuous ingress cannot starve a ready batch.
            for _ in 0..inbox.len() {
                if let Ok(request) = inbox.try_recv() {
                    self.admit(request);
                }
            }
            self.queue_ready()?;
            if let Some(job) = self.scheduler.start()? {
                let mut completed = tokio::task::spawn_blocking(move || job.run()).await?;
                self.prune_disconnected()?;
                self.finish(&mut completed)?;
                continue;
            }
            tokio::select! {
                request = inbox.recv() => match request {
                    Some(request) => self.admit(request),
                    None => return Ok(()),
                },
                _ = wake.notified() => {},
            }
        }
    }

    fn admit(&mut self, request: Ingress) {
        if request.accepted.is_closed() || request.sink.is_closed() {
            return;
        }
        let Some(id) = self.next_request.checked_add(1) else {
            let _ = request.accepted.send(Err(ApiError::unavailable()));
            return;
        };
        match self.scheduler.admit(SessionId(id)) {
            Ok(slot) => {
                self.next_request = id;
                let index = slot.index();
                self.active[index] = Some(ActiveRequest {
                    slot,
                    cursor: request.cursor,
                    sink: request.sink,
                    next: Some(request.tokens),
                    delivery: None,
                });
                let _ = request.accepted.send(Ok(()));
            }
            Err(SchedulerError::Saturated) => {
                let _ = request.accepted.send(Err(ApiError::new(
                    StatusCode::TOO_MANY_REQUESTS,
                    "generation slots are full",
                )));
            }
            Err(error) => {
                let _ = request
                    .accepted
                    .send(Err(ApiError::execution(error.to_string())));
            }
        }
    }

    fn prune_disconnected(&mut self) -> Result<(), SchedulerError> {
        for slot in &mut self.active {
            if slot
                .as_ref()
                .is_some_and(|request| request.sink.is_closed())
            {
                let request = slot.take().expect("the closed request exists");
                self.scheduler.cancel(&request.slot)?;
            }
        }
        Ok(())
    }

    fn queue_ready(&mut self) -> Result<(), SchedulerError> {
        for slot in &mut self.active {
            let Some(request) = slot.as_mut() else {
                continue;
            };
            let Some(tokens) = request.next.as_ref() else {
                continue;
            };
            // Reserve a slot before committing any further tokens to the scheduler.
            let Some(delivery) = request.sink.reserve() else {
                continue;
            };
            if let Err(error) = self.scheduler.queue(&request.slot, tokens) {
                let request = slot.take().expect("the rejected request exists");
                self.scheduler.cancel(&request.slot)?;
                request
                    .sink
                    .finish(delivery, Err(ApiError::execution(error.to_string())));
            } else {
                request.next = None;
                request.delivery = Some(delivery);
            }
        }
        Ok(())
    }

    fn finish(&mut self, completed: &mut BatchCompletion) -> Result<(), SchedulerError> {
        let batch = self.scheduler.finish(completed)?;
        for (handle, outcome) in batch.outcomes {
            if matches!(
                outcome,
                RequestOutcome::Cancelled | RequestOutcome::Discarded
            ) {
                continue;
            }
            let index = handle.index();
            let mut request = self.active[index]
                .take()
                .expect("the worker returned an active request");
            let delivery = request
                .delivery
                .take()
                .expect("the queued request reserved output capacity");
            let step = match outcome {
                RequestOutcome::Appended(logits) => request
                    .cursor
                    .advance(*logits, self.scheduler.position(&handle)?)
                    .map_err(|error| ApiError::execution(error.to_string())),
                RequestOutcome::Retry => {
                    Err(ApiError::execution(batch.error.as_ref().map_or_else(
                        || "generation batch failed".to_owned(),
                        ToString::to_string,
                    )))
                }
                RequestOutcome::Cancelled | RequestOutcome::Discarded => {
                    unreachable!("cancelled lanes were released")
                }
            };
            match step {
                Ok(GenerationStep::Continue { token, delta }) => {
                    delivery.delta(delta);
                    request.next = Some(vec![token]);
                    self.active[index] = Some(request);
                }
                Ok(GenerationStep::Done { delta, report }) => {
                    self.scheduler.cancel(&handle)?;
                    request.sink.finish(delivery, Ok((delta, report)));
                }
                Err(error) => {
                    self.scheduler.cancel(&handle)?;
                    request.sink.finish(delivery, Err(error));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        path::PathBuf,
        sync::atomic::{AtomicUsize, Ordering},
    };

    use burn::{
        module::{Module, ModuleMapper, Param},
        tensor::{DType, Device, Tensor},
    };

    use super::*;
    use crate::{
        artifact::save_model_bundle,
        config::{AttentionConfig, PaperBeta, RunConfig},
        inference::StopReason,
        model::Decoder,
    };

    struct Scratch(PathBuf);

    impl Scratch {
        fn create() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            loop {
                let index = NEXT.fetch_add(1, Ordering::Relaxed);
                let path =
                    std::env::temp_dir().join(format!("race-f04-{}-{index}", std::process::id()));
                match fs::create_dir(&path) {
                    Ok(()) => return Self(path),
                    Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(error) => panic!("cannot create fixture directory: {error}"),
                }
            }
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn fixture(path: &Path) -> VerifiedRaceModel {
        struct ZeroHead;
        impl ModuleMapper for ZeroHead {
            fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
                if param.lazy_shape().as_slice() == [4, 64] {
                    return param.map(|weight| {
                        Tensor::zeros(weight.shape(), (&weight.device(), DType::F32))
                    });
                }
                param
            }
        }
        struct PoisonToken;
        impl ModuleMapper for PoisonToken {
            fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
                if param.lazy_shape().as_slice() == [64, 4] {
                    return param.map(|weight| {
                        let poison = Tensor::full([1, 4], f32::NAN, (&weight.device(), DType::F32));
                        weight.slice_assign([62..63, 0..4], poison)
                    });
                }
                param
            }
        }
        let mut config = RunConfig {
            attention: AttentionConfig::RacePaperRatio {
                semantics_version: 1,
                tables: 2,
                planes_per_table: 2,
                beta: PaperBeta::Fixed {},
            },
            ..RunConfig::default()
        };
        config.model.width = 4;
        config.model.heads = 2;
        config.model.kv_heads = 2;
        config.model.head_dim = 2;
        config.model.rotary_dim = 2;
        config.model.ffn_width = 7;
        config.model.max_positions = 8;
        let decoder = Decoder::init(&config, &Device::flex(), 46, 91)
            .unwrap()
            .map(&mut ZeroHead)
            .map(&mut PoisonToken);
        let mut tokenizer: serde_json::Value =
            serde_json::from_slice(include_bytes!("../fixtures/tokenizer.json")).unwrap();
        tokenizer["vocabulary"].as_array_mut().unwrap().swap(2, 63);
        tokenizer["special_ids"]["eos"] = 63.into();
        save_model_bundle(path, &decoder, &serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        VerifiedRaceModel::load(path).unwrap()
    }

    fn submit(
        worker: &mut Worker,
        model: &VerifiedRaceModel,
        tokens: &[u32],
        max_new_tokens: usize,
    ) -> (Result<(), ApiError>, mpsc::Receiver<StreamItem>) {
        let (cursor, tokens) = GenerationCursor::new(
            model,
            GenerationPrompt::Tokens {
                ids: tokens,
                bos: BosPolicy::AsProvided,
            },
            max_new_tokens,
            SamplingPolicy::Greedy,
            Vec::new(),
        )
        .unwrap();
        let (accepted, mut admitted) = oneshot::channel();
        let (sender, receiver) = mpsc::channel(1);
        worker.admit(Ingress {
            cursor,
            tokens,
            sink: ReplySink::Events(sender),
            accepted,
        });
        (admitted.try_recv().unwrap(), receiver)
    }

    #[test]
    fn full_stream_parks_its_decode_without_blocking_other_requests() {
        let scratch = Scratch::create();
        let model = fixture(&scratch.0.join("model"));
        let mut worker = Worker::new(model.clone(), 2).unwrap();
        let (slow, slow_events) = submit(&mut worker, &model, &[1], 3);
        let (fast, mut fast_events) = submit(&mut worker, &model, &[1, 4], 2);
        slow.unwrap();
        fast.unwrap();
        let slow_slot = worker.active[0].as_ref().unwrap().slot.clone();
        let fast_slot = worker.active[1].as_ref().unwrap().slot.clone();

        worker.queue_ready().unwrap();
        let prefill = worker.scheduler.start().unwrap().unwrap();
        assert_eq!(prefill.request_count(), 2);
        worker.finish(&mut prefill.run()).unwrap();
        assert_eq!(slow_events.len(), 1);
        assert!(
            matches!(fast_events.try_recv().unwrap(), StreamItem::Delta(DeltaBody { text }) if text == "no")
        );

        worker.queue_ready().unwrap();
        let decode = worker.scheduler.start().unwrap().unwrap();
        assert_eq!(decode.request_count(), 1);
        worker.finish(&mut decode.run()).unwrap();
        assert_eq!(worker.scheduler.position(&slow_slot).unwrap(), 1);
        assert!(matches!(
            worker.scheduler.position(&fast_slot),
            Err(SchedulerError::StaleSlot)
        ));
        let StreamItem::Done(done) = fast_events.try_recv().unwrap() else {
            panic!("expected a single terminal event")
        };
        assert_eq!(done.delta, " no");
        assert_eq!(done.report.text, "no no");
        assert_eq!(done.report.generated_ids, [2, 2]);
        assert_eq!(done.report.stop_reason, StopReason::TokenLimit);
        assert_eq!(done.report.committed_position, 3);
        assert!(matches!(
            fast_events.try_recv(),
            Err(mpsc::error::TryRecvError::Disconnected)
        ));
        worker.queue_ready().unwrap();
        assert!(worker.scheduler.start().unwrap().is_none());

        drop(slow_events);
        worker.prune_disconnected().unwrap();
        assert!(matches!(
            worker.scheduler.position(&slow_slot),
            Err(SchedulerError::StaleSlot)
        ));
        let (replacement, _events) = submit(&mut worker, &model, &[1], 1);
        replacement.unwrap();
        let reused = &worker.active[slow_slot.index()].as_ref().unwrap().slot;
        assert!(reused.generation() > slow_slot.generation());
    }

    #[test]
    fn disconnected_inflight_stream_holds_slot_until_worker_returns() {
        let scratch = Scratch::create();
        let model = fixture(&scratch.0.join("model"));
        let mut worker = Worker::new(model.clone(), 1).unwrap();
        let (admitted, events) = submit(&mut worker, &model, &[1, 4], 2);
        admitted.unwrap();
        let old = worker.active[0].as_ref().unwrap().slot.clone();
        worker.queue_ready().unwrap();
        let inflight = worker.scheduler.start().unwrap().unwrap();
        drop(events);
        worker.prune_disconnected().unwrap();
        assert!(worker.active[0].is_none());
        let (busy, _events) = submit(&mut worker, &model, &[1], 1);
        assert_eq!(busy.unwrap_err().status, StatusCode::TOO_MANY_REQUESTS);
        worker.finish(&mut inflight.run()).unwrap();
        let (admitted, mut events) = submit(&mut worker, &model, &[1], 1);
        admitted.unwrap();
        let replacement = &worker.active[0].as_ref().unwrap().slot;
        assert!(replacement.generation() > old.generation());
        worker.queue_ready().unwrap();
        let job = worker.scheduler.start().unwrap().unwrap();
        worker.finish(&mut job.run()).unwrap();
        let StreamItem::Done(done) = events.try_recv().unwrap() else {
            panic!("expected a single terminal event")
        };
        assert_eq!(done.delta, "no");
        assert_eq!(done.report.committed_position, 1);
        assert!(matches!(
            events.try_recv(),
            Err(mpsc::error::TryRecvError::Disconnected)
        ));
    }

    #[tokio::test]
    async fn reserved_ingress_capacity_returns_429_before_streaming() {
        let scratch = Scratch::create();
        let model = fixture(&scratch.0.join("model"));
        let (inbox, mut pending) = mpsc::channel(1);
        let held = inbox.clone().try_reserve_owned().unwrap();
        let api = Api {
            model,
            inbox,
            wake: Arc::new(Notify::new()),
            stream_capacity: 1,
        };
        let request = serde_json::from_value(
            serde_json::json!({"tokens":[1], "max_new_tokens":1, "stream":true}),
        )
        .unwrap();
        let error = generate(State(api), Ok(Json(request))).await.err().unwrap();
        assert_eq!(error.status, StatusCode::TOO_MANY_REQUESTS);
        assert!(matches!(
            pending.try_recv(),
            Err(mpsc::error::TryRecvError::Empty)
        ));
        drop(held);
    }

    #[test]
    fn model_failure_sends_one_terminal_error_and_releases_the_slot() {
        let scratch = Scratch::create();
        let model = fixture(&scratch.0.join("model"));
        let mut worker = Worker::new(model.clone(), 1).unwrap();
        let (admitted, mut events) = submit(&mut worker, &model, &[1, 62], 2);
        admitted.unwrap();
        let old = worker.active[0].as_ref().unwrap().slot.clone();
        worker.queue_ready().unwrap();
        let job = worker.scheduler.start().unwrap().unwrap();
        worker.finish(&mut job.run()).unwrap();
        assert!(
            matches!(events.try_recv().unwrap(), StreamItem::Error(ErrorBody { error }) if error.contains("nonfinite"))
        );
        assert!(matches!(
            events.try_recv(),
            Err(mpsc::error::TryRecvError::Disconnected)
        ));
        assert!(matches!(
            worker.scheduler.position(&old),
            Err(SchedulerError::StaleSlot)
        ));
        let (admitted, _events) = submit(&mut worker, &model, &[1], 1);
        admitted.unwrap();
        assert!(worker.active[0].as_ref().unwrap().slot.generation() > old.generation());
    }
}
