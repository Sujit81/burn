//! Bounded request scheduling for verified RACE cache sessions.

use std::{
    collections::TryReserveError,
    error::Error,
    fmt, mem,
    sync::{Arc, Weak},
};

use burn::tensor::Tensor;

use crate::cache::{
    AppendStamp, BatchChunk, CacheError, CacheModelIdentity, CacheSession, PrefillError, SessionId,
    VerifiedRaceModel,
};

/// Rejection of a scheduler state transition.
#[derive(Debug)]
pub enum SchedulerError {
    InvalidLimits,
    SlotAllocation(TryReserveError),
    Saturated,
    SlotGenerationOverflow,
    DispatchOverflow,
    WrongScheduler,
    StaleSlot,
    AlreadyQueued,
    InFlight,
    EmptyChunk,
    ChunkTooWide { tokens: usize, maximum: usize },
    Cache(CacheError),
    InvalidTokens(Box<PrefillError>),
    WrongDispatch,
    CompletionUsed,
}

impl fmt::Display for SchedulerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLimits => f.write_str("request slots and chunk width must be positive"),
            Self::SlotAllocation(error) => write!(f, "cannot reserve scheduler slots ({error})"),
            Self::Saturated => f.write_str("all request slots are in use"),
            Self::SlotGenerationOverflow => {
                f.write_str("available request slot generations are exhausted")
            }
            Self::DispatchOverflow => f.write_str("scheduler dispatch counter overflow"),
            Self::WrongScheduler => {
                f.write_str("request or completion belongs to another scheduler")
            }
            Self::StaleSlot => f.write_str("request slot is no longer active for this handle"),
            Self::AlreadyQueued => f.write_str("request already has a queued chunk"),
            Self::InFlight => f.write_str("request already has in-flight work"),
            Self::EmptyChunk => f.write_str("queued chunks must contain at least one token"),
            Self::ChunkTooWide { tokens, maximum } => write!(
                f,
                "chunk has {tokens} tokens, exceeding scheduler width {maximum}"
            ),
            Self::Cache(error) => error.fmt(f),
            Self::InvalidTokens(error) => error.fmt(f),
            Self::WrongDispatch => f.write_str("completion differs from the running dispatch"),
            Self::CompletionUsed => f.write_str("completion was already applied"),
        }
    }
}

impl Error for SchedulerError {}

/// A request's slot and generation, issued by one live scheduler.
#[derive(Clone, Debug)]
pub struct SlotHandle {
    owner: Arc<()>,
    index: usize,
    generation: u64,
}

impl SlotHandle {
    /// Zero-based index in the scheduler's fixed slot set.
    pub fn index(&self) -> usize {
        self.index
    }

    /// Slot version, incremented on each successful admission to this slot.
    pub fn generation(&self) -> u64 {
        self.generation
    }
}

/// Whether a cancelled slot is available for reuse immediately.
#[derive(Debug, PartialEq, Eq)]
pub enum Cancellation {
    Released,
    InFlight,
}

/// Per-request result of an accepted worker completion.
#[derive(Debug)]
pub enum RequestOutcome {
    /// Committed the queued chunk and produced `[1,V]` next-token logits.
    Appended(Box<Tensor<2>>),
    /// The previous prefix is available for a new submission.
    Retry,
    /// Released a cancelled in-flight request.
    Cancelled,
    /// Released a request whose owned job was explicitly discarded.
    Discarded,
}

/// Results in dispatch order, with the common error if batch computation failed.
#[derive(Debug)]
pub struct BatchReport {
    pub outcomes: Vec<(SlotHandle, RequestOutcome)>,
    pub error: Option<PrefillError>,
}

struct QueuedChunk {
    stamp: AppendStamp,
    tokens: Vec<u32>,
}

enum SlotState {
    Vacant,
    Waiting {
        session: CacheSession,
        queued: Option<QueuedChunk>,
    },
    Running {
        dispatch: u64,
        position: usize,
        cancelled: bool,
        lease: Weak<()>,
    },
}

struct Slot {
    generation: u64,
    state: SlotState,
}

struct WorkLane {
    handle: SlotHandle,
    session: CacheSession,
    chunk: QueuedChunk,
}

/// Owns the sessions of one dispatch until it produces a completion.
#[must_use = "run or discard the owned batch and return its completion"]
pub struct BatchJob {
    lanes: Vec<WorkLane>,
    model: VerifiedRaceModel,
    owner: Arc<()>,
    dispatch: u64,
    // Drop the sessions before releasing the lease observed by running slots.
    lease: Arc<()>,
}

impl BatchJob {
    /// Number of independently owned requests in this dispatch.
    pub fn request_count(&self) -> usize {
        self.lanes.len()
    }

    /// Verified export identity shared by the scheduled requests.
    pub fn model_identity(&self) -> &CacheModelIdentity {
        self.model.identity()
    }

    /// Run one verified batch. The completion must be returned to its scheduler.
    pub fn run(mut self) -> BatchCompletion {
        let result = {
            let mut chunks: Vec<_> = self
                .lanes
                .iter_mut()
                .map(|lane| BatchChunk {
                    session: &mut lane.session,
                    stamp: &lane.chunk.stamp,
                    tokens: &lane.chunk.tokens,
                })
                .collect();
            self.model.append_batch(&mut chunks)
        };
        self.complete(WorkOutcome::Appended(result))
    }

    /// Return the owned work without executing it and release its requests on finish.
    pub fn discard(self) -> BatchCompletion {
        self.complete(WorkOutcome::Discarded)
    }

    fn complete(self, outcome: WorkOutcome) -> BatchCompletion {
        BatchCompletion {
            work: Some(CompletedWork {
                lanes: self.lanes,
                outcome,
            }),
            owner: self.owner,
            dispatch: self.dispatch,
            lease: self.lease,
        }
    }
}

enum WorkOutcome {
    Appended(Result<Vec<Option<Tensor<2>>>, PrefillError>),
    Discarded,
}

struct CompletedWork {
    lanes: Vec<WorkLane>,
    outcome: WorkOutcome,
}

/// A worker return that can be applied once at its originating scheduler.
#[must_use = "return the completion to its originating scheduler"]
pub struct BatchCompletion {
    work: Option<CompletedWork>,
    owner: Arc<()>,
    dispatch: u64,
    // If abandoned, `work` drops all worker state before slots can reclaim the lease.
    lease: Arc<()>,
}

/// Owns a finite set of request slots and up to one queued chunk per request.
pub struct RequestScheduler {
    owner: Arc<()>,
    model: VerifiedRaceModel,
    slots: Vec<Slot>,
    max_chunk_tokens: usize,
    dispatch: u64,
    next_slot: usize,
}

impl RequestScheduler {
    /// Set the maximum request count and the maximum width of each queued chunk.
    pub fn new(
        model: VerifiedRaceModel,
        capacity: usize,
        max_chunk_tokens: usize,
    ) -> Result<Self, SchedulerError> {
        if capacity == 0 || max_chunk_tokens == 0 {
            return Err(SchedulerError::InvalidLimits);
        }
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(capacity)
            .map_err(SchedulerError::SlotAllocation)?;
        slots.resize_with(capacity, || Slot {
            generation: 0,
            state: SlotState::Vacant,
        });
        Ok(Self {
            owner: Arc::new(()),
            model,
            slots,
            max_chunk_tokens,
            dispatch: 0,
            next_slot: 0,
        })
    }

    /// Use a new verified model for future admissions. Existing requests keep their owner.
    pub fn reload(&mut self, model: VerifiedRaceModel) {
        self.model = model;
    }

    /// Open a request at absolute position zero in an available slot.
    pub fn admit(&mut self, id: SessionId) -> Result<SlotHandle, SchedulerError> {
        self.reap_abandoned();
        let index = self.slots.iter().position(|slot| {
            matches!(slot.state, SlotState::Vacant) && slot.generation != u64::MAX
        });
        let Some(index) = index else {
            return Err(
                if self
                    .slots
                    .iter()
                    .any(|slot| matches!(slot.state, SlotState::Vacant))
                {
                    SchedulerError::SlotGenerationOverflow
                } else {
                    SchedulerError::Saturated
                },
            );
        };
        let slot = &mut self.slots[index];
        let generation = slot
            .generation
            .checked_add(1)
            .ok_or(SchedulerError::SlotGenerationOverflow)?;
        let session = self.model.open_session(id).map_err(SchedulerError::Cache)?;
        slot.generation = generation;
        slot.state = SlotState::Waiting {
            session,
            queued: None,
        };
        Ok(SlotHandle {
            owner: self.owner.clone(),
            index,
            generation,
        })
    }

    /// Queue a nonempty, checked cache append. The requested tokens are copied as supplied.
    pub fn queue(&mut self, handle: &SlotHandle, tokens: &[u32]) -> Result<(), SchedulerError> {
        let maximum = self.max_chunk_tokens;
        let slot = self.slot_mut(handle)?;
        let SlotState::Waiting { session, queued } = &mut slot.state else {
            return Err(SchedulerError::InFlight);
        };
        if queued.is_some() {
            return Err(SchedulerError::AlreadyQueued);
        }
        if tokens.is_empty() {
            return Err(SchedulerError::EmptyChunk);
        }
        if tokens.len() > maximum {
            return Err(SchedulerError::ChunkTooWide {
                tokens: tokens.len(),
                maximum,
            });
        }
        let stamp = session.stamp();
        session
            .model()
            .validate_append(session, &stamp, tokens.len())
            .map_err(SchedulerError::Cache)?;
        session
            .model()
            .check_tokens(tokens)
            .map_err(|error| SchedulerError::InvalidTokens(Box::new(error)))?;
        *queued = Some(QueuedChunk {
            stamp,
            tokens: tokens.to_vec(),
        });
        Ok(())
    }

    /// Latest committed cursor, including while a worker owns an uncommitted append.
    pub fn position(&self, handle: &SlotHandle) -> Result<usize, SchedulerError> {
        match &self.slot(handle)?.state {
            SlotState::Waiting { session, .. } => Ok(session.position()),
            SlotState::Running { position, .. } => Ok(*position),
            SlotState::Vacant => Err(SchedulerError::StaleSlot),
        }
    }

    /// Cancel a request. Running slots retain their lease until their work is released.
    pub fn cancel(&mut self, handle: &SlotHandle) -> Result<Cancellation, SchedulerError> {
        let slot = self.slot_mut(handle)?;
        if let SlotState::Running { cancelled, .. } = &mut slot.state {
            *cancelled = true;
            Ok(Cancellation::InFlight)
        } else {
            slot.state = SlotState::Vacant;
            Ok(Cancellation::Released)
        }
    }

    /// Move a batch of compatible queued chunks into an owned worker job.
    pub fn start(&mut self) -> Result<Option<BatchJob>, SchedulerError> {
        self.reap_abandoned();
        let order = (self.next_slot..self.slots.len()).chain(0..self.next_slot);
        let mut queued = order.filter_map(|index| match &self.slots[index].state {
            SlotState::Waiting {
                session,
                queued: Some(chunk),
            } => Some((index, session.model(), chunk.tokens.len())),
            _ => None,
        });
        let Some((first, model, mut width)) = queued.next() else {
            return Ok(None);
        };
        let model = model.clone();
        let mut selected = vec![first];
        for (index, owner, tokens) in queued {
            let proposed_width = width.max(tokens);
            if model.same_instance(owner)
                && model
                    .check_packed_batch([selected.len() + 1, proposed_width])
                    .is_ok()
            {
                selected.push(index);
                width = proposed_width;
            }
        }
        let dispatch = self
            .dispatch
            .checked_add(1)
            .ok_or(SchedulerError::DispatchOverflow)?;
        let lease = Arc::new(());
        let mut lanes = Vec::with_capacity(selected.len());
        for index in selected {
            let slot = &mut self.slots[index];
            let SlotState::Waiting {
                session,
                queued: Some(chunk),
            } = mem::replace(&mut slot.state, SlotState::Vacant)
            else {
                unreachable!("selected work is queued and exclusively owned by the scheduler");
            };
            slot.state = SlotState::Running {
                dispatch,
                position: session.position(),
                cancelled: false,
                lease: Arc::downgrade(&lease),
            };
            let handle = SlotHandle {
                owner: self.owner.clone(),
                index,
                generation: slot.generation,
            };
            lanes.push(WorkLane {
                handle,
                session,
                chunk,
            });
        }
        self.dispatch = dispatch;
        self.next_slot = (first + 1) % self.slots.len();
        Ok(Some(BatchJob {
            lanes,
            model,
            owner: self.owner.clone(),
            dispatch,
            lease,
        }))
    }

    /// Apply a completion once. A rejected completion retains all worker ownership.
    ///
    /// Failed appends restore healthy lanes at their prior cursors for explicit requeue.
    pub fn finish(
        &mut self,
        completion: &mut BatchCompletion,
    ) -> Result<BatchReport, SchedulerError> {
        if !Arc::ptr_eq(&self.owner, &completion.owner) {
            return Err(SchedulerError::WrongScheduler);
        }
        let work = completion
            .work
            .as_ref()
            .ok_or(SchedulerError::CompletionUsed)?;
        let lease = Arc::downgrade(&completion.lease);
        for lane in &work.lanes {
            let slot = self.slot(&lane.handle)?;
            if !matches!(&slot.state, SlotState::Running { dispatch, lease: running, .. }
                if *dispatch == completion.dispatch && Weak::ptr_eq(running, &lease))
            {
                return Err(SchedulerError::WrongDispatch);
            }
        }

        let work = completion
            .work
            .take()
            .expect("completion ownership was checked");
        let (logits, error, discarded) = match work.outcome {
            WorkOutcome::Appended(Ok(logits)) => (logits, None, false),
            WorkOutcome::Appended(Err(error)) => (Vec::new(), Some(error), false),
            WorkOutcome::Discarded => (Vec::new(), None, true),
        };
        let mut logits = logits.into_iter();
        let mut outcomes = Vec::with_capacity(work.lanes.len());
        for lane in work.lanes {
            let output = logits.next().flatten();
            let slot = &mut self.slots[lane.handle.index];
            let cancelled = matches!(
                slot.state,
                SlotState::Running {
                    cancelled: true,
                    ..
                }
            );
            let outcome = if cancelled || discarded {
                drop(lane.session);
                slot.state = SlotState::Vacant;
                if cancelled {
                    RequestOutcome::Cancelled
                } else {
                    RequestOutcome::Discarded
                }
            } else {
                slot.state = SlotState::Waiting {
                    session: lane.session,
                    queued: None,
                };
                if error.is_some() {
                    RequestOutcome::Retry
                } else {
                    RequestOutcome::Appended(Box::new(
                        output.expect("every submitted lane has tokens"),
                    ))
                }
            };
            outcomes.push((lane.handle, outcome));
        }
        Ok(BatchReport { outcomes, error })
    }

    fn slot(&self, handle: &SlotHandle) -> Result<&Slot, SchedulerError> {
        if !Arc::ptr_eq(&self.owner, &handle.owner) {
            return Err(SchedulerError::WrongScheduler);
        }
        let slot = self
            .slots
            .get(handle.index)
            .ok_or(SchedulerError::StaleSlot)?;
        if slot.generation != handle.generation
            || matches!(slot.state, SlotState::Vacant)
            || matches!(&slot.state, SlotState::Running { lease, .. } if lease.upgrade().is_none())
        {
            return Err(SchedulerError::StaleSlot);
        }
        Ok(slot)
    }

    fn slot_mut(&mut self, handle: &SlotHandle) -> Result<&mut Slot, SchedulerError> {
        self.slot(handle)?;
        Ok(&mut self.slots[handle.index])
    }

    fn reap_abandoned(&mut self) {
        for slot in &mut self.slots {
            if matches!(&slot.state, SlotState::Running { lease, .. } if lease.upgrade().is_none())
            {
                slot.state = SlotState::Vacant;
            }
        }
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
        tensor::{DType, Device},
    };

    use super::*;
    use crate::{
        artifact::save_model_bundle,
        config::{AttentionConfig, PaperBeta, RunConfig},
        inference::BosPolicy,
    };

    const TOKENIZER: &[u8] = include_bytes!("../fixtures/tokenizer.json");

    struct Scratch(PathBuf);

    impl Scratch {
        fn create() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            loop {
                let index = NEXT.fetch_add(1, Ordering::Relaxed);
                let path =
                    std::env::temp_dir().join(format!("race-f03-{}-{index}", std::process::id()));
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

    fn fixture(seed: u64, budget: usize) -> crate::model::Decoder {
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
        config.execution.reference_budget_bytes = Some(budget);
        crate::model::Decoder::init(&config, &Device::flex(), seed, 91).unwrap()
    }

    fn export(path: &std::path::Path, seed: u64) -> VerifiedRaceModel {
        save_model_bundle(path, &fixture(seed, 16 * 1024 * 1024), TOKENIZER).unwrap();
        VerifiedRaceModel::load(path).unwrap()
    }

    fn run(scheduler: &mut RequestScheduler) -> BatchReport {
        let mut completion = scheduler.start().unwrap().unwrap().run();
        scheduler.finish(&mut completion).unwrap()
    }

    fn live<'a>(scheduler: &'a RequestScheduler, handle: &SlotHandle) -> &'a CacheSession {
        let SlotState::Waiting { session, .. } = &scheduler.slot(handle).unwrap().state else {
            panic!("expected a restored request");
        };
        session
    }

    fn fp32<const RANK: usize>(tensor: &Tensor<RANK>) -> Vec<f32> {
        tensor.to_data().try_to_vec::<f32>().unwrap()
    }

    fn layer_bits(session: &CacheSession) -> Vec<u32> {
        session
            .summaries()
            .iter()
            .flat_map(|layer| {
                fp32(layer.mass())
                    .into_iter()
                    .chain(fp32(layer.weighted_values()))
            })
            .map(f32::to_bits)
            .collect()
    }

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() <= 2e-5,
                "element {index}: {actual} versus {expected}"
            );
        }
    }

    fn assert_standalone(
        model: &VerifiedRaceModel,
        scheduler: &RequestScheduler,
        handle: &SlotHandle,
        output: &RequestOutcome,
        tokens: &[u32],
    ) {
        let RequestOutcome::Appended(logits) = output else {
            panic!("expected committed logits")
        };
        let mut standalone = model.open_session(SessionId(99)).unwrap();
        let stamp = standalone.stamp();
        let expected = model
            .prefill(&mut standalone, &stamp, tokens, BosPolicy::AsProvided)
            .unwrap();
        assert_close(&fp32(logits), &fp32(&expected));
        let session = live(scheduler, handle);
        assert_eq!(session.position(), tokens.len());
        assert_eq!(session.summaries().len(), standalone.summaries().len());
        for (actual, expected) in session.summaries().iter().zip(standalone.summaries()) {
            assert_close(&fp32(actual.mass()), &fp32(expected.mass()));
            assert_close(
                &fp32(actual.weighted_values()),
                &fp32(expected.weighted_values()),
            );
        }
    }

    #[test]
    fn interleaved_requests_isolate_completion_cancellation_and_reuse() {
        let scratch = Scratch::create();
        let model = export(&scratch.0.join("model"), 46);
        let mut scheduler = RequestScheduler::new(model.clone(), 2, 4).unwrap();
        let a = scheduler.admit(SessionId(1)).unwrap();
        scheduler.queue(&a, &[1, 3]).unwrap();
        let paused = scheduler.start().unwrap().unwrap();
        assert_eq!(scheduler.position(&a).unwrap(), 0);
        assert!(matches!(
            scheduler.queue(&a, &[4]),
            Err(SchedulerError::InFlight)
        ));

        let b = scheduler.admit(SessionId(2)).unwrap();
        assert!(matches!(
            scheduler.admit(SessionId(3)),
            Err(SchedulerError::Saturated)
        ));
        scheduler.queue(&b, &[1, 14, 29]).unwrap();
        let b_prompt = run(&mut scheduler);
        assert_standalone(
            &model,
            &scheduler,
            &b,
            &b_prompt.outcomes[0].1,
            &[1, 14, 29],
        );
        let mut early = paused.run();
        let a_prompt = scheduler.finish(&mut early).unwrap();
        assert_standalone(&model, &scheduler, &a, &a_prompt.outcomes[0].1, &[1, 3]);

        scheduler.queue(&a, &[4, 5]).unwrap();
        scheduler.queue(&b, &[8]).unwrap();
        let mixed = scheduler.start().unwrap().unwrap();
        assert_eq!(mixed.request_count(), 2);
        assert_eq!(scheduler.cancel(&a).unwrap(), Cancellation::InFlight);
        assert!(matches!(
            scheduler.admit(SessionId(3)),
            Err(SchedulerError::Saturated)
        ));
        let mut completion = std::thread::spawn(move || mixed.run()).join().unwrap();
        let mut other = RequestScheduler::new(model.clone(), 2, 4).unwrap();
        let other_a = other.admit(SessionId(1)).unwrap();
        assert!(matches!(
            other.cancel(&a),
            Err(SchedulerError::WrongScheduler)
        ));
        assert!(matches!(
            other.finish(&mut completion),
            Err(SchedulerError::WrongScheduler)
        ));
        assert_eq!(other.position(&other_a).unwrap(), 0);
        let original_dispatch = completion.dispatch;
        completion.dispatch += 1;
        assert!(matches!(
            scheduler.finish(&mut completion),
            Err(SchedulerError::WrongDispatch)
        ));
        completion.dispatch = original_dispatch;
        let generation = completion.work.as_ref().unwrap().lanes[0].handle.generation;
        completion.work.as_mut().unwrap().lanes[0].handle.generation = generation - 1;
        assert!(matches!(
            scheduler.finish(&mut completion),
            Err(SchedulerError::StaleSlot)
        ));
        completion.work.as_mut().unwrap().lanes[0].handle.generation = generation;
        assert_eq!(scheduler.position(&b).unwrap(), 3);

        let mixed = scheduler.finish(&mut completion).unwrap();
        assert!(mixed.error.is_none());
        for (handle, outcome) in mixed.outcomes {
            if handle.index() == a.index() {
                assert!(matches!(outcome, RequestOutcome::Cancelled));
            } else {
                assert_standalone(&model, &scheduler, &b, &outcome, &[1, 14, 29, 8]);
            }
        }
        let c = scheduler.admit(SessionId(1)).unwrap();
        assert_eq!(c.index(), a.index());
        assert!(c.generation() > a.generation());
        assert!(matches!(
            scheduler.finish(&mut early),
            Err(SchedulerError::CompletionUsed)
        ));
        assert!(matches!(
            scheduler.finish(&mut completion),
            Err(SchedulerError::CompletionUsed)
        ));
        assert!(matches!(
            scheduler.queue(&a, &[6]),
            Err(SchedulerError::StaleSlot)
        ));
        assert_eq!(scheduler.position(&c).unwrap(), 0);
        assert_eq!(scheduler.position(&b).unwrap(), 4);
        scheduler.queue(&b, &[41]).unwrap();
        scheduler.queue(&c, &[1, 3]).unwrap();
        let reused = scheduler.start().unwrap().unwrap();
        assert_eq!(reused.request_count(), 2);
        for (handle, outcome) in scheduler.finish(&mut reused.run()).unwrap().outcomes {
            let expected: &[u32] = if handle.index() == b.index() {
                &[1, 14, 29, 8, 41]
            } else {
                &[1, 3]
            };
            assert_standalone(&model, &scheduler, &handle, &outcome, expected);
        }
        scheduler.queue(&c, &[6]).unwrap();
        assert_eq!(scheduler.cancel(&c).unwrap(), Cancellation::Released);
        assert!(scheduler.start().unwrap().is_none());
        assert_eq!(scheduler.admit(SessionId(1)).unwrap().index(), c.index());
    }

    #[test]
    fn reload_keeps_old_weights_and_separates_even_identical_export_reloads() {
        let scratch = Scratch::create();
        let old_path = scratch.0.join("old");
        let old = export(&old_path, 46);
        let new = export(&scratch.0.join("new"), 98);
        assert_ne!(old.identity(), new.identity());
        let mut scheduler = RequestScheduler::new(old.clone(), 3, 4).unwrap();
        let a = scheduler.admit(SessionId(1)).unwrap();
        scheduler.queue(&a, &[1, 3]).unwrap();
        run(&mut scheduler);
        scheduler.reload(new.clone());
        let b = scheduler.admit(SessionId(2)).unwrap();
        scheduler.queue(&a, &[4]).unwrap();
        scheduler.queue(&b, &[1, 3, 4]).unwrap();

        let mut results = Vec::new();
        for _ in 0..2 {
            let job = scheduler.start().unwrap().unwrap();
            assert_eq!(job.request_count(), 1);
            let identity = job.model_identity().manifest_sha256.clone();
            let mut finished = job.run();
            let (handle, outcome) = scheduler
                .finish(&mut finished)
                .unwrap()
                .outcomes
                .pop()
                .unwrap();
            let expected_model = if handle.index() == a.index() {
                &old
            } else {
                &new
            };
            assert_eq!(identity, expected_model.identity().manifest_sha256);
            assert_standalone(expected_model, &scheduler, &handle, &outcome, &[1, 3, 4]);
            let RequestOutcome::Appended(logits) = outcome else {
                unreachable!()
            };
            results.push(fp32(&logits));
        }
        assert!(
            results[0]
                .iter()
                .zip(&results[1])
                .any(|(a, b)| (a - b).abs() > 1e-3)
        );

        scheduler.reload(VerifiedRaceModel::load(&old_path).unwrap());
        let reloaded = scheduler.admit(SessionId(3)).unwrap();
        scheduler.queue(&a, &[5]).unwrap();
        scheduler.queue(&reloaded, &[1]).unwrap();
        for _ in 0..2 {
            let job = scheduler.start().unwrap().unwrap();
            assert_eq!(job.request_count(), 1);
            assert_eq!(job.model_identity(), old.identity());
            scheduler.finish(&mut job.run()).unwrap();
        }
        assert_eq!(scheduler.position(&a).unwrap(), 4);
        assert_eq!(scheduler.position(&b).unwrap(), 3);
        assert_eq!(scheduler.position(&reloaded).unwrap(), 1);
    }

    #[test]
    fn failed_mixed_append_restores_healthy_lanes_for_retry() {
        struct PoisonToken;
        impl ModuleMapper for PoisonToken {
            fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
                if param.lazy_shape().as_slice() == [64, 4] {
                    return param.map(|weight| {
                        let poison = Tensor::full([1, 4], f32::NAN, (&weight.device(), DType::F32));
                        weight.slice_assign([63..64, 0..4], poison)
                    });
                }
                param
            }
        }

        let scratch = Scratch::create();
        let path = scratch.0.join("poison");
        let decoder = fixture(46, 16 * 1024 * 1024).map(&mut PoisonToken);
        let mut tokenizer: serde_json::Value = serde_json::from_slice(TOKENIZER).unwrap();
        tokenizer["special_ids"]["pad"] = 9.into();
        tokenizer["vocabulary"].as_array_mut().unwrap().swap(0, 9);
        save_model_bundle(&path, &decoder, &serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        let model = VerifiedRaceModel::load(&path).unwrap();
        let mut scheduler = RequestScheduler::new(model.clone(), 2, 6).unwrap();
        let a = scheduler.admit(SessionId(1)).unwrap();
        let b = scheduler.admit(SessionId(2)).unwrap();
        assert!(matches!(
            scheduler.queue(&a, &[]),
            Err(SchedulerError::EmptyChunk)
        ));
        assert!(matches!(
            scheduler.queue(&a, &[1; 7]),
            Err(SchedulerError::ChunkTooWide {
                tokens: 7,
                maximum: 6
            })
        ));
        assert!(
            matches!(scheduler.queue(&a, &[9]), Err(SchedulerError::InvalidTokens(error)) if matches!(*error, PrefillError::PaddingToken { index: 0 }))
        );
        assert!(
            matches!(scheduler.queue(&a, &[64]), Err(SchedulerError::InvalidTokens(error)) if matches!(*error, PrefillError::TokenOutsideVocabulary { id: 64, .. }))
        );
        scheduler.queue(&a, &[1, 0, 3]).unwrap();
        assert!(matches!(
            scheduler.queue(&a, &[4]),
            Err(SchedulerError::AlreadyQueued)
        ));
        scheduler.queue(&b, &[1, 14]).unwrap();
        run(&mut scheduler);
        let baseline = layer_bits(live(&scheduler, &a));
        let b_baseline = layer_bits(live(&scheduler, &b));
        assert!(matches!(
            scheduler.queue(&a, &[4; 6]),
            Err(SchedulerError::Cache(CacheError::PositionLimit {
                end: 9,
                limit: 8
            }))
        ));
        scheduler.queue(&a, &[4]).unwrap();
        scheduler.queue(&b, &[13, 63]).unwrap();
        let failed = run(&mut scheduler);
        assert!(matches!(failed.error, Some(PrefillError::NonfiniteOutput)));
        assert!(
            failed
                .outcomes
                .iter()
                .all(|(_, outcome)| matches!(outcome, RequestOutcome::Retry))
        );
        assert_eq!(scheduler.position(&a).unwrap(), 3);
        assert_eq!(scheduler.position(&b).unwrap(), 2);
        assert_eq!(layer_bits(live(&scheduler, &a)), baseline);
        assert_eq!(layer_bits(live(&scheduler, &b)), b_baseline);

        scheduler.queue(&a, &[4]).unwrap();
        scheduler.queue(&b, &[13, 63]).unwrap();
        let failed = scheduler.start().unwrap().unwrap();
        assert_eq!(scheduler.cancel(&b).unwrap(), Cancellation::InFlight);
        let report = scheduler.finish(&mut failed.run()).unwrap();
        assert!(matches!(report.error, Some(PrefillError::NonfiniteOutput)));
        assert!(
            report
                .outcomes
                .iter()
                .any(|(handle, outcome)| handle.index() == a.index()
                    && matches!(outcome, RequestOutcome::Retry))
        );
        assert!(
            report
                .outcomes
                .iter()
                .any(|(handle, outcome)| handle.index() == b.index()
                    && matches!(outcome, RequestOutcome::Cancelled))
        );
        assert_eq!(layer_bits(live(&scheduler, &a)), baseline);
        assert!(matches!(
            scheduler.position(&b),
            Err(SchedulerError::StaleSlot)
        ));
        scheduler.queue(&a, &[4]).unwrap();
        let success = run(&mut scheduler);
        assert_standalone(
            &model,
            &scheduler,
            &a,
            &success.outcomes[0].1,
            &[1, 0, 3, 4],
        );
        assert_eq!(scheduler.admit(SessionId(3)).unwrap().index(), b.index());
    }

    #[test]
    fn abandoned_work_releases_capacity_only_after_ownership_ends() {
        let scratch = Scratch::create();
        let model = export(&scratch.0.join("model"), 46);
        let mut scheduler = RequestScheduler::new(model, 1, 4).unwrap();
        let a = scheduler.admit(SessionId(1)).unwrap();
        scheduler.queue(&a, &[1]).unwrap();
        let job = scheduler.start().unwrap().unwrap();
        assert_eq!(scheduler.cancel(&a).unwrap(), Cancellation::InFlight);
        assert!(matches!(
            scheduler.admit(SessionId(2)),
            Err(SchedulerError::Saturated)
        ));
        drop(job);
        let b = scheduler.admit(SessionId(2)).unwrap();
        assert!(b.generation() > a.generation());
        assert!(matches!(
            scheduler.position(&a),
            Err(SchedulerError::StaleSlot)
        ));
        scheduler.queue(&b, &[1]).unwrap();
        let completion = scheduler.start().unwrap().unwrap().run();
        assert!(matches!(
            scheduler.admit(SessionId(3)),
            Err(SchedulerError::Saturated)
        ));
        drop(completion);
        let c = scheduler.admit(SessionId(3)).unwrap();
        assert!(c.generation() > b.generation());
        scheduler.queue(&c, &[1]).unwrap();
        let mut discarded = scheduler.start().unwrap().unwrap().discard();
        assert!(matches!(
            scheduler.admit(SessionId(4)),
            Err(SchedulerError::Saturated)
        ));
        assert!(matches!(
            scheduler.finish(&mut discarded).unwrap().outcomes[0].1,
            RequestOutcome::Discarded
        ));
        assert!(scheduler.admit(SessionId(4)).unwrap().generation() > c.generation());
    }

    #[test]
    fn rectangle_budget_splits_ready_lanes_and_preserves_singleton_admission() {
        let scratch = Scratch::create();
        let path = scratch.0.join("budget");
        save_model_bundle(&path, &fixture(46, 11_592), TOKENIZER).unwrap();
        let model = VerifiedRaceModel::load(&path).unwrap();
        let mut scheduler = RequestScheduler::new(model, 2, 8).unwrap();
        let a = scheduler.admit(SessionId(1)).unwrap();
        let b = scheduler.admit(SessionId(2)).unwrap();
        scheduler.queue(&a, &[1; 8]).unwrap();
        scheduler.queue(&b, &[3]).unwrap();
        for _ in 0..2 {
            let job = scheduler.start().unwrap().unwrap();
            assert_eq!(job.request_count(), 1);
            assert!(scheduler.finish(&mut job.run()).unwrap().error.is_none());
        }
        assert_eq!(scheduler.position(&a).unwrap(), 8);
        assert_eq!(scheduler.position(&b).unwrap(), 1);
    }
}
