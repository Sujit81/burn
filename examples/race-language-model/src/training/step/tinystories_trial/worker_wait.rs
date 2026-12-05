//! Scoped Rayon wait policies used only by the standalone CPU trial.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use burn::serde::Serialize;
use clap::ValueEnum;

pub(super) const WORKERS: usize = 3;

/// How idle peers wait for work during the trial update loop.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, ValueEnum)]
#[serde(crate = "burn::serde", rename_all = "snake_case")]
pub enum WorkerWait {
    #[default]
    Park,
    Spin,
}

pub(super) fn on_pool<T: Send>(
    work: impl FnOnce() -> T + Send,
) -> Result<T, rayon::ThreadPoolBuildError> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(WORKERS)
        .thread_name(|index| format!("trial-rayon-{index}"))
        .build_scoped(rayon::ThreadBuilder::run, |pool| pool.install(work))
}

pub(super) fn during_training<T>(wait: WorkerWait, work: impl FnOnce() -> T) -> (T, usize) {
    if wait == WorkerWait::Park {
        return (work(), 0);
    }
    let coordinator = rayon::current_thread_index().expect("trial owns a Rayon worker");
    assert_eq!(rayon::current_num_threads(), WORKERS);
    let polling = AtomicBool::new(true);
    let started = AtomicUsize::new(0);
    let result = rayon::in_place_scope(|scope| {
        let _stop = StopPolling(&polling);
        scope.spawn_broadcast(|_, peer| {
            if peer.index() != coordinator {
                started.fetch_add(1, Ordering::Release);
                while polling.load(Ordering::Acquire) {
                    if rayon::yield_now() != Some(rayon::Yield::Executed) {
                        std::hint::spin_loop();
                    }
                }
            }
        });
        // Start with the same number of polling peers even for very short updates.
        while started.load(Ordering::Acquire) < WORKERS - 1 {
            std::hint::spin_loop();
        }
        work()
    });
    (result, started.into_inner())
}

struct StopPolling<'a>(&'a AtomicBool);

impl Drop for StopPolling<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use std::panic::catch_unwind;

    use super::*;

    #[test]
    fn polling_peers_join_after_return_error_and_panic() {
        on_pool(|| {
            let run = || rayon::join(rayon::current_num_threads, || 13);
            assert_eq!(during_training(WorkerWait::Park, run), ((3, 13), 0));
            assert_eq!(during_training(WorkerWait::Spin, run), ((3, 13), 2));
            assert_eq!(
                during_training(WorkerWait::Spin, || Err::<(), _>("stopped")),
                (Err("stopped"), 2)
            );
            assert!(
                catch_unwind(|| during_training(WorkerWait::Spin, || panic!("trial unwind")))
                    .is_err()
            );
            assert_eq!(during_training(WorkerWait::Spin, run), ((3, 13), 2));
        })
        .unwrap();
    }
}
