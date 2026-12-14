//! bounded concurrency admission — contract §5: when the server is at
//! capacity the answer is an honest `503 {loading, retry_after_s}` after
//! a bounded queue wait, never a silent hang. The python sidecar uses a
//! semaphore pool; the edge uses an atomic in-flight counter so the
//! `llm_max_concurrent` overlay can shrink as well as grow without
//! semaphore-resize gymnastics.
//!
//! The permit travels INTO the response stream: a streaming completion
//! occupies its slot until the last SSE byte is delivered or the client
//! disconnects — releasing at handler return would uncap parallelism
//! exactly where the cost lives.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// shared counter — the permit holds one Arc, the registry the other;
/// decrement-on-drop is what makes the bound real
struct Counter {
    in_flight: AtomicUsize,
}

pub struct Admission {
    counter: Arc<Counter>,
    limit: Arc<AtomicUsize>,
    queue_wait_ms: Arc<AtomicU64>,
}

/// RAII permit — decrement on drop, wherever the drop happens (handler
/// error, stream end, client disconnect).
pub struct Permit {
    counter: Arc<Counter>,
}

impl Drop for Permit {
    fn drop(&mut self) {
        self.counter.in_flight.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Admission {
    pub fn new(limit: Arc<AtomicUsize>, queue_wait_ms: Arc<AtomicU64>) -> Self {
        Self {
            counter: Arc::new(Counter {
                in_flight: AtomicUsize::new(0),
            }),
            limit,
            queue_wait_ms,
        }
    }

    pub fn in_flight(&self) -> usize {
        self.counter.in_flight.load(Ordering::SeqCst)
    }

    /// try-admit immediately; on saturation wait in small slices up to
    /// the configured queue budget. Returns None on timeout — the caller
    /// maps that to the contract's honest 503, carrying retry_after_s
    /// derived from the same budget.
    pub async fn acquire(self: &Arc<Self>) -> Option<Permit> {
        let deadline =
            Instant::now() + Duration::from_millis(self.queue_wait_ms.load(Ordering::SeqCst));
        loop {
            let limit = self.limit.load(Ordering::SeqCst).max(1);
            let mut cur = self.counter.in_flight.load(Ordering::SeqCst);
            loop {
                if cur >= limit {
                    break;
                }
                match self.counter.in_flight.compare_exchange_weak(
                    cur,
                    cur + 1,
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                ) {
                    Ok(_) => {
                        return Some(Permit {
                            counter: Arc::clone(&self.counter),
                        });
                    }
                    Err(actual) => cur = actual,
                }
            }
            if Instant::now() >= deadline {
                return None;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    }
}
