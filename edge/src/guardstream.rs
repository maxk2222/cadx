//! response body wrapper that carries the admission permit inside the
//! byte stream — the slot is released when upstream ends OR the client
//! disconnects (axum drops the body either way). Without this the permit
//! would die at handler return and parallelism would be uncapped exactly
//! where the GPU cost lives: during generation.

use crate::admission::Permit;
use bytes::Bytes;
use futures_util::Stream;
use std::pin::Pin;
use std::task::{Context, Poll};

pub struct GuardedStream<S> {
    inner: S,
    // never read — its Drop is the whole point
    #[allow(dead_code)]
    permit: Permit,
}

impl<S> GuardedStream<S> {
    pub fn new(inner: S, permit: Permit) -> Self {
        Self { inner, permit }
    }
}

impl<S> Stream for GuardedStream<S>
where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Unpin,
{
    type Item = Result<Bytes, reqwest::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.inner).poll_next(cx)
    }
}
