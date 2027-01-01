//! Object-safe asynchronous interface implemented by AI providers.

use std::{future::Future, pin::Pin};

use futures_util::Stream;

use crate::{
    error::ProviderError,
    types::{ChatRequest, GenerationMetrics},
};

pub type ProviderFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

pub type ChatStream =
    Pin<Box<dyn Stream<Item = Result<ProviderEvent, ProviderError>> + Send + 'static>>;

#[derive(Clone, Debug)]
pub enum ProviderEvent {
    TextDelta(String),
    Completed(GenerationMetrics),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProviderCapabilities {
    pub streaming: bool,
    pub cancellation: bool,
}

pub trait ChatProvider: Send + Sync {
    fn generate<'a>(
        &'a self,
        request: ChatRequest,
    ) -> ProviderFuture<'a, Result<ChatStream, ProviderError>>;

    fn health_check(&self) -> ProviderFuture<'_, Result<(), ProviderError>>;

    fn capabilities(&self) -> ProviderCapabilities;
}
