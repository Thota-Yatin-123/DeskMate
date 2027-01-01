//! Local AI inference provider abstractions.
#![forbid(unsafe_code)]

pub mod error;
pub mod provider;
pub mod providers;
pub mod types;

pub mod ollama;

pub use ollama::{
    ChatMessage, ChatRequest, GenerationMetrics, GenerationOptions, OllamaClient, OllamaConfig,
    OllamaError,
};

// Provider-independent API.
pub use error::ProviderError;
pub use provider::{ChatProvider, ChatStream, ProviderCapabilities, ProviderEvent};
pub use providers::ollama::{OllamaProvider, OllamaProviderConfig};
pub use types::{
    ChatMessage as ProviderChatMessage, ChatRequest as ProviderChatRequest,
    GenerationMetrics as ProviderGenerationMetrics, GenerationOptions as ProviderGenerationOptions,
};
