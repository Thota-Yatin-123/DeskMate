//! Local AI inference provider abstractions.
#![forbid(unsafe_code)]

pub mod ollama;

pub use ollama::{
    ChatMessage, ChatRequest, GenerationMetrics, GenerationOptions, OllamaClient, OllamaConfig,
    OllamaError,
};
