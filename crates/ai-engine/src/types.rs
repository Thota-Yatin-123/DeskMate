//! Provider-independent AI request and response types.

use std::time::Duration;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self { role: "system".into(), content: content.into() }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self { role: "user".into(), content: content.into() }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self { role: "assistant".into(), content: content.into() }
    }
}

#[derive(Clone, Debug)]
pub struct GenerationOptions {
    pub max_output_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
}

impl Default for GenerationOptions {
    fn default() -> Self {
        Self { max_output_tokens: Some(512), temperature: Some(0.6), top_p: None }
    }
}

#[derive(Clone, Debug)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub options: GenerationOptions,
}

impl ChatRequest {
    pub fn new(model: impl Into<String>, messages: Vec<ChatMessage>) -> Self {
        Self { model: model.into(), messages, options: GenerationOptions::default() }
    }
}

#[derive(Clone, Debug, Default)]
pub struct GenerationMetrics {
    pub prompt_tokens: Option<u64>,
    pub generated_tokens: Option<u64>,
    pub prompt_duration: Option<Duration>,
    pub generation_duration: Option<Duration>,
    pub total_duration: Option<Duration>,
    pub model_load_duration: Option<Duration>,
    pub finish_reason: Option<String>,
}

impl GenerationMetrics {
    pub fn was_truncated(&self) -> bool {
        matches!(self.finish_reason.as_deref(), Some("length" | "max_tokens"))
    }

    pub fn tokens_per_second(&self) -> Option<f64> {
        let tokens = self.generated_tokens?;
        let duration = self.generation_duration?;
        let seconds = duration.as_secs_f64();

        (seconds > 0.0).then_some(tokens as f64 / seconds)
    }
}
