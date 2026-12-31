use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use futures_util::StreamExt;
use reqwest::{Client, Url};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug)]
pub struct OllamaConfig {
    pub base_url: String,
    pub connect_timeout: Duration,
}

impl Default for OllamaConfig {
    fn default() -> Self {
        Self {
            base_url: "http://127.0.0.1:11434".to_string(),
            connect_timeout: Duration::from_secs(3),
        }
    }
}

#[derive(Clone)]
pub struct OllamaClient {
    client: Client,
    base_url: Url,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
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
    pub num_ctx: u32,
    pub num_predict: u32,
    pub temperature: f32,
}

impl Default for GenerationOptions {
    fn default() -> Self {
        Self { num_ctx: 4096, num_predict: 512, temperature: 0.6 }
    }
}

#[derive(Clone, Debug)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub options: GenerationOptions,
    pub keep_alive: String,
    pub think: bool,
}

impl ChatRequest {
    pub fn new(model: impl Into<String>, messages: Vec<ChatMessage>) -> Self {
        Self {
            model: model.into(),
            messages,
            options: GenerationOptions::default(),
            keep_alive: "30m".into(),
            think: false,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct GenerationMetrics {
    pub prompt_tokens: u64,
    pub generated_tokens: u64,
    pub prompt_duration_ns: u64,
    pub generation_duration_ns: u64,
    pub total_duration_ns: u64,
    pub load_duration_ns: u64,
    pub done_reason: Option<String>,
}

impl GenerationMetrics {
    /// Returns true when Ollama stopped generation because the output limit was reached.
    pub fn was_truncated(&self) -> bool {
        self.done_reason.as_deref() == Some("length")
    }

    pub fn tokens_per_second(&self) -> f64 {
        if self.generation_duration_ns == 0 {
            return 0.0;
        }

        self.generated_tokens as f64 / (self.generation_duration_ns as f64 / 1_000_000_000.0)
    }
}

#[derive(Serialize)]
struct OllamaChatPayload<'a> {
    model: &'a str,
    messages: &'a [ChatMessage],
    stream: bool,
    think: bool,
    keep_alive: &'a str,
    options: OllamaOptions,
}

#[derive(Serialize)]
struct OllamaOptions {
    num_ctx: u32,
    num_predict: u32,
    temperature: f32,
}

#[derive(Deserialize)]
struct OllamaStreamChunk {
    message: Option<OllamaStreamMessage>,
    done: bool,
    #[serde(default)]
    done_reason: Option<String>,
    #[serde(default)]
    prompt_eval_count: u64,
    #[serde(default)]
    eval_count: u64,
    #[serde(default)]
    prompt_eval_duration: u64,
    #[serde(default)]
    eval_duration: u64,
    #[serde(default)]
    total_duration: u64,
    #[serde(default)]
    load_duration: u64,
    error: Option<String>,
}

#[derive(Deserialize)]
struct OllamaStreamMessage {
    content: String,
}

impl OllamaClient {
    pub fn new(config: OllamaConfig) -> Result<Self> {
        let base_url = Url::parse(&config.base_url).context("Invalid Ollama base URL")?;

        let client = Client::builder()
            .connect_timeout(config.connect_timeout)
            .pool_idle_timeout(Duration::from_secs(90))
            .pool_max_idle_per_host(2)
            .build()
            .context("Failed to create Ollama HTTP client")?;

        Ok(Self { client, base_url })
    }

    pub async fn is_available(&self) -> Result<bool> {
        let url = self.endpoint("api/version")?;

        match self.client.get(url).send().await {
            Ok(response) => Ok(response.status().is_success()),
            Err(error) if error.is_connect() => Ok(false),
            Err(error) => Err(error).context("Ollama health check failed"),
        }
    }

    pub async fn chat_stream<F>(
        &self,
        request: &ChatRequest,
        mut on_token: F,
    ) -> Result<GenerationMetrics>
    where
        F: FnMut(&str),
    {
        if request.model.trim().is_empty() {
            return Err(anyhow!("Model name cannot be empty"));
        }

        if request.messages.is_empty() {
            return Err(anyhow!("Chat requires at least one message"));
        }

        if request.options.num_ctx == 0 || request.options.num_predict == 0 {
            return Err(anyhow!("Context and prediction limits must be non-zero"));
        }

        let url = self.endpoint("api/chat")?;

        let payload = OllamaChatPayload {
            model: &request.model,
            messages: &request.messages,
            stream: true,
            think: request.think,
            keep_alive: &request.keep_alive,
            options: OllamaOptions {
                num_ctx: request.options.num_ctx,
                num_predict: request.options.num_predict,
                temperature: request.options.temperature,
            },
        };

        let response = self
            .client
            .post(url)
            .json(&payload)
            .send()
            .await
            .context("Failed to connect to Ollama")?
            .error_for_status()
            .context("Ollama rejected the chat request")?;

        let mut stream = response.bytes_stream();
        let mut buffer = Vec::with_capacity(8192);
        let mut metrics = GenerationMetrics::default();
        let mut received_done = false;

        while let Some(chunk) = stream.next().await {
            let chunk = chunk.context("Ollama stream interrupted")?;
            buffer.extend_from_slice(&chunk);

            while let Some(newline) = buffer.iter().position(|byte| *byte == b'\n') {
                let line: Vec<u8> = buffer.drain(..=newline).collect();

                if let Some(done) = process_line(&line, &mut on_token, &mut metrics)? {
                    received_done = done;
                }
            }
        }

        if !buffer.is_empty() {
            if let Some(done) = process_line(&buffer, &mut on_token, &mut metrics)? {
                received_done = done;
            }
        }

        if !received_done {
            return Err(anyhow!("Ollama stream ended before completion"));
        }

        Ok(metrics)
    }

    fn endpoint(&self, path: &str) -> Result<Url> {
        self.base_url.join(path).context("Failed to construct Ollama endpoint")
    }
}

fn process_line<F>(
    line: &[u8],
    on_token: &mut F,
    metrics: &mut GenerationMetrics,
) -> Result<Option<bool>>
where
    F: FnMut(&str),
{
    let line = std::str::from_utf8(line).context("Ollama returned invalid UTF-8")?.trim();

    if line.is_empty() {
        return Ok(None);
    }

    let chunk: OllamaStreamChunk =
        serde_json::from_str(line).context("Invalid Ollama stream response")?;

    if let Some(error) = chunk.error {
        return Err(anyhow!("Ollama error: {error}"));
    }

    if let Some(message) = chunk.message {
        if !message.content.is_empty() {
            on_token(&message.content);
        }
    }

    if chunk.done {
        metrics.done_reason = chunk.done_reason;
        metrics.prompt_tokens = chunk.prompt_eval_count;
        metrics.generated_tokens = chunk.eval_count;
        metrics.prompt_duration_ns = chunk.prompt_eval_duration;
        metrics.generation_duration_ns = chunk.eval_duration;
        metrics.total_duration_ns = chunk.total_duration;
        metrics.load_duration_ns = chunk.load_duration;

        return Ok(Some(true));
    }

    Ok(Some(false))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_streamed_content() {
        let mut output = String::new();
        let mut metrics = GenerationMetrics::default();

        let line = br#"{"message":{"content":"Hello"},"done":false}"#;

        process_line(line, &mut |token| output.push_str(token), &mut metrics).unwrap();

        assert_eq!(output, "Hello");
    }

    #[test]
    fn parses_completion_metrics() {
        let mut metrics = GenerationMetrics::default();

        let line = br#"{
            "done":true,
            "done_reason":"stop",
            "prompt_eval_count":12,
            "eval_count":30,
            "prompt_eval_duration":1000000,
            "eval_duration":2000000000,
            "total_duration":3000000000,
            "load_duration":500000000
        }"#;

        process_line(line, &mut |_| {}, &mut metrics).unwrap();

        assert_eq!(metrics.done_reason.as_deref(), Some("stop"));
        assert!(!metrics.was_truncated());
        assert_eq!(metrics.prompt_tokens, 12);
        assert_eq!(metrics.generated_tokens, 30);
        assert_eq!(metrics.generation_duration_ns, 2_000_000_000);
        assert!((metrics.tokens_per_second() - 15.0).abs() < 0.001);
    }

    #[test]
    fn detects_output_limit_truncation() {
        let mut metrics = GenerationMetrics::default();

        let line = br#"{"done":true,"done_reason":"length","eval_count":2048}"#;

        process_line(line, &mut |_| {}, &mut metrics).unwrap();

        assert_eq!(metrics.done_reason.as_deref(), Some("length"));
        assert!(metrics.was_truncated());
        assert_eq!(metrics.generated_tokens, 2048);
    }

    #[test]
    fn rejects_ollama_errors() {
        let mut metrics = GenerationMetrics::default();

        let line = br#"{"error":"model not found","done":true}"#;

        assert!(process_line(line, &mut |_| {}, &mut metrics).is_err());
    }
}
