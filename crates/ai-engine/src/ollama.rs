use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use futures_util::StreamExt;
use reqwest::{Client, Url};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug)]
pub struct OllamaConfig {
    pub base_url: String,
    pub connect_timeout: Duration,
    /// Longest wait for the first response, which includes a cold model load.
    pub first_token_timeout: Duration,
    /// Longest silence allowed between streamed chunks.
    pub idle_timeout: Duration,
}

impl Default for OllamaConfig {
    fn default() -> Self {
        Self {
            base_url: "http://127.0.0.1:11434".to_string(),
            connect_timeout: Duration::from_secs(3),
            first_token_timeout: Duration::from_secs(120),
            idle_timeout: Duration::from_secs(45),
        }
    }
}

#[derive(Clone)]
pub struct OllamaClient {
    client: Client,
    base_url: Url,
    first_token_timeout: Duration,
    idle_timeout: Duration,
}

/// Failures worth explaining differently to the user.
#[derive(Debug)]
pub enum OllamaError {
    NotRunning,
    ModelMissing(String),
    Stalled(Duration),
}

impl std::fmt::Display for OllamaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotRunning => {
                write!(f, "Ollama isn't running. Start it with `ollama serve`, then ask again.")
            }
            Self::ModelMissing(model) => {
                write!(f, "The model {model} isn't installed. Run `ollama pull {model}`.")
            }
            Self::Stalled(after) => {
                write!(f, "Ollama stopped responding for {} seconds.", after.as_secs())
            }
        }
    }
}

impl std::error::Error for OllamaError {}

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
    pub top_p: Option<f32>,
}

impl Default for GenerationOptions {
    fn default() -> Self {
        Self { num_ctx: 4096, num_predict: 512, temperature: 0.6, top_p: None }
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
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f32>,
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
            // Ollama is local; a system proxy must never see conversations.
            .no_proxy()
            .build()
            .context("Failed to create Ollama HTTP client")?;

        Ok(Self {
            client,
            base_url,
            first_token_timeout: config.first_token_timeout,
            idle_timeout: config.idle_timeout,
        })
    }

    pub async fn is_available(&self) -> Result<bool> {
        let url = self.endpoint("api/version")?;

        match self.client.get(url).send().await {
            Ok(response) => Ok(response.status().is_success()),
            Err(error) if error.is_connect() => Ok(false),
            Err(error) => Err(error).context("Ollama health check failed"),
        }
    }

    /// Names of the locally installed models.
    pub async fn installed_models(&self) -> Result<Vec<String>> {
        #[derive(Deserialize)]
        struct Tags {
            models: Vec<Tag>,
        }
        #[derive(Deserialize)]
        struct Tag {
            name: String,
        }

        let url = self.endpoint("api/tags")?;
        let send = self.client.get(url).timeout(Duration::from_secs(5)).send();
        let response = send.await.map_err(connection_error)?;
        let tags: Tags = response
            .error_for_status()
            .context("Ollama rejected the request")?
            .json()
            .await
            .context("Unexpected model list from Ollama")?;
        Ok(tags.models.into_iter().map(|tag| tag.name).collect())
    }

    /// Loads a model into memory ahead of the first question.
    ///
    /// `num_ctx` must match later requests, or Ollama reloads the model.
    pub async fn preload(&self, model: &str, keep_alive: &str, num_ctx: u32) -> Result<()> {
        let body = serde_json::json!({
            "model": model,
            "keep_alive": keep_alive,
            "options": { "num_ctx": num_ctx },
        });
        let url = self.endpoint("api/generate")?;
        let send = self.client.post(url).json(&body).send();
        let response = tokio::time::timeout(self.first_token_timeout, send)
            .await
            .map_err(|_| OllamaError::Stalled(self.first_token_timeout))?
            .map_err(connection_error)?;
        check(response, model)?.bytes().await.context("Ollama preload was interrupted")?;
        Ok(())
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
                top_p: request.options.top_p,
            },
        };

        let send = self.client.post(url).json(&payload).send();
        let response = tokio::time::timeout(self.first_token_timeout, send)
            .await
            .map_err(|_| OllamaError::Stalled(self.first_token_timeout))?
            .map_err(connection_error)?;

        let mut stream = check(response, &request.model)?.bytes_stream();
        let mut buffer = Vec::with_capacity(8192);
        let mut metrics = GenerationMetrics::default();
        let mut received_done = false;

        let mut patience = self.first_token_timeout;

        while let Some(chunk) = tokio::time::timeout(patience, stream.next())
            .await
            .map_err(|_| OllamaError::Stalled(patience))?
        {
            patience = self.idle_timeout;
            let chunk = chunk.context("Ollama stream interrupted")?;
            buffer.extend_from_slice(&chunk);

            while let Some(newline) = buffer.iter().position(|byte| *byte == b'\n') {
                let line: Vec<u8> = buffer.drain(..=newline).collect();

                if let Some(done) = process_line(&line, &mut on_token, &mut metrics)? {
                    received_done = done;
                }
            }
        }

        if !buffer.is_empty()
            && let Some(done) = process_line(&buffer, &mut on_token, &mut metrics)?
        {
            received_done = done;
        }

        if !received_done {
            return Err(anyhow!("Ollama stream ended before completion"));
        }

        Ok(metrics)
    }

    /// Streams generated tokens through an asynchronous callback.
    ///
    /// Unlike `chat_stream`, this method awaits each callback before
    /// processing more output, allowing consumers to apply backpressure.
    pub async fn chat_stream_async<F, Fut>(
        &self,
        request: &ChatRequest,
        mut on_token: F,
    ) -> Result<GenerationMetrics>
    where
        F: FnMut(String) -> Fut,
        Fut: std::future::Future<Output = ()>,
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
                top_p: request.options.top_p,
            },
        };

        let send = self.client.post(url).json(&payload).send();
        let response = tokio::time::timeout(self.first_token_timeout, send)
            .await
            .map_err(|_| OllamaError::Stalled(self.first_token_timeout))?
            .map_err(connection_error)?;

        let mut stream = check(response, &request.model)?.bytes_stream();
        let mut buffer = Vec::with_capacity(8192);
        let mut metrics = GenerationMetrics::default();
        let mut received_done = false;
        let mut patience = self.first_token_timeout;

        while let Some(chunk) = tokio::time::timeout(patience, stream.next())
            .await
            .map_err(|_| OllamaError::Stalled(patience))?
        {
            patience = self.idle_timeout;
            let chunk = chunk.context("Ollama stream interrupted")?;
            buffer.extend_from_slice(&chunk);

            while let Some(newline) = buffer.iter().position(|byte| *byte == b'\n') {
                let line: Vec<u8> = buffer.drain(..=newline).collect();

                if let Some(done) = process_line_async(&line, &mut on_token, &mut metrics).await? {
                    received_done = done;
                }
            }
        }

        if !buffer.is_empty()
            && let Some(done) = process_line_async(&buffer, &mut on_token, &mut metrics).await?
        {
            received_done = done;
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

fn connection_error(error: reqwest::Error) -> anyhow::Error {
    if error.is_connect() {
        OllamaError::NotRunning.into()
    } else {
        anyhow::Error::new(error).context("Could not reach Ollama")
    }
}

fn check(response: reqwest::Response, model: &str) -> Result<reqwest::Response> {
    if response.status() == reqwest::StatusCode::NOT_FOUND {
        return Err(OllamaError::ModelMissing(model.to_owned()).into());
    }
    response.error_for_status().context("Ollama rejected the request")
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

    if let Some(message) = chunk.message
        && !message.content.is_empty()
    {
        on_token(&message.content);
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

async fn process_line_async<F, Fut>(
    line: &[u8],
    on_token: &mut F,
    metrics: &mut GenerationMetrics,
) -> Result<Option<bool>>
where
    F: FnMut(String) -> Fut,
    Fut: std::future::Future<Output = ()>,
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

    if let Some(message) = chunk.message
        && !message.content.is_empty()
    {
        on_token(message.content).await;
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
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::TcpListener,
    };

    /// Serves one canned HTTP response, optionally never finishing the body.
    async fn server(status: &str, body: &'static str, hang: bool) -> OllamaClient {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let length = body.len() + usize::from(hang) * 100;
        let head = format!("HTTP/1.1 {status}\r\nContent-Length: {length}\r\n\r\n");
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let _ = socket.read(&mut [0; 4096]).await;
            socket.write_all(head.as_bytes()).await.unwrap();
            socket.write_all(body.as_bytes()).await.unwrap();
            if hang {
                tokio::time::sleep(Duration::from_secs(30)).await;
            }
        });
        OllamaClient::new(OllamaConfig {
            base_url: format!("http://{address}"),
            idle_timeout: Duration::from_millis(100),
            ..OllamaConfig::default()
        })
        .unwrap()
    }

    async fn ask(client: &OllamaClient) -> (String, Result<GenerationMetrics>) {
        let request = ChatRequest::new("test", vec![ChatMessage::user("hi")]);
        let mut reply = String::new();
        let result = client.chat_stream(&request, |token| reply.push_str(token)).await;
        (reply, result)
    }

    #[tokio::test]
    async fn streams_a_reply_over_http() {
        let body = "{\"message\":{\"content\":\"Hel\"},\"done\":false}\n\
                    {\"message\":{\"content\":\"lo\"},\"done\":false}\n{\"done\":true}\n";
        let (reply, result) = ask(&server("200 OK", body, false).await).await;
        assert_eq!(reply, "Hello");
        result.unwrap();
    }

    #[tokio::test]
    async fn async_streaming_delivers_tokens_and_completion_metrics() {
        let body = concat!(
            "{\"message\":{\"content\":\"Hel\"},\"done\":false}\n",
            "{\"message\":{\"content\":\"lo\"},\"done\":false}\n",
            "{\"done\":true,\"done_reason\":\"stop\",\"eval_count\":2}\n"
        );

        let client = server("200 OK", body, false).await;
        let request = ChatRequest::new("test", vec![ChatMessage::user("hi")]);
        let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();

        let metrics = client
            .chat_stream_async(&request, |token| {
                let sender = sender.clone();
                async move {
                    sender.send(token).unwrap();
                }
            })
            .await
            .unwrap();

        drop(sender);

        let mut reply = String::new();
        while let Some(token) = receiver.recv().await {
            reply.push_str(&token);
        }

        assert_eq!(reply, "Hello");
        assert_eq!(metrics.generated_tokens, 2);
        assert_eq!(metrics.done_reason.as_deref(), Some("stop"));
    }

    #[tokio::test]
    async fn gives_up_on_a_stalled_stream() {
        let body = "{\"message\":{\"content\":\"Hel\"},\"done\":false}\n";
        let (_, result) = ask(&server("200 OK", body, true).await).await;
        let error = result.unwrap_err();
        assert!(matches!(error.downcast_ref(), Some(OllamaError::Stalled(_))), "{error:#}");
    }

    #[tokio::test]
    async fn explains_a_missing_model() {
        let (_, result) = ask(&server("404 Not Found", "", false).await).await;
        assert!(result.unwrap_err().to_string().contains("ollama pull test"));
    }

    #[tokio::test]
    async fn explains_that_ollama_is_not_running() {
        let client = OllamaClient::new(OllamaConfig {
            base_url: "http://127.0.0.1:9".into(),
            ..OllamaConfig::default()
        })
        .unwrap();
        let (_, result) = ask(&client).await;
        assert!(matches!(result.unwrap_err().downcast_ref(), Some(OllamaError::NotRunning)));
    }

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
