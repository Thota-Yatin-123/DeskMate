//! Adapter exposing the existing Ollama client through ChatProvider.

use std::{
    pin::Pin,
    task::{Context, Poll},
    time::Duration,
};

use futures_util::Stream;
use tokio::sync::mpsc;

use crate::{
    error::ProviderError,
    ollama::{OllamaClient, OllamaError},
    provider::{ChatProvider, ChatStream, ProviderCapabilities, ProviderEvent, ProviderFuture},
    types::{ChatRequest, GenerationMetrics},
};

/// Settings specific to the local Ollama provider.
#[derive(Clone, Debug)]
pub struct OllamaProviderConfig {
    pub context_window: u32,
    pub keep_alive: String,
    pub think: bool,
}

impl Default for OllamaProviderConfig {
    fn default() -> Self {
        Self { context_window: 4096, keep_alive: "30m".into(), think: false }
    }
}

/// Existing Ollama client exposed through the provider-independent contract.
#[derive(Clone)]
pub struct OllamaProvider {
    client: OllamaClient,
    config: OllamaProviderConfig,
}

impl OllamaProvider {
    pub fn new(client: OllamaClient) -> Self {
        Self::with_config(client, OllamaProviderConfig::default())
    }

    pub fn with_config(client: OllamaClient, config: OllamaProviderConfig) -> Self {
        Self { client, config }
    }
}

/// Owns the background task so dropping the stream cancels generation.
struct AbortOnDropStream {
    receiver: mpsc::Receiver<Result<ProviderEvent, ProviderError>>,
    task: tokio::task::JoinHandle<()>,
}

impl Stream for AbortOnDropStream {
    type Item = Result<ProviderEvent, ProviderError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.receiver.poll_recv(cx)
    }
}

impl Drop for AbortOnDropStream {
    fn drop(&mut self) {
        self.task.abort();
    }
}

impl ChatProvider for OllamaProvider {
    fn generate<'a>(
        &'a self,
        request: ChatRequest,
    ) -> ProviderFuture<'a, Result<ChatStream, ProviderError>> {
        Box::pin(async move {
            if request.model.trim().is_empty() {
                return Err(ProviderError::InvalidRequest("Model name cannot be empty".into()));
            }

            if request.messages.is_empty() {
                return Err(ProviderError::InvalidRequest(
                    "Chat requires at least one message".into(),
                ));
            }

            if request.options.max_output_tokens == Some(0) {
                return Err(ProviderError::InvalidRequest(
                    "Maximum output tokens must be non-zero".into(),
                ));
            }

            if self.config.context_window == 0 {
                return Err(ProviderError::InvalidRequest(
                    "Ollama context window must be non-zero".into(),
                ));
            }

            if self.config.keep_alive.trim().is_empty() {
                return Err(ProviderError::InvalidRequest(
                    "Ollama keep-alive setting cannot be empty".into(),
                ));
            }

            let client = self.client.clone();
            let config = self.config.clone();
            let (sender, receiver) = mpsc::channel(32);

            let task = tokio::spawn(async move {
                let legacy_messages = request
                    .messages
                    .into_iter()
                    .map(|message| crate::ollama::ChatMessage {
                        role: message.role,
                        content: message.content,
                    })
                    .collect();

                let mut legacy_request =
                    crate::ollama::ChatRequest::new(request.model, legacy_messages);

                legacy_request.options.num_ctx = config.context_window;
                legacy_request.options.num_predict =
                    request.options.max_output_tokens.unwrap_or(512);
                legacy_request.options.temperature = request.options.temperature.unwrap_or(0.6);
                legacy_request.options.top_p = request.options.top_p;
                legacy_request.keep_alive = config.keep_alive;
                legacy_request.think = config.think;

                let result = client
                    .chat_stream_async(&legacy_request, |token| {
                        let sender = sender.clone();
                        async move {
                            let _ = sender.send(Ok(ProviderEvent::TextDelta(token))).await;
                        }
                    })
                    .await;

                match result {
                    Ok(metrics) => {
                        let _ = sender
                            .send(Ok(ProviderEvent::Completed(convert_metrics(metrics))))
                            .await;
                    }
                    Err(error) => {
                        let _ = sender.send(Err(convert_error(error))).await;
                    }
                }
            });

            let stream = AbortOnDropStream { receiver, task };
            Ok(Box::pin(stream) as ChatStream)
        })
    }

    fn health_check(&self) -> ProviderFuture<'_, Result<(), ProviderError>> {
        Box::pin(async move {
            match self.client.is_available().await {
                Ok(true) => Ok(()),
                Ok(false) => Err(ProviderError::Unavailable("Ollama is not running".into())),
                Err(error) => Err(ProviderError::Internal(error.to_string())),
            }
        })
    }

    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities { streaming: true, cancellation: true }
    }
}

fn convert_metrics(metrics: crate::ollama::GenerationMetrics) -> GenerationMetrics {
    GenerationMetrics {
        prompt_tokens: Some(metrics.prompt_tokens),
        generated_tokens: Some(metrics.generated_tokens),
        prompt_duration: Some(Duration::from_nanos(metrics.prompt_duration_ns)),
        generation_duration: Some(Duration::from_nanos(metrics.generation_duration_ns)),
        total_duration: Some(Duration::from_nanos(metrics.total_duration_ns)),
        model_load_duration: Some(Duration::from_nanos(metrics.load_duration_ns)),
        finish_reason: metrics.done_reason,
    }
}

fn convert_error(error: anyhow::Error) -> ProviderError {
    if let Some(ollama_error) = error.downcast_ref::<OllamaError>() {
        return match ollama_error {
            OllamaError::NotRunning => ProviderError::Unavailable(ollama_error.to_string()),
            OllamaError::ModelMissing(model) => ProviderError::ModelUnavailable(model.clone()),
            OllamaError::Stalled(duration) => ProviderError::Timeout(format!(
                "Ollama did not respond within {} seconds",
                duration.as_secs()
            )),
        };
    }

    ProviderError::Internal(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::StreamExt;
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::TcpListener,
    };

    async fn mock_client(status: &str, body: &'static str) -> OllamaClient {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let status = status.to_owned();

        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = [0; 4096];
            let _ = socket.read(&mut request).await;

            let response = format!(
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );

            let _ = socket.write_all(response.as_bytes()).await;
        });

        OllamaClient::new(crate::ollama::OllamaConfig {
            base_url: format!("http://{address}"),
            ..Default::default()
        })
        .unwrap()
    }

    fn request() -> ChatRequest {
        ChatRequest::new("test-model", vec![crate::types::ChatMessage::user("Hello")])
    }

    #[tokio::test]
    async fn streams_text_and_completion_events() {
        let body = concat!(
            "{\"message\":{\"content\":\"Hello\"},\"done\":false}\n",
            "{\"message\":{\"content\":\" world\"},\"done\":false}\n",
            "{\"done\":true,\"done_reason\":\"stop\",",
            "\"prompt_eval_count\":5,\"eval_count\":2,",
            "\"prompt_eval_duration\":1000000,",
            "\"eval_duration\":2000000000,",
            "\"total_duration\":3000000000,",
            "\"load_duration\":500000000}\n"
        );

        let client = mock_client("200 OK", body).await;
        let provider = OllamaProvider::new(client);
        let mut stream = provider.generate(request()).await.unwrap();

        let mut text = String::new();
        let mut completed = false;

        while let Some(event) = stream.next().await {
            match event.unwrap() {
                ProviderEvent::TextDelta(delta) => text.push_str(&delta),
                ProviderEvent::Completed(metrics) => {
                    completed = true;
                    assert_eq!(metrics.prompt_tokens, Some(5));
                    assert_eq!(metrics.generated_tokens, Some(2));
                    assert_eq!(metrics.finish_reason.as_deref(), Some("stop"));
                    assert_eq!(metrics.generation_duration, Some(Duration::from_secs(2)));
                }
            }
        }

        assert_eq!(text, "Hello world");
        assert!(completed);
    }

    #[tokio::test]
    async fn bounded_channel_preserves_all_tokens_for_a_slow_consumer() {
        const TOKEN_COUNT: usize = 48;

        let mut body = String::new();
        let mut expected = String::new();

        for index in 0..TOKEN_COUNT {
            let token = format!("[{index:02}]");
            expected.push_str(&token);
            body.push_str(&format!("{{\"message\":{{\"content\":\"{token}\"}},\"done\":false}}\n"));
        }

        body.push_str("{\"done\":true,\"done_reason\":\"stop\"}\n");

        let body: &'static str = Box::leak(body.into_boxed_str());
        let client = mock_client("200 OK", body).await;
        let provider = OllamaProvider::new(client);
        let mut stream = provider.generate(request()).await.unwrap();

        let mut received = String::new();
        let mut token_count = 0;

        while let Some(event) = tokio::time::timeout(Duration::from_secs(5), stream.next())
            .await
            .expect("timed out waiting for provider event")
        {
            match event.unwrap() {
                ProviderEvent::TextDelta(token) => {
                    received.push_str(&token);
                    token_count += 1;

                    // Simulate a consumer that cannot keep up with generation.
                    tokio::time::sleep(Duration::from_millis(2)).await;
                }
                ProviderEvent::Completed(metrics) => {
                    assert_eq!(metrics.finish_reason.as_deref(), Some("stop"));
                }
            }
        }

        assert_eq!(token_count, TOKEN_COUNT);
        assert_eq!(received, expected);
    }

    #[tokio::test]
    async fn maps_missing_model_errors() {
        let client = mock_client("404 Not Found", "").await;
        let provider = OllamaProvider::new(client);
        let mut stream = provider.generate(request()).await.unwrap();

        let event = stream.next().await.unwrap();
        assert!(matches!(
            event,
            Err(ProviderError::ModelUnavailable(model)) if model == "test-model"
        ));
    }

    #[tokio::test]
    async fn reports_unavailable_ollama() {
        let client = OllamaClient::new(crate::ollama::OllamaConfig {
            base_url: "http://127.0.0.1:9".into(),
            ..Default::default()
        })
        .unwrap();

        let provider = OllamaProvider::new(client);

        assert!(matches!(provider.health_check().await, Err(ProviderError::Unavailable(_))));
    }

    #[tokio::test]
    async fn advertises_streaming_and_cancellation() {
        let client = mock_client("200 OK", "{\"done\":true}\n").await;
        let provider = OllamaProvider::new(client);

        let capabilities = provider.capabilities();

        assert!(capabilities.streaming);
        assert!(capabilities.cancellation);
    }

    #[tokio::test]
    async fn dropping_stream_aborts_generation_task() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (closed_tx, closed_rx) = tokio::sync::oneshot::channel();

        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = [0; 4096];
            let _ = socket.read(&mut request).await;

            socket
                .write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
                .await
                .unwrap();

            let chunk = b"{\"message\":{\"content\":\"Hello\"},\"done\":false}\n";
            let header = format!("{:X}\r\n", chunk.len());

            socket.write_all(header.as_bytes()).await.unwrap();
            socket.write_all(chunk).await.unwrap();
            socket.write_all(b"\r\n").await.unwrap();

            let mut byte = [0; 1];
            let _ = socket.read(&mut byte).await;
            let _ = closed_tx.send(());
        });

        let client = OllamaClient::new(crate::ollama::OllamaConfig {
            base_url: format!("http://{address}"),
            idle_timeout: Duration::from_secs(5),
            ..Default::default()
        })
        .unwrap();

        let provider = OllamaProvider::new(client);
        let mut stream = provider.generate(request()).await.unwrap();

        let event = tokio::time::timeout(Duration::from_secs(2), stream.next())
            .await
            .expect("timed out waiting for first token")
            .expect("stream ended")
            .unwrap();

        assert!(matches!(event, ProviderEvent::TextDelta(text) if text == "Hello"));

        drop(stream);

        tokio::time::timeout(Duration::from_secs(2), closed_rx)
            .await
            .expect("server did not observe connection closure")
            .expect("server task ended without reporting closure");
    }
}
