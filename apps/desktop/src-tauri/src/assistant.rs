//! One reply: stream from Ollama to the panel and into the speech pipeline.

use std::{
    sync::{Arc, atomic::Ordering},
    time::Instant,
};

use deskmate_ai_engine::{
    ChatProvider, GenerationOptions, OllamaClient, ProviderChatMessage, ProviderChatRequest,
    ProviderError, ProviderEvent, ProviderGenerationMetrics, ProviderGenerationOptions,
};
use deskmate_assistant_core::Turn;
use deskmate_voice_engine::{
    pipeline::{SpeechPipeline, Utterance},
    speech_text::SpeechStream,
};
use futures_util::StreamExt;
use tauri::AppHandle;

use crate::{events, runtime::Shared};

const KEEP_ALIVE: &str = "30m";

#[derive(Clone)]
pub struct Assistant {
    pub client: OllamaClient,
    pub provider: Arc<dyn ChatProvider>,
    pub model: String,
    pub speech: SpeechPipeline,
    pub shared: Arc<Shared>,
}

/// Releases the turn if the task ends without handing it to the speech pipeline.
struct Release {
    shared: Arc<Shared>,
    id: Option<u64>,
}

impl Drop for Release {
    fn drop(&mut self) {
        if let Some(id) = self.id {
            self.shared.turns.end(id);
        }
    }
}

impl Assistant {
    /// Loads the model while the user is still speaking.
    pub fn warm_up(&self) {
        let client = self.client.clone();
        let model = self.model.clone();
        tauri::async_runtime::spawn(async move {
            let started = Instant::now();
            let context = GenerationOptions::default().num_ctx;
            match client.preload(&model, KEEP_ALIVE, context).await {
                Ok(()) => tracing::debug!(
                    target: "dm::llm",
                    ms = started.elapsed().as_millis(),
                    "Model resident"
                ),
                Err(error) => tracing::warn!(target: "dm::llm", "Preload failed: {error:#}"),
            }
        });
    }

    /// Reports early if Ollama or the model is unavailable.
    pub fn health_check(&self, app: AppHandle) {
        let client = self.client.clone();
        let model = self.model.clone();
        let shared = Arc::clone(&self.shared);
        tauri::async_runtime::spawn(async move {
            let problem = match client.installed_models().await {
                Ok(models) if models.iter().any(|name| same_model(name, &model)) => {
                    tracing::info!(target: "dm::llm", model, "Ollama online");
                    return;
                }
                Ok(_) => deskmate_ai_engine::OllamaError::ModelMissing(model).to_string(),
                Err(error) => error.to_string(),
            };
            tracing::warn!(target: "dm::llm", "{problem}");
            shared.set_problem(Some(problem.clone()));
            crate::window::show(&app);
            events::assistant_error(&app, &problem);
        });
    }

    /// Starts replying to one transcript.
    pub fn respond(&self, app: &AppHandle, turn: Arc<Turn>, text: String) {
        let this = self.clone();
        let app = app.clone();
        this.shared.mark_request();
        this.shared.set_problem(None);
        this.shared.replies.fetch_add(1, Ordering::Relaxed);

        tauri::async_runtime::spawn(async move { this.run(&app, &turn, text).await });
    }

    async fn run(&self, app: &AppHandle, turn: &Turn, text: String) {
        let mut release = Release { shared: Arc::clone(&self.shared), id: Some(turn.id) };
        let utterance = Utterance { turn: turn.id, cancel: Arc::clone(&turn.cancel_flag) };
        let messages = self
            .shared
            .history()
            .request(&text)
            .into_iter()
            .map(|message| ProviderChatMessage { role: message.role, content: message.content })
            .collect();

        let request = ProviderChatRequest {
            model: self.model.clone(),
            messages,
            options: ProviderGenerationOptions::default(),
        };

        tracing::info!(
            target: "dm::llm",
            model = %self.model,
            messages = request.messages.len(),
            "Generating"
        );

        let started = Instant::now();
        let mut first_token = None;
        let mut reply = String::new();
        let mut speech = SpeechStream::new();
        let mut speech_alive = true;

        let generation = tokio::select! {
            biased;
            () = turn.cancelled() => None,
            result = self.provider.generate(request) => Some(result),
        };

        let outcome: Option<Result<ProviderGenerationMetrics, ProviderError>> = match generation {
            None => None,
            Some(Err(error)) => Some(Err(error)),
            Some(Ok(mut stream)) => {
                let mut result = None;

                loop {
                    let next = tokio::select! {
                        biased;
                        () = turn.cancelled() => break,
                        item = stream.next() => item,
                    };

                    match next {
                        Some(Ok(ProviderEvent::TextDelta(token))) => {
                            if turn.is_cancelled() {
                                break;
                            }

                            first_token.get_or_insert_with(|| started.elapsed());
                            reply.push_str(&token);
                            events::token(app, turn.id, &token);

                            for chunk in speech.push(&token) {
                                speech_alive &= self.speech.speak(&utterance, chunk);
                            }
                        }
                        Some(Ok(ProviderEvent::Completed(metrics))) => {
                            result = Some(Ok(metrics));
                            break;
                        }
                        Some(Err(error)) => {
                            result = Some(Err(error));
                            break;
                        }
                        None => {
                            result = Some(Err(ProviderError::Protocol(
                                "Provider stream ended without a completion event".into(),
                            )));
                            break;
                        }
                    }
                }

                result
            }
        };

        match outcome {
            None => {
                tracing::info!(
                    target: "dm::llm",
                    characters = reply.len(),
                    "Reply interrupted"
                );
                self.shared.history().record(text, reply);
            }
            Some(Ok(metrics)) => {
                tracing::info!(
                    target: "dm::llm",
                    first_token_ms = first_token.map_or(0, |d| d.as_millis()),
                    tokens = ?metrics.generated_tokens,
                    tok_per_s = ?metrics.tokens_per_second(),
                    "Generation complete"
                );

                if metrics.was_truncated() {
                    tracing::warn!(target: "dm::llm", "Reply hit the length limit");
                }

                events::complete(app, turn.id, &reply, metrics.was_truncated());
                self.shared.history().record(text, reply);
            }
            Some(Err(error)) => {
                tracing::error!(target: "dm::llm", "Generation failed: {error}");
                events::assistant_error(app, &error.to_string());
            }
        }

        for chunk in speech.finish() {
            speech_alive &= self.speech.speak(&utterance, chunk);
        }

        // The pipeline releases the turn once the last chunk has been heard.
        speech_alive &= self.speech.finish(&utterance);

        if speech_alive {
            release.id = None;
        } else {
            tracing::error!(target: "dm::tts", "The speech threads are no longer running");
            events::assistant_error(app, "Voice output stopped working. Restart DeskMate.");
        }
    }
}

/// Ollama reports untagged models as `name:latest`.
fn same_model(installed: &str, wanted: &str) -> bool {
    installed == wanted || installed.strip_suffix(":latest") == Some(wanted)
}

#[cfg(test)]
mod tests {
    use super::same_model;

    #[test]
    fn matches_the_implicit_latest_tag() {
        assert!(same_model("qwen3:1.7b", "qwen3:1.7b"));
        assert!(same_model("phi:latest", "phi"));
        assert!(!same_model("qwen3:4b", "qwen3:1.7b"));
    }
}
