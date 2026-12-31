use std::time::{Duration, Instant};

use deskmate_ai_engine::{ChatMessage, ChatRequest, OllamaClient, OllamaConfig};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let client = OllamaClient::new(OllamaConfig::default())?;

    if !client.is_available().await? {
        anyhow::bail!("Ollama is not available");
    }

    let models = ["qwen3:1.7b", "phi4-mini:latest", "qwen3:4b", "gemma3:4b", "llama3.2:3b"];

    let prompt = "Explain why increasing a language model's context length does not \
automatically make inference faster. Give three practical ways to reduce latency \
on a laptop with 8GB RAM. Distinguish prompt processing from token generation. \
Keep your answer under 150 words.";

    for model in models {
        println!("\n========================================");
        println!("MODEL: {model}");
        println!("========================================");

        for run in 1..=2 {
            let mut request = ChatRequest::new(model, vec![ChatMessage::user(prompt)]);

            request.options.num_ctx = 4096;
            request.options.num_predict = 192;
            request.options.temperature = 0.2;
            request.keep_alive = if run == 2 { "0" } else { "5m" }.into();

            let start = Instant::now();
            let mut first_token: Option<Duration> = None;
            let mut output = String::new();

            let metrics = client
                .chat_stream(&request, |token| {
                    if first_token.is_none() {
                        first_token = Some(start.elapsed());
                    }
                    output.push_str(token);
                })
                .await?;

            let total = start.elapsed();

            println!("\n--- Run {run} ---");
            println!("Time to first token: {:?}", first_token.unwrap_or_default());
            println!("Total wall time: {total:?}");
            println!("Prompt tokens: {}", metrics.prompt_tokens);
            println!("Generated tokens: {}", metrics.generated_tokens);
            println!("Generation speed: {:.2} tokens/sec", metrics.tokens_per_second());
            println!("Model load time: {:.2}s", metrics.load_duration_ns as f64 / 1_000_000_000.0);
            println!("\nRESPONSE:\n{output}");
        }
    }

    Ok(())
}
