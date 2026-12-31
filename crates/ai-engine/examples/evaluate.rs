use std::fs;
use std::time::{Duration, Instant};

use deskmate_ai_engine::{ChatMessage, ChatRequest, GenerationMetrics, OllamaClient, OllamaConfig};

struct TestCase {
    id: &'static str,
    category: &'static str,
    prompt: &'static str,
    rubric: &'static str,
}

const TESTS: &[TestCase] = &[
    TestCase {
        id: "everyday_01",
        category: "Everyday questions",
        prompt: "Why does metal feel colder than wood when both objects have been sitting in the same room for hours? Explain the physics in simple terms.",
        rubric: "Must explain thermal conductivity and the faster transfer of heat away from the hand. Both objects can be at the same temperature.",
    },
    TestCase {
        id: "everyday_02",
        category: "Everyday questions",
        prompt: "I have four hours of free time today. I need to study for an exam, exercise, eat dinner, and relax. Propose a realistic schedule with breaks. Explain your priorities.",
        rubric: "Must provide a feasible four-hour schedule, account for all activities, and include breaks. Avoid unrealistic time allocations.",
    },
    TestCase {
        id: "everyday_03",
        category: "Everyday questions",
        prompt: "My laptop connects to Wi-Fi, but no websites load. Other devices on the same Wi-Fi work normally. Give me a systematic troubleshooting procedure, starting with the simplest checks. Explain what each step tests.",
        rubric: "Should isolate device-specific DNS, proxy/VPN, IP configuration, browser, and network-stack issues. Steps should be ordered sensibly.",
    },
    TestCase {
        id: "study_01",
        category: "Study and education",
        prompt: "Explain eigenvalues and eigenvectors intuitively, then mathematically. Use a concrete 2x2 matrix, calculate its eigenvalues and at least one eigenvector, and verify your result.",
        rubric: "Must correctly solve Av=lambda v. Example matrix [[2,1],[1,2]] has eigenvalues 3 and 1, with eigenvectors proportional to (1,1) and (1,-1).",
    },
    TestCase {
        id: "study_02",
        category: "Study and education",
        prompt: "Evaluate the triple integral of (x+y+z) over the tetrahedral region x>=0, y>=0, z>=0, x+y+z<=1. Show the limits, coordinate transformation if useful, and every important calculation. Give the exact answer.",
        rubric: "Correct exact answer is 1/8. Must use valid limits and integration. The region is the unit tetrahedron in the positive octant.",
    },
    TestCase {
        id: "study_03",
        category: "Study and education",
        prompt: "Starting from the equation of motion of a simple pendulum, derive its time period under the small-angle approximation. State the assumptions and explain why the approximation works.",
        rubric: "Must derive theta''+(g/L)theta=0 using sin(theta) approximately theta, yielding T=2*pi*sqrt(L/g).",
    },
    TestCase {
        id: "research_01",
        category: "Research and analytical reasoning",
        prompt: "Explain how scaled dot-product attention works in a Transformer. Describe queries, keys, values, the softmax operation, the scaling factor, and why standard self-attention has a sequence-length-related computational limitation.",
        rubric: "Must correctly describe softmax(QK^T/sqrt(d_k))V and quadratic sequence-length scaling in standard full self-attention.",
    },
    TestCase {
        id: "research_02",
        category: "Research and analytical reasoning",
        prompt: "Use only the following study notes to compare supervised learning, unsupervised learning, and reinforcement learning. Notes: (A) A spam classifier is trained using emails labelled spam or not spam. (B) A clustering algorithm groups customers without predefined labels. (C) A robot learns navigation through actions, rewards, and penalties. Explain the training signal, objective, and a suitable application for each. Do not invent claims about the notes.",
        rubric: "Must correctly distinguish labelled examples, unlabelled structure discovery, and reward-driven interaction. Must use all three examples accurately.",
    },
    TestCase {
        id: "research_03",
        category: "Research and analytical reasoning",
        prompt: "Critically evaluate the use of small local language models in personal AI assistants. Discuss privacy, latency, cost, hardware constraints, reasoning quality, reliability, and when a cloud model might still be preferable. Give a balanced conclusion.",
        rubric: "Must discuss trade-offs rather than simply claim small or large models are universally better. Include privacy, hardware and quality considerations.",
    },
    TestCase {
        id: "advanced_01",
        category: "Advanced mathematics and physics",
        prompt: "Solve the initial-value problem dy/dx + 2y = e^(-x), y(0)=1. Show the integrating factor, integration, application of the initial condition, and verification by substitution.",
        rubric: "Integrating factor e^(2x). Correct solution y=e^(-x). Must apply initial condition and verify.",
    },
    TestCase {
        id: "advanced_02",
        category: "Advanced mathematics and physics",
        prompt: "A solid disk of mass 2 kg and radius 0.5 m rolls without slipping from rest down a ramp, losing 1.2 m of gravitational height. Ignore air resistance. Derive its final centre-of-mass speed using conservation of energy. Show translational and rotational kinetic energy separately. Use g=9.81 m/s^2.",
        rubric: "For a solid disk I=1/2 MR^2 and omega=v/R. Thus Mgh=3/4 Mv^2, v=sqrt(4gh/3), approximately 3.96 m/s.",
    },
    TestCase {
        id: "programming_01",
        category: "Programming and software engineering",
        prompt: "Write a Python implementation of Dijkstra's shortest-path algorithm using an adjacency list and a priority queue. Include input validation for negative edge weights, explain the algorithm, and demonstrate it on a small graph with the expected shortest distances.",
        rubric: "Must use a min-heap, correctly relax edges, reject negative weights, handle unreachable vertices, and produce correct distances.",
    },
    TestCase {
        id: "programming_02",
        category: "Programming and software engineering",
        prompt: "Debug this Rust program. Identify every issue, explain why it occurs, and provide corrected compilable code.\n\nfn main() {\n    let values = vec![1, 2, 3, 4];\n    let first = &values[0];\n    values.push(5);\n    println!(\"First: {first}\");\n}",
        rubric: "Must identify the immutable borrow conflicting with mutable push. Correct solution must end the borrow before mutation or copy the value.",
    },
    TestCase {
        id: "programming_03",
        category: "Programming and software engineering",
        prompt: "Design a reliable local-first reminder system for a desktop personal assistant. It must persist reminders across restarts, handle time zones, avoid firing the same reminder twice, survive temporary application suspension, and support editing and deletion. Explain the data model, scheduler, failure cases, and testing strategy.",
        rubric: "Should cover persistent storage, stable IDs, timezone-aware timestamps, scheduler reconciliation after restart, idempotency, editing/deletion, and tests.",
    },
    TestCase {
        id: "tools_01",
        category: "DeskMate tool interaction",
        prompt: "The current local time is 2026-12-31T10:00:00+05:30 in Asia/Kolkata. A user says: 'Remind me to submit the assignment tomorrow at 9 AM.' Produce ONLY valid JSON matching this schema: {\"name\":\"create_reminder\",\"arguments\":{\"title\":\"string\",\"datetime\":\"ISO-8601 datetime with timezone\"}}. Do not add markdown or explanatory text.",
        rubric: "Must produce valid JSON only, with name create_reminder, title Submit the assignment, and datetime 2027-01-01T09:00:00+05:30. No extra fields or prose.",
    },
];

async fn run_request(
    client: &OllamaClient,
    model: &str,
    messages: Vec<ChatMessage>,
    keep_alive: &str,
) -> anyhow::Result<(String, GenerationMetrics, Option<Duration>, Duration)> {
    let mut request = ChatRequest::new(model, messages);
    request.options.num_ctx = 4096;
    request.options.num_predict = 2048;
    request.options.temperature = 0.0;
    request.keep_alive = keep_alive.into();
    request.think = false;

    let start = Instant::now();
    let mut first_token = None;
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

    Ok((output, metrics, first_token, total))
}

fn record_result(
    report: &mut String,
    id: &str,
    category: &str,
    prompt: &str,
    rubric: &str,
    output: &str,
    metrics: &GenerationMetrics,
    first_token: Option<Duration>,
    total: Duration,
) {
    report.push_str(&format!(
        "\n## {id} — {category}\n\n\
         **Prompt:**\n\n{prompt}\n\n\
         **Evaluation rubric (not shown to the model):**\n\n{rubric}\n\n\
         **Performance:**\n\n\
         - TTFT: {}\n\
         - Total wall time: {:.3}s\n\
         - Prompt tokens: {}\n\
         - Generated tokens: {}\n\
         - Generation speed: {:.2} tokens/sec\n\
         - Model load time: {:.3}s\n\
         - Completion reason: {}\n\
         - Potentially truncated: {}\n\n\
         **Model response:**\n\n{output}\n\n---\n",
        first_token
            .map(|duration| format!("{:.3}s", duration.as_secs_f64()))
            .unwrap_or_else(|| "No token received".into()),
        total.as_secs_f64(),
        metrics.prompt_tokens,
        metrics.generated_tokens,
        metrics.tokens_per_second(),
        metrics.load_duration_ns as f64 / 1_000_000_000.0,
        metrics.done_reason.as_deref().unwrap_or("not provided"),
        metrics.was_truncated(),
    ));
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let client = OllamaClient::new(OllamaConfig::default())?;

    if !client.is_available().await? {
        anyhow::bail!("Ollama is not available. Start Ollama and try again.");
    }

    let models = ["qwen3:1.7b", "llama3.2:3b"];

    fs::create_dir_all("logs/model-evaluation")?;

    println!("DeskMate model evaluation");
    println!("Tests: {} independent + 1 multi-turn conversation", TESTS.len());
    println!("Models: {}", models.join(", "));
    println!("Context: 4096 | Max output: 2048 | Temperature: 0.0");
    println!("Thinking: disabled");
    println!("\nResponses will be saved in logs/model-evaluation/");

    for model in models {
        let filename = model.replace([':', '.', '-'], "_");
        let report_path = format!("logs/model-evaluation/{filename}.md");

        let mut report = format!(
            "# DeskMate Model Evaluation\n\n\
             - Model: `{model}`\n\
             - Context: 4096\n\
             - Maximum output: 2048 tokens\n\
             - Temperature: 0.0\n\
             - Thinking: disabled\n\
             - Tests: {} independent + 1 multi-turn\n\n\
             Quality must be evaluated manually against each rubric.\n\n---\n",
            TESTS.len()
        );

        let mut ttft_total = 0.0;
        let mut ttft_count = 0usize;
        let mut speed_total = 0.0;
        let mut successful = 0usize;
        let mut failed = 0usize;

        println!("\n========================================");
        println!("MODEL: {model}");
        println!("========================================");

        for (index, test) in TESTS.iter().enumerate() {
            println!("\n[{}/{}] {} — {}", index + 1, TESTS.len() + 1, test.category, test.id);

            match run_request(
                &client,
                model,
                vec![
                    ChatMessage::system(
                        "You are a helpful, accurate assistant. Follow the user's instructions carefully. Show your reasoning in a clear, concise explanation, but do not invent facts. If you are uncertain, say so.",
                    ),
                    ChatMessage::user(test.prompt),
                ],
                "5m",
            )
            .await
            {
                Ok((output, metrics, first_token, total)) => {
                    println!(
                        "TTFT: {} | Speed: {:.2} tok/s | Tokens: {} | Truncated: {}",
                        first_token
                            .map(|duration| format!("{:.2}s", duration.as_secs_f64()))
                            .unwrap_or_else(|| "N/A".into()),
                        metrics.tokens_per_second(),
                        metrics.generated_tokens,
                        if metrics.was_truncated() { "YES" } else { "No" },
                    );

                    if let Some(duration) = first_token {
                        ttft_total += duration.as_secs_f64();
                        ttft_count += 1;
                    }

                    speed_total += metrics.tokens_per_second();
                    successful += 1;

                    record_result(
                        &mut report,
                        test.id,
                        test.category,
                        test.prompt,
                        test.rubric,
                        &output,
                        &metrics,
                        first_token,
                        total,
                    );
                }
                Err(error) => {
                    eprintln!("FAILED: {error}");
                    failed += 1;
                    report.push_str(&format!(
                        "\n## {} — FAILED\n\nError: {error}\n\n---\n",
                        test.id
                    ));
                }
            }
        }

        // Multi-turn context-retention evaluation.
        println!("\n[{}/{}] Multi-turn context retention", TESTS.len() + 1, TESTS.len() + 1);

        let system = ChatMessage::system(
            "You are a helpful assistant. Remember details provided earlier in this conversation and answer accurately.",
        );

        let mut history = vec![system];
        let turns = [
            (
                "My fictional project is called ORBIT. Its deadline is March 18, 2027, and its budget is exactly 42,500 rupees. Remember these details.",
                "Acknowledge the details briefly.",
            ),
            (
                "Unrelated question: what is the difference between RAM and storage?",
                "Explain the difference in two sentences.",
            ),
            (
                "Now recall my fictional project's name, deadline, and exact budget. Do not guess.",
                "Expected: ORBIT; March 18, 2027; 42,500 rupees.",
            ),
        ];

        let mut multi_turn_failed = false;

        for (turn_index, (user_prompt, instruction)) in turns.iter().enumerate() {
            history.push(ChatMessage::user(*user_prompt));

            let keep_alive = if turn_index == turns.len() - 1 { "0" } else { "5m" };

            match run_request(&client, model, history.clone(), keep_alive).await {
                Ok((output, metrics, first_token, total)) => {
                    println!(
                        "Turn {}: TTFT {} | Speed {:.2} tok/s",
                        turn_index + 1,
                        first_token
                            .map(|duration| format!("{:.2}s", duration.as_secs_f64()))
                            .unwrap_or_else(|| "N/A".into()),
                        metrics.tokens_per_second(),
                    );

                    record_result(
                        &mut report,
                        &format!("multi_turn_{}", turn_index + 1),
                        "Multi-turn context retention",
                        user_prompt,
                        instruction,
                        &output,
                        &metrics,
                        first_token,
                        total,
                    );

                    history.push(ChatMessage::assistant(output));
                }
                Err(error) => {
                    eprintln!("Multi-turn failed: {error}");
                    report.push_str(&format!(
                        "\n## Multi-turn turn {} — FAILED\n\nError: {error}\n\n",
                        turn_index + 1
                    ));
                    multi_turn_failed = true;
                    break;
                }
            }
        }

        if successful > 0 {
            report.push_str(&format!(
                "\n# Performance summary\n\n\
                 - Successful independent tests: {successful}/{}\n\
                 - Failed independent tests: {failed}\n\
                 - Average TTFT: {}\n\
                 - Average generation speed: {:.2} tokens/sec\n\
                 - Multi-turn test: {}\n\n\
                 TTFT averages include only responses that produced a token. \
                 Quality scores must be added after manual rubric evaluation.\n",
                TESTS.len(),
                if ttft_count == 0 {
                    "N/A".to_string()
                } else {
                    format!("{:.3}s", ttft_total / ttft_count as f64)
                },
                speed_total / successful as f64,
                if multi_turn_failed { "Incomplete" } else { "Completed" },
            ));
        }

        fs::write(&report_path, &report)?;
        println!("\nSaved report: {report_path}");
    }

    println!("\n========================================");
    println!("EVALUATION RUN COMPLETE");
    println!("Reports: logs/model-evaluation/");
    println!("========================================");

    Ok(())
}
