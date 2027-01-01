//! Bounded conversation memory.
//!
//! Without a bound, the prompt eventually exceeds the model's context window
//! and Ollama silently truncates it, which can drop the system prompt.

use std::collections::VecDeque;

use deskmate_ai_engine::ChatMessage;

pub const SYSTEM_PROMPT: &str = "You are Dots, DeskMate's local voice assistant. \
    Speak like a natural, helpful person having a conversation. \
    Use clear, everyday English and complete sentences. \
    Keep answers concise unless the user asks for detail. \
    Output plain text suitable for being spoken aloud. \
    Never use Markdown, bold, italics, asterisks, hashtags, backticks, \
    tables, code fences, or decorative formatting. \
    Avoid bullet lists; explain things naturally in sentences. \
    Do not announce that you are an AI or describe your response format. \
    Do not include stage directions or pronunciation instructions. \
    You cannot yet set reminders, timers or alarms, save notes, or control \
    the computer. If asked to, say so plainly instead of claiming you did.";

/// Roughly 2,500 tokens, leaving room in a 4,096-token context for the system
/// prompt and a 512-token reply.
const MAX_CHARS: usize = 9_000;

#[derive(Debug, Default)]
pub struct History {
    exchanges: VecDeque<(String, String)>,
}

impl History {
    /// Builds the messages for a new request.
    pub fn request(&self, user: &str) -> Vec<ChatMessage> {
        let mut messages = vec![ChatMessage::system(SYSTEM_PROMPT)];
        for (question, answer) in &self.exchanges {
            messages.push(ChatMessage::user(question.clone()));
            messages.push(ChatMessage::assistant(answer.clone()));
        }
        messages.push(ChatMessage::user(user));
        messages
    }

    /// Stores a completed (or interrupted) exchange and drops the oldest ones.
    pub fn record(&mut self, user: String, assistant: String) {
        if assistant.trim().is_empty() {
            return;
        }
        self.exchanges.push_back((user, assistant));
        while self.exchanges.len() > 1 && self.chars() > MAX_CHARS {
            self.exchanges.pop_front();
        }
    }

    fn chars(&self) -> usize {
        self.exchanges.iter().map(|(q, a)| q.chars().count() + a.chars().count()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_the_system_prompt_and_newest_exchanges() {
        let mut history = History::default();
        for index in 0..20 {
            history.record(format!("q{index}"), "x".repeat(1_000));
        }
        let messages = history.request("now");
        assert_eq!(messages[0].role, "system");
        assert_eq!(messages.last().unwrap().content, "now");
        assert!(messages.len() < 20);
        assert_eq!(messages[messages.len() - 3].content, "q19");
    }

    #[test]
    fn ignores_replies_that_never_arrived() {
        let mut history = History::default();
        history.record("hello".into(), "  ".into());
        assert_eq!(history.request("again").len(), 2);
    }
}
