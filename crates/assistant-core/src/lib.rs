//! Conversation and assistant orchestration.

#![forbid(unsafe_code)]

mod conversation;
mod history;
mod turns;

pub use conversation::{Conversation, Effect, Input, Phase, Status};
pub use history::{History, SYSTEM_PROMPT};
pub use turns::{Turn, TurnRegistry};
