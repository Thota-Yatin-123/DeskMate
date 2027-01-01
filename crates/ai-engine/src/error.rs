//! Errors shared by AI providers.

use std::{error::Error, fmt};

#[derive(Debug)]
pub enum ProviderError {
    InvalidRequest(String),
    Unavailable(String),
    Authentication(String),
    ModelUnavailable(String),
    RateLimited { retry_after: Option<u64> },
    Timeout(String),
    Cancelled,
    Protocol(String),
    Internal(String),
}

impl fmt::Display for ProviderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRequest(message) => write!(f, "Invalid AI request: {message}"),
            Self::Unavailable(message) => write!(f, "AI provider unavailable: {message}"),
            Self::Authentication(message) => write!(f, "AI authentication failed: {message}"),
            Self::ModelUnavailable(model) => write!(f, "AI model unavailable: {model}"),
            Self::RateLimited { retry_after: Some(seconds) } => {
                write!(f, "AI provider rate limit reached. Retry after {seconds} seconds.")
            }
            Self::RateLimited { retry_after: None } => {
                write!(f, "AI provider rate limit reached.")
            }
            Self::Timeout(message) => write!(f, "AI request timed out: {message}"),
            Self::Cancelled => write!(f, "AI request cancelled."),
            Self::Protocol(message) => write!(f, "AI provider protocol error: {message}"),
            Self::Internal(message) => write!(f, "AI provider error: {message}"),
        }
    }
}

impl Error for ProviderError {}
