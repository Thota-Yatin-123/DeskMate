//! The runtime console: one aligned, colour-coded line per meaningful event.
//!
//! Subsystems are chosen with `target: "dm::<name>"`. Conversation text is
//! never logged; only sizes and timings are.
//!
//! `RUST_LOG=dm=debug` shows more detail. `NO_COLOR` disables colour.

use std::{
    fmt,
    io::{IsTerminal, Write},
};

use tracing::{
    Event, Level, Subscriber,
    field::{Field, Visit},
};
use tracing_subscriber::{
    EnvFilter,
    fmt::{FmtContext, FormatEvent, FormatFields, format::Writer},
    registry::LookupSpan,
};

const DEFAULT_FILTER: &str = "info,ort=warn,tao=warn,wry=warn,hyper=warn,reqwest=warn";

pub fn init() {
    let colour = colour_enabled();
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(DEFAULT_FILTER)),
        )
        .with_writer(std::io::stderr)
        .event_format(Console { colour })
        .init();
}

fn colour_enabled() -> bool {
    std::io::stderr().is_terminal() && std::env::var_os("NO_COLOR").is_none()
}

/// Printed once at start-up.
pub fn banner() {
    let (accent, dim, reset) = if colour_enabled() {
        ("\x1b[38;5;80m", "\x1b[38;5;244m", "\x1b[0m")
    } else {
        ("", "", "")
    };
    let version = env!("CARGO_PKG_VERSION");
    let _ = writeln!(
        std::io::stderr(),
        "\n{accent}   · • ● • ·    D E S K M A T E{reset}\n\
         {accent}  •  ●   ●  •   {reset}{dim}Dots voice core {version}{reset}\n\
         {accent}   · • ● • ·    {reset}{dim}on-device inference, no cloud{reset}\n\
         {dim}{}{reset}",
        "─".repeat(64)
    );
}

struct Console {
    colour: bool,
}

/// Label and 256-colour index for a subsystem.
fn subsystem(target: &str) -> (&str, u8) {
    match target.strip_prefix("dm::") {
        Some("sys") => ("CORE", 253),
        Some("model") => ("MODEL", 176),
        Some("audio") => ("AUDIO", 75),
        Some("wake") => ("WAKE", 80),
        Some("state") => ("STATE", 110),
        Some("stt") => ("HEAR", 115),
        Some("llm") => ("THINK", 141),
        Some("tts") => ("VOICE", 215),
        // Third-party crates.
        _ => ("EXT", 244),
    }
}

fn severity(level: Level) -> (&'static str, u8) {
    match level {
        Level::ERROR => ("FAIL", 203),
        Level::WARN => ("WARN", 221),
        Level::INFO => ("info", 244),
        Level::DEBUG => ("dbug", 240),
        Level::TRACE => ("trce", 238),
    }
}

#[derive(Default)]
struct Fields {
    message: String,
    data: Vec<(&'static str, String)>,
}

impl Visit for Fields {
    fn record_str(&mut self, field: &Field, value: &str) {
        self.push(field, value.to_owned());
    }

    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        self.push(field, format!("{value:?}"));
    }
}

impl Fields {
    fn push(&mut self, field: &Field, value: String) {
        // Keep each event on one line and free of stray escape codes.
        let value: String = value.chars().map(|c| if c.is_control() { ' ' } else { c }).collect();
        if field.name() == "message" {
            self.message = value;
        } else {
            self.data.push((field.name(), value));
        }
    }
}

impl<S, N> FormatEvent<S, N> for Console
where
    S: Subscriber + for<'a> LookupSpan<'a>,
    N: for<'a> FormatFields<'a> + 'static,
{
    fn format_event(
        &self,
        _: &FmtContext<'_, S, N>,
        mut out: Writer<'_>,
        event: &Event<'_>,
    ) -> fmt::Result {
        let mut fields = Fields::default();
        event.record(&mut fields);

        let metadata = event.metadata();
        let (label, tint) = subsystem(metadata.target());
        let (level, level_tint) = severity(*metadata.level());
        let paint = |index: u8| {
            if self.colour { format!("\x1b[38;5;{index}m") } else { String::new() }
        };
        let reset = if self.colour { "\x1b[0m" } else { "" };
        // Warnings and errors colour the message itself as well.
        let body = if *metadata.level() <= Level::WARN { paint(level_tint) } else { String::new() };

        write!(
            out,
            "{dim}{time}{reset} {level_colour}{level}{reset} {label_colour}▍{label:<5}{reset} {body}{message}{reset}",
            dim = paint(240),
            time = chrono::Local::now().format("%H:%M:%S%.3f"),
            level_colour = paint(level_tint),
            label_colour = paint(tint),
            message = fields.message,
        )?;

        for (name, value) in &fields.data {
            write!(out, "  {}{name}={reset}{value}", paint(244))?;
        }

        writeln!(out)
    }
}
