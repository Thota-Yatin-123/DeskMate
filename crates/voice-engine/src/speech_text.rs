//! Turns a streaming, possibly Markdown-formatted reply into speakable chunks.
//!
//! The original text is never modified; this produces a separate spoken form.

/// Longest run of text held back while waiting for a sentence to end.
const MAX_CHUNK: usize = 240;
/// The first chunk may be split at a clause this long, so speech starts sooner.
const EAGER_CLAUSE: usize = 70;
const ABBREVIATIONS: &[&str] = &["e.g", "i.e", "mr", "mrs", "ms", "dr", "prof", "vs", "st"];
const CODE_NOTICE: &str = "I've put the code on screen.";

/// Incremental sentence splitter and speech cleaner for one reply.
#[derive(Default)]
pub struct SpeechStream {
    buffer: String,
    in_code: bool,
    mentioned_code: bool,
    emitted: bool,
}

impl SpeechStream {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds streamed text and returns any chunks that are now ready to speak.
    pub fn push(&mut self, text: &str) -> Vec<String> {
        self.buffer.push_str(text);
        self.drain(false)
    }

    /// Returns whatever is left, including an unpunctuated final sentence.
    pub fn finish(&mut self) -> Vec<String> {
        let chunks = self.drain(true);
        *self = Self::default();
        chunks
    }

    fn drain(&mut self, flush: bool) -> Vec<String> {
        let mut chunks = Vec::new();

        while !self.buffer.is_empty() {
            let end = match self.boundary(flush) {
                Some(end) => end,
                None if flush => self.buffer.len(),
                None => break,
            };
            let raw: String = self.buffer.drain(..end).collect();
            if let Some(spoken) = self.speak(&raw) {
                self.emitted = true;
                chunks.push(spoken);
            }
        }

        chunks
    }

    fn boundary(&self, flush: bool) -> Option<usize> {
        let in_fence = self.in_code;
        let mut characters = self.buffer.char_indices().peekable();

        while let Some((index, character)) = characters.next() {
            let end = index + character.len_utf8();

            if character == '\n' {
                return Some(end);
            }

            // Inside a code block only whole lines matter.
            if in_fence || self.buffer.trim_start().starts_with("```") {
                continue;
            }

            if matches!(character, '.' | '!' | '?') {
                // Closing quotes and emphasis belong to this sentence.
                let rest = self.buffer[end..]
                    .trim_start_matches(['"', '\'', ')', ']', '*', '_', '”', '’']);
                let ends_here = match rest.chars().next() {
                    Some(next) => next.is_whitespace(),
                    None => flush,
                };
                if ends_here && !(character == '.' && is_false_stop(&self.buffer[..index])) {
                    return Some(self.buffer.len() - rest.len());
                }
            }

            if !self.emitted
                && index >= EAGER_CLAUSE
                && matches!(character, ',' | ';' | ':')
                && characters.peek().is_some_and(|(_, next)| next.is_whitespace())
            {
                return Some(end);
            }

            if index >= MAX_CHUNK {
                let head = &self.buffer[..index];
                return Some(head.rfind(char::is_whitespace).map_or(index, |space| {
                    space + head[space..].chars().next().map_or(1, char::len_utf8)
                }));
            }
        }

        None
    }

    fn speak(&mut self, raw: &str) -> Option<String> {
        let line = raw.trim();

        if line.starts_with("```") {
            // A one-line ```code``` span opens and closes at once.
            let self_closing = line.len() > 3 && line[3..].contains("```");
            let opening = !self.in_code;
            if !self_closing {
                self.in_code = opening;
            }
            if opening && !self.mentioned_code {
                self.mentioned_code = true;
                return Some(CODE_NOTICE.to_owned());
            }
            return None;
        }

        if self.in_code {
            return None;
        }

        let cleaned = clean_speech_text(line);
        cleaned.chars().any(char::is_alphanumeric).then_some(cleaned)
    }
}

/// True when a full stop belongs to an abbreviation or a list number.
fn is_false_stop(before: &str) -> bool {
    let line = before.rsplit('\n').next().unwrap_or(before).trim_start();

    if !line.is_empty() && line.len() <= 3 && line.chars().all(|c| c.is_ascii_digit()) {
        return true;
    }

    let word = before.rsplit(|c: char| c.is_whitespace() || c == '(').next().unwrap_or("");
    ABBREVIATIONS.iter().any(|abbreviation| word.eq_ignore_ascii_case(abbreviation))
}

/// Converts one piece of Markdown-capable text into natural plain text.
pub fn clean_speech_text(input: &str) -> String {
    let text = strip_links(input);
    let mut lines = Vec::new();

    for line in text.lines() {
        let mut line = line.trim();

        // Table rules and horizontal rules carry no speech.
        if line.chars().all(|c| matches!(c, '|' | '-' | ':' | '=' | '*' | '_' | ' ')) {
            continue;
        }

        line = line.trim_start_matches('>').trim_start();

        if line.starts_with('#') {
            line = line.trim_start_matches('#').trim_start();
        }

        for prefix in ["- [ ] ", "- [x] ", "- ", "* ", "+ ", "• "] {
            if let Some(rest) = line.strip_prefix(prefix) {
                line = rest;
                break;
            }
        }

        let digits = line.chars().take_while(char::is_ascii_digit).count();
        if digits > 0 {
            let rest = &line[digits..];
            if let Some(rest) = rest.strip_prefix(". ").or_else(|| rest.strip_prefix(") ")) {
                line = rest;
            }
        }

        if line.starts_with('|') {
            let cells: Vec<&str> =
                line.split('|').map(str::trim).filter(|cell| !cell.is_empty()).collect();
            lines.push(cells.join(", "));
        } else {
            lines.push(line.to_owned());
        }
    }

    let text = lines.join(" ").replace("**", "").replace("__", "").replace("~~", "");
    let characters: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());

    for (index, &character) in characters.iter().enumerate() {
        let previous = index.checked_sub(1).map(|i| characters[i]);
        let next = characters.get(index + 1).copied();

        match character {
            '*' if is_operand(&characters[..index], true)
                && is_operand(&characters[index + 1..], false) =>
            {
                out.push_str(" times ");
            }
            '_' if previous.is_some_and(char::is_alphanumeric)
                && next.is_some_and(char::is_alphanumeric) =>
            {
                out.push(' ');
            }
            '*' | '_' | '`' => {}
            c if is_pictograph(c) => {}
            c => out.push(c),
        }
    }

    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Whether the nearest non-space character on one side is a number.
fn is_operand(side: &[char], from_end: bool) -> bool {
    let nearest = if from_end {
        side.iter().rev().find(|c| !c.is_whitespace())
    } else {
        side.iter().find(|c| !c.is_whitespace())
    };
    nearest.is_some_and(char::is_ascii_digit)
}

fn is_pictograph(c: char) -> bool {
    matches!(u32::from(c), 0x1F000..=0x1FAFF | 0x2600..=0x27BF | 0xFE0F | 0x200D)
}

/// Replaces Markdown links with their labels and bare URLs with "a link".
fn strip_links(input: &str) -> String {
    let mut text = String::with_capacity(input.len());
    let mut rest = input;

    while let Some(open) = rest.find('[') {
        let Some(middle) = rest[open..].find("](").map(|i| open + i) else { break };
        let Some(close) = rest[middle + 2..].find(')').map(|i| middle + 2 + i) else { break };
        text.push_str(rest[..open].trim_end_matches('!'));
        text.push_str(&rest[open + 1..middle]);
        rest = &rest[close + 1..];
    }
    text.push_str(rest);

    text.split(' ')
        .map(|word| {
            if word.starts_with("http://") || word.starts_with("https://") {
                let punctuation =
                    word.chars().last().filter(|c| matches!(c, '.' | ',' | '!' | '?'));
                punctuation.map_or_else(|| "a link".to_owned(), |p| format!("a link{p}"))
            } else {
                word.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feeds text one character at a time, the harshest form of streaming.
    fn stream(text: &str) -> Vec<String> {
        let mut speech = SpeechStream::new();
        let mut chunks: Vec<String> =
            text.chars().flat_map(|c| speech.push(&c.to_string())).collect();
        chunks.extend(speech.finish());
        chunks
    }

    #[test]
    fn splits_sentences_and_flushes_the_tail() {
        assert_eq!(
            stream("Hello there. How are you? Good"),
            ["Hello there.", "How are you?", "Good"]
        );
    }

    #[test]
    fn never_speaks_formatting_symbols() {
        let spoken = stream(
            "## Plan\n\n**First.** Use `cargo` and _test_ it.\n- *Second* item\n> quoted [docs](https://x.dev)",
        )
        .join(" ");
        assert_eq!(spoken, "Plan First. Use cargo and test it. Second item quoted docs");
        assert!(!spoken.contains(['*', '#', '`', '_', '[', '>']));
    }

    #[test]
    fn keeps_meaning_of_maths_identifiers_and_numbers() {
        assert_eq!(clean_speech_text("3 * 4 is 12"), "3 times 4 is 12");
        assert_eq!(clean_speech_text("set snake_case"), "set snake case");
        assert_eq!(stream("Pi is 3.14 roughly."), ["Pi is 3.14 roughly."]);
    }

    #[test]
    fn does_not_split_abbreviations_or_list_numbers() {
        assert_eq!(stream("Ask Dr. Rao, e.g. today."), ["Ask Dr. Rao, e.g. today."]);
        assert_eq!(stream("1. Open it.\n2. Close it."), ["Open it.", "Close it."]);
    }

    #[test]
    fn announces_code_once_instead_of_reading_it() {
        let spoken =
            stream("Try this.\n```rust\nlet x = a.b(); // Hm. No.\n```\nDone.\n```\ny\n```");
        assert_eq!(spoken, ["Try this.", CODE_NOTICE, "Done."]);
    }

    #[test]
    fn skips_chunks_with_nothing_to_pronounce() {
        assert!(stream("---\n🙂\n|---|---|\n").is_empty());
    }

    #[test]
    fn breaks_very_long_text_at_word_boundaries() {
        let chunks = stream(&"word ".repeat(120));
        assert!(chunks.len() > 1);
        assert!(chunks.iter().all(|c| c.len() <= MAX_CHUNK && c.ends_with("word")));
    }

    #[test]
    fn starts_speaking_at_a_clause_in_a_long_first_sentence() {
        let chunks = stream(
            "When you have a long opening sentence that keeps going for quite a while, speech begins early.",
        );
        assert_eq!(chunks.len(), 2);
    }

    #[test]
    fn survives_multibyte_text() {
        assert_eq!(stream("नमस्ते। Café is open.").len(), 1);
        assert!(!stream(&"é".repeat(600)).is_empty());
    }
}
