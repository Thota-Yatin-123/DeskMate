//! The conversation state machine: wake, listen, transcribe, respond, follow up.
//!
//! It performs no I/O. Each input yields the effects the runtime must apply,
//! so every transition can be tested without audio or models.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Waiting for the wake phrase.
    Standby,
    /// Recording the user.
    Listening,
    /// Waiting for the final transcript.
    Transcribing,
    /// Generating and speaking a reply.
    Responding,
    /// Letting the room go quiet before the follow-up window opens.
    Cooldown,
}

/// What the interface should show.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    WakeListening,
    Listening,
    Transcribing,
    Thinking,
}

impl Status {
    /// The wire name used by the frontend.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::WakeListening => "wake_listening",
            Self::Listening => "listening",
            Self::Transcribing => "transcribing",
            Self::Thinking => "thinking",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Input {
    WakeWord,
    /// The user's turn ended with speech.
    Heard,
    /// The listening window passed without speech.
    HeardNothing,
    Transcript(String),
    /// Stay in the conversation so the user sees why and can repeat.
    TranscriptionFailed,
    /// The reply has been generated and played.
    ResponseFinished,
    /// Stop the reply but stay in the conversation.
    Interrupt,
    /// Leave the conversation.
    Dismiss,
    CooldownElapsed,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Effect {
    ShowPanel,
    HidePanel,
    BeginRecording,
    ResetWakeDetector,
    BeginCooldown,
    CancelResponse,
    Submit(String),
    Status(Status),
}

#[derive(Debug)]
pub struct Conversation {
    phase: Phase,
}

impl Default for Conversation {
    fn default() -> Self {
        Self { phase: Phase::Standby }
    }
}

impl Conversation {
    pub fn phase(&self) -> Phase {
        self.phase
    }

    pub fn handle(&mut self, input: Input) -> Vec<Effect> {
        use Effect as E;
        use Input as I;
        use Phase as P;

        match (self.phase, input) {
            (P::Standby, I::WakeWord) => {
                let mut effects = vec![E::ShowPanel];
                effects.extend(self.listen());
                effects
            }
            // Saying the wake phrase over a reply interrupts it.
            (P::Responding, I::WakeWord) => {
                let mut effects = vec![E::CancelResponse];
                effects.extend(self.listen());
                effects
            }
            (P::Listening, I::Heard) => {
                self.phase = P::Transcribing;
                vec![E::Status(Status::Transcribing)]
            }
            (P::Listening, I::HeardNothing) => self.stand_by(),
            (P::Transcribing, I::Transcript(text)) => {
                let text = text.trim();
                if text.is_empty() {
                    self.stand_by()
                } else {
                    self.phase = P::Responding;
                    vec![E::Status(Status::Thinking), E::Submit(text.to_owned())]
                }
            }
            (P::Transcribing, I::TranscriptionFailed) | (P::Responding, I::ResponseFinished) => {
                self.cool_down()
            }
            (P::Responding, I::Interrupt) => {
                let mut effects = vec![E::CancelResponse];
                effects.extend(self.cool_down());
                effects
            }
            (P::Cooldown, I::CooldownElapsed) => self.listen(),
            (P::Standby, I::Dismiss) => vec![E::HidePanel],
            (P::Responding, I::Dismiss) => {
                let mut effects = vec![E::CancelResponse];
                effects.extend(self.stand_by());
                effects
            }
            (_, I::Dismiss) => self.stand_by(),
            // Anything else arrived too late to matter.
            _ => Vec::new(),
        }
    }

    fn listen(&mut self) -> Vec<Effect> {
        self.phase = Phase::Listening;
        vec![Effect::BeginRecording, Effect::Status(Status::Listening)]
    }

    fn cool_down(&mut self) -> Vec<Effect> {
        self.phase = Phase::Cooldown;
        vec![Effect::ResetWakeDetector, Effect::BeginCooldown]
    }

    fn stand_by(&mut self) -> Vec<Effect> {
        self.phase = Phase::Standby;
        vec![Effect::HidePanel, Effect::ResetWakeDetector, Effect::Status(Status::WakeListening)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(inputs: &[Input]) -> Conversation {
        let mut conversation = Conversation::default();
        for input in inputs {
            conversation.handle(input.clone());
        }
        conversation
    }

    fn responding() -> Conversation {
        run(&[Input::WakeWord, Input::Heard, Input::Transcript("hi".into())])
    }

    #[test]
    fn a_full_exchange_ends_in_a_follow_up_window() {
        let mut conversation = responding();
        assert_eq!(conversation.phase(), Phase::Responding);

        conversation.handle(Input::ResponseFinished);
        assert_eq!(conversation.phase(), Phase::Cooldown);

        let effects = conversation.handle(Input::CooldownElapsed);
        assert_eq!(conversation.phase(), Phase::Listening);
        assert!(effects.contains(&Effect::BeginRecording));

        let effects = conversation.handle(Input::HeardNothing);
        assert_eq!(conversation.phase(), Phase::Standby);
        assert!(effects.contains(&Effect::HidePanel));
    }

    #[test]
    fn each_utterance_is_submitted_once() {
        let mut conversation = responding();
        assert!(conversation.handle(Input::Transcript("hi".into())).is_empty());
        assert!(conversation.handle(Input::Heard).is_empty());
    }

    #[test]
    fn an_empty_transcript_returns_to_standby() {
        let conversation = run(&[Input::WakeWord, Input::Heard, Input::Transcript("  ".into())]);
        assert_eq!(conversation.phase(), Phase::Standby);
    }

    #[test]
    fn a_failed_transcription_keeps_the_panel_open() {
        let mut conversation = run(&[Input::WakeWord, Input::Heard]);
        let effects = conversation.handle(Input::TranscriptionFailed);
        assert_eq!(conversation.phase(), Phase::Cooldown);
        assert!(!effects.contains(&Effect::HidePanel));
    }

    #[test]
    fn the_wake_phrase_interrupts_a_reply() {
        let mut conversation = responding();
        let effects = conversation.handle(Input::WakeWord);
        assert_eq!(effects[0], Effect::CancelResponse);
        assert_eq!(conversation.phase(), Phase::Listening);
    }

    #[test]
    fn interrupt_and_dismiss_cancel_the_reply() {
        let mut conversation = responding();
        assert!(conversation.handle(Input::Interrupt).contains(&Effect::CancelResponse));
        assert_eq!(conversation.phase(), Phase::Cooldown);

        let mut conversation = responding();
        assert!(conversation.handle(Input::Dismiss).contains(&Effect::CancelResponse));
        assert_eq!(conversation.phase(), Phase::Standby);
    }

    #[test]
    fn every_phase_can_get_back_to_standby() {
        let paths: [&[Input]; 5] = [
            &[],
            &[Input::WakeWord],
            &[Input::WakeWord, Input::Heard],
            &[Input::WakeWord, Input::Heard, Input::Transcript("a".into())],
            &[
                Input::WakeWord,
                Input::Heard,
                Input::Transcript("a".into()),
                Input::ResponseFinished,
            ],
        ];
        for path in paths {
            let mut conversation = run(path);
            conversation.handle(Input::Dismiss);
            assert_eq!(conversation.phase(), Phase::Standby);
        }
    }
}
