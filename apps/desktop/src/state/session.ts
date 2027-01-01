/** Panel state, derived purely from backend events. */

export type Status =
  | "loading"
  | "wake_listening"
  | "listening"
  | "transcribing"
  | "thinking"
  | "speaking"
  | "stopped"
  | "error";

export type SessionEvent =
  | { type: "speech-status"; status: Status; error?: string | null }
  | { type: "transcription-update"; text: string; is_final: boolean }
  | { type: "assistant-token"; turn: number; token: string }
  | { type: "assistant-complete"; turn: number; text: string; truncated: boolean }
  | { type: "assistant-error"; error: string }
  | { type: "speech-caption"; turn: number; text: string; duration_ms: number };

export type Session = {
  status: Status;
  error: string;
  /** What the user said; `interim` while Whisper may still revise it. */
  said: string;
  interim: boolean;
  reply: string;
  turn: number;
  caption: string;
  captionDurationMs: number;
  captionVersion: number;
  truncated: boolean;
  /** The exchange on screen is from before the current listening window. */
  stale: boolean;
};

export const initialSession: Session = {
  status: "loading",
  error: "",
  said: "",
  interim: false,
  reply: "",
  turn: 0,
  caption: "",
  captionDurationMs: 0,
  captionVersion: 0,
  truncated: false,
  stale: false,
};

export function reduce(state: Session, event: SessionEvent): Session {
  switch (event.type) {
    case "speech-status":
      return changeStatus(state, event.status, event.error ?? "");
    case "transcription-update": {
      const fresh = state.stale
        ? { ...state, reply: "", error: "", truncated: false, stale: false }
        : state;
      return { ...fresh, said: event.text, interim: !event.is_final };
    }
    case "assistant-token":
      if (event.turn < state.turn) return state;
      return {
        ...state,
        turn: event.turn,
        reply: event.turn === state.turn ? state.reply + event.token : event.token,
      };
    case "assistant-complete":
      if (event.turn < state.turn) return state;
      return { ...state, turn: event.turn, reply: event.text, truncated: event.truncated };
    case "assistant-error":
      return { ...state, error: event.error };
    case "speech-caption":
      if (event.turn < state.turn) return state;
      return {
        ...state,
        caption: event.text,
        captionDurationMs: event.duration_ms,
        captionVersion: state.captionVersion + 1,
      };
  }
}

function changeStatus(state: Session, status: Status, error: string): Session {
  // "speaking" comes from the playback thread and can arrive just after an
  // interruption has already moved the conversation on.
  if (status === "speaking" && !isResponding(state.status)) return state;

  const next = {
    ...state,
    status,
    caption: status === "speaking" ? state.caption : "",
    captionDurationMs: status === "speaking" ? state.captionDurationMs : 0,
  };
  if (error) next.error = error;

  switch (status) {
    case "loading":
      return { ...initialSession, turn: state.turn };
    case "listening":
      // Keep the last answer readable until the user starts talking.
      return { ...next, stale: true };
    case "thinking":
      return { ...next, reply: "", truncated: false, error: "", interim: false };
    case "wake_listening":
      return {
        ...next,
        said: "",
        reply: "",
        interim: false,
        truncated: false,
        stale: false,
        // A start-up warning must survive the first "ready".
        error: state.status === "loading" ? state.error : "",
      };
    default:
      return next;
  }
}

export const isResponding = (status: Status) => status === "thinking" || status === "speaking";

export function title(status: Status): string {
  return {
    loading: "Waking up",
    wake_listening: "Ready",
    listening: "Listening",
    transcribing: "Catching that",
    thinking: "Thinking",
    speaking: "Speaking",
    stopped: "Microphone off",
    error: "Dots can't listen",
  }[status];
}

/** Guidance shown when there is no conversation to display. */
export function hint(status: Status): string {
  switch (status) {
    case "loading":
      return "Loading the voice models on this Mac.";
    case "wake_listening":
      return "Say “Hey Dots” to start.";
    case "listening":
      return "Go ahead, I’m listening.";
    case "stopped":
      return "Turn the microphone on to use your voice again.";
    default:
      return "";
  }
}
