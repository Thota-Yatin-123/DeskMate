import { describe, expect, it } from "vitest";
import { initialSession, reduce, type SessionEvent, type Status } from "./session";

const status = (value: Status, error: string | null = null): SessionEvent => ({
  type: "speech-status",
  status: value,
  error,
});
const run = (...events: SessionEvent[]) => events.reduce(reduce, initialSession);
const heard = (text: string, is_final = true): SessionEvent => ({
  type: "transcription-update",
  text,
  is_final,
});
const token = (turn: number, value: string): SessionEvent => ({
  type: "assistant-token",
  turn,
  token: value,
});

describe("session", () => {
  it("does not append a new reply to the previous one", () => {
    const state = run(token(1, "First."), token(2, "Sec"), token(2, "ond."));
    expect(state.reply).toBe("Second.");
  });

  it("ignores tokens that arrive late from a cancelled reply", () => {
    expect(run(token(2, "New"), token(1, " old")).reply).toBe("New");
  });

  it("keeps the last answer through the follow-up window, then clears it", () => {
    const before = run(heard("one"), token(1, "Answer."), status("listening"));
    expect(before.reply).toBe("Answer.");
    const after = reduce(before, heard("two", false));
    expect(after).toMatchObject({ reply: "", said: "two", interim: true });
  });

  it("keeps a reply error visible when listening resumes", () => {
    const state = run({ type: "assistant-error", error: "Ollama is off" }, status("listening"));
    expect(state.error).toBe("Ollama is off");
  });

  it("keeps a start-up warning when the listener becomes ready", () => {
    const state = run({ type: "assistant-error", error: "No model" }, status("wake_listening"));
    expect(state.error).toBe("No model");
  });

  it("clears the conversation on standby", () => {
    const state = run(status("thinking"), heard("hi"), token(1, "Hello"), status("wake_listening"));
    expect(state).toMatchObject({ reply: "", said: "", error: "" });
  });

  it("ignores a speaking notice that arrives after an interruption", () => {
    const state = run(status("thinking"), status("listening"), status("speaking"));
    expect(state.status).toBe("listening");
  });

  it("records fatal errors and clears them on retry", () => {
    const failed = run(status("error", "No microphone"));
    expect(failed.error).toBe("No microphone");
    expect(reduce(failed, status("loading")).error).toBe("");
  });
});
