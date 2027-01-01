/** The only module that talks to Tauri. Event names mirror `events.rs`. */
import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import type { SessionEvent } from "../state/session";

type Payload<T extends SessionEvent["type"]> = Omit<Extract<SessionEvent, { type: T }>, "type">;

const CHANNELS = [
  "speech-status",
  "transcription-update",
  "assistant-token",
  "assistant-complete",
  "assistant-error",
  "speech-caption",
] as const;

/** Subscribes to every backend event and resolves once all are attached. */
export async function subscribe(
  onEvent: (event: SessionEvent) => void,
  onLevel: (level: number) => void,
): Promise<UnlistenFn> {
  const unlisten = await Promise.all([
    ...CHANNELS.map((type) =>
      listen<Payload<typeof type>>(type, ({ payload }) =>
        onEvent({ type, ...payload } as SessionEvent),
      ),
    ),
    listen<{ level: number }>("audio-level", ({ payload }) => onLevel(payload.level)),
  ]);
  return () => unlisten.forEach((stop) => stop());
}

export const commands = {
  start: () => invoke<void>("start_wake_listener"),
  pause: () => invoke<void>("pause_listening"),
  interrupt: () => invoke<void>("interrupt_reply"),
  dismiss: () => invoke<void>("dismiss_conversation"),
  quit: () => invoke<void>("quit_app"),
  setExpanded: (expanded: boolean) => invoke<void>("set_panel_expanded", { expanded }),
};
