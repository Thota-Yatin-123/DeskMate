import { useCallback, useEffect, useReducer, useRef, useState } from "react";
import { commands, subscribe } from "./services/bridge";
import { initialSession, isResponding, reduce } from "./state/session";
import { Panel, type PanelActions } from "./ui/Panel";

function App() {
  const [session, dispatch] = useReducer(reduce, initialSession);
  const [expanded, setExpanded] = useState(false);
  // Level changes many times a second, so it bypasses React rendering.
  const level = useRef(0);

  const fail = useCallback((cause: unknown) => {
    dispatch({ type: "assistant-error", error: String(cause) });
  }, []);

  const start = useCallback(() => {
    commands.start().catch((cause) => {
      dispatch({ type: "speech-status", status: "error", error: String(cause) });
    });
  }, []);

  useEffect(() => {
    let cancelled = false;
    let unlisten: (() => void) | undefined;

    subscribe(dispatch, (value) => (level.current = value))
      .then((stop) => {
        if (cancelled) return stop();
        unlisten = stop;
        start();
      })
      .catch((cause) => {
        if (!cancelled) {
          dispatch({
            type: "speech-status",
            status: "error",
            error: `Could not connect to the voice engine: ${String(cause)}`,
          });
        }
      });

    return () => {
      cancelled = true;
      unlisten?.();
    };
  }, [start]);

  const resize = useCallback(
    (next: boolean) => {
      commands.setExpanded(next).then(() => setExpanded(next), fail);
    },
    [fail],
  );

  // Return to the compact size once the conversation is over.
  useEffect(() => {
    if (expanded && session.status === "wake_listening") resize(false);
  }, [expanded, session.status, resize]);

  const actions: PanelActions = {
    retry: start,
    resume: start,
    pause: () => void commands.pause().catch(fail),
    interrupt: () => void commands.interrupt().catch(fail),
    dismiss: () => void commands.dismiss().catch(fail),
    toggleExpanded: () => resize(!expanded),
    quit: () => void commands.quit().catch(fail),
  };

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || session.status === "stopped") return;
      (isResponding(session.status) ? commands.interrupt() : commands.dismiss()).catch(fail);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [session.status, fail]);

  return <Panel session={session} expanded={expanded} level={level} actions={actions} />;
}

export default App;
