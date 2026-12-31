import { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";

type TranscriptionUpdate = {
  text: string;
  is_final: boolean;
};

type SpeechStatus = {
  status: string;
  error?: string | null;
};

function App() {
  const [status, setStatus] = useState("stopped");
  const [error, setError] = useState("");
  const [finalized, setFinalized] = useState<string[]>([]);
  const [interim, setInterim] = useState("");
  const [busy, setBusy] = useState(false);
  const [listenersReady, setListenersReady] = useState(false);

  const isListening = status === "listening" || status === "loading" || status === "wake_listening";

  useEffect(() => {
    let cancelled = false;
    let unlistenUpdates: (() => void) | undefined;
    let unlistenStatus: (() => void) | undefined;

    Promise.all([
      listen<TranscriptionUpdate>("transcription-update", (event) => {
        const update = event.payload;

        if (update.is_final) {
          setFinalized((previous) => [...previous.slice(-2), update.text]);
          setInterim("");
        } else {
          setInterim(update.text);
        }
      }),
      listen<SpeechStatus>("speech-status", (event) => {
        setStatus(event.payload.status);
        setError(event.payload.error ?? "");
      }),
    ]).then(([updates, status]) => {
      if (cancelled) {
        updates();
        status();
        return;
      }

      unlistenUpdates = updates;
      unlistenStatus = status;
      setListenersReady(true);

      invoke("start_wake_listener").catch((cause) => {
        setError(String(cause));
        setStatus("error");
      });
    }).catch((cause) => {
      if (!cancelled) {
        setError(`Could not register speech event listeners: ${String(cause)}`);
        setStatus("error");
      }
    });

    return () => {
      cancelled = true;
      unlistenUpdates?.();
      unlistenStatus?.();
    };
  }, []);

  async function toggleListening() {
    setBusy(true);
    setError("");

    try {
      if (isListening) {
        await invoke("stop_listening");
      } else {
        setFinalized([]);
        setInterim("");
        setStatus("loading");
        await invoke("start_wake_listener");
      }
    } catch (cause) {
      setError(String(cause));
      setStatus("error");
    } finally {
      setBusy(false);
    }
  }

  const statusLabel =
    status === "loading" ? "LOADING MODELS" :
    status === "listening" ? "LISTENING" :
    status === "wake_listening" ? "WAITING FOR HEY DOTS" :
    status === "error" ? "ERROR" :
    status === "stopped" ? "STOPPED" : status.toUpperCase();

  return (
    <main style={styles.shell}>
      <header style={styles.header}>
        <div style={styles.brand}>
          <span
            style={{
              ...styles.indicator,
              background:
                status === "listening" ? "#70e0a0" :
                status === "error" ? "#ff7777" : "#777f8b",
            }}
          />
          <span style={styles.title}>DESKMATE</span>
          <span style={styles.version}>0.1.0</span>
        </div>

        <span style={styles.status}>{statusLabel}</span>
      </header>

      <section style={styles.content}>
        <div style={styles.transcript}>
          {finalized.length === 0 && !interim && (
            <span style={styles.placeholder}>
              {status === "listening"
                ? "Listening for speech..."
                : status === "wake_listening"
                  ? "Say Hey Dots to begin."
                  : status === "loading"
                    ? "Initializing local speech models..."
                    : "Ready when you are."}
            </span>
          )}

          {finalized.map((line, index) => (
            <div key={`${index}-${line}`} style={styles.finalText}>
              {line}
            </div>
          ))}

          {interim && (
            <div style={styles.interimText}>{interim}</div>
          )}

          {error && (
            <div style={styles.error}>{error}</div>
          )}
        </div>

        <button
          onClick={toggleListening}
          disabled={busy || !listenersReady}
          style={{
            ...styles.button,
            opacity: busy || !listenersReady ? 0.55 : 1,
          }}
        >
          {isListening ? "STOP" : "START WAKE LISTENING"}
        </button>
      </section>
    </main>
  );
}

const styles: Record<string, React.CSSProperties> = {
  shell: {
    boxSizing: "border-box",
    width: "100%",
    height: "100vh",
    padding: "15px 18px",
    color: "#e8edf4",
    background: "rgba(17, 20, 27, 0.96)",
    border: "1px solid rgba(255,255,255,0.09)",
    borderRadius: 13,
    fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
    display: "flex",
    flexDirection: "column",
    gap: 13,
    overflow: "hidden",
  },
  header: {
    display: "flex",
    alignItems: "center",
    justifyContent: "space-between",
    minHeight: 16,
  },
  brand: {
    display: "flex",
    alignItems: "center",
    gap: 8,
  },
  indicator: {
    width: 7,
    height: 7,
    borderRadius: "50%",
    boxShadow: "0 0 9px currentColor",
  },
  title: {
    fontSize: 11,
    fontWeight: 700,
    letterSpacing: "0.13em",
  },
  version: {
    color: "#747e8c",
    fontSize: 9,
  },
  status: {
    color: "#929cab",
    fontSize: 9,
    letterSpacing: "0.09em",
  },
  content: {
    display: "flex",
    alignItems: "center",
    gap: 12,
    flex: 1,
    minHeight: 0,
  },
  transcript: {
    flex: 1,
    minWidth: 0,
    overflow: "hidden",
    display: "flex",
    flexDirection: "column",
    justifyContent: "center",
    gap: 3,
    fontSize: 11,
    lineHeight: 1.5,
  },
  placeholder: {
    color: "#737e8d",
  },
  finalText: {
    color: "#e8edf4",
    overflow: "hidden",
    textOverflow: "ellipsis",
    whiteSpace: "nowrap",
  },
  interimText: {
    color: "#a8b7ca",
    overflow: "hidden",
    textOverflow: "ellipsis",
    whiteSpace: "nowrap",
  },
  error: {
    color: "#ff8585",
    fontSize: 9,
    overflow: "hidden",
    textOverflow: "ellipsis",
  },
  button: {
    flexShrink: 0,
    padding: "8px 10px",
    color: "#e8edf4",
    background: "rgba(255,255,255,0.08)",
    border: "1px solid rgba(255,255,255,0.14)",
    borderRadius: 6,
    fontFamily: "inherit",
    fontSize: 9,
    letterSpacing: "0.06em",
    cursor: "pointer",
  },
};

export default App;
