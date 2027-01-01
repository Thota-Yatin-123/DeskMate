import { useEffect, useRef, useState, type RefObject } from "react";
import { parseInline } from "../state/markdown";
import { hint, isResponding, title, type Session } from "../state/session";
import { DotField } from "./DotField";
import { Spans } from "./Reply";

export type PanelActions = {
  retry: () => void;
  resume: () => void;
  pause: () => void;
  interrupt: () => void;
  dismiss: () => void;
  toggleExpanded: () => void;
  quit: () => void;
};

type Props = {
  session: Session;
  expanded: boolean;
  level: RefObject<number>;
  actions: PanelActions;
};


export function Panel({ session, expanded, level, actions }: Props) {
  const { status, said, interim, reply, error, caption, captionDurationMs, captionVersion, truncated, stale } = session;
  const [spokenText, setSpokenText] = useState("");
  const spokenWindow = useRef<HTMLDivElement>(null);

  type CaptionChunk = { text: string; durationMs: number };
  const captionQueue = useRef<CaptionChunk[]>([]);
  const captionTimer = useRef<number | null>(null);
  const captionRunning = useRef(false);
  const captionRunner = useRef<() => void>(() => {});

  // Reveal two words ahead, then pace the rest across the audio duration.
  captionRunner.current = () => {
    if (captionRunning.current) return;

    const chunk = captionQueue.current.shift();
    if (!chunk) return;

    captionRunning.current = true;

    const words = chunk.text.match(/\S+\s*/g) ?? [chunk.text];
    let index = Math.min(2, words.length);
    const duration = Math.max(0, chunk.durationMs);

    setSpokenText(current => current + words.slice(0, index).join(""));

    const remaining = words.length - index;

    const finish = () => {
      captionRunning.current = false;
      captionTimer.current = null;
      captionRunner.current();
    };

    if (remaining === 0) {
      captionTimer.current = window.setTimeout(finish, duration);
      return;
    }

    const interval = duration / remaining;

    const revealNext = () => {
      setSpokenText(current => current + words[index]);
      index += 1;

      if (index < words.length) {
        captionTimer.current = window.setTimeout(revealNext, interval);
      } else {
        finish();
      }
    };

    captionTimer.current = window.setTimeout(revealNext, interval);
  };

  // Queue chunks in event order, including identical consecutive captions.
  useEffect(() => {
    if (status !== "speaking" || !caption.trim()) return;

    captionQueue.current.push({
      text: caption.trim(),
      durationMs: captionDurationMs,
    });

    captionRunner.current();
  }, [captionVersion, status]);

  // Clear pending captions when speech ends or is interrupted.
  useEffect(() => {
    if (status === "speaking") return;

    captionQueue.current = [];
    captionRunning.current = false;

    if (captionTimer.current !== null) {
      window.clearTimeout(captionTimer.current);
      captionTimer.current = null;
    }

    setSpokenText("");
  }, [status]);

  useEffect(() => {
    return () => {
      if (captionTimer.current !== null) {
        window.clearTimeout(captionTimer.current);
      }
    };
  }, []);

  // Keep the latest spoken text visible.
  useEffect(() => {
    const element = spokenWindow.current;
    if (element) {
      element.scrollTop = element.scrollHeight - element.clientHeight;
    }
  }, [spokenText]);

  const scroller = useRef<HTMLDivElement>(null);
  const following = useRef(true);
  const responding = isResponding(status);
  const running = !["loading", "stopped", "error"].includes(status);
  const empty = !said && !reply && !error;

  // Follow the reply as it streams, unless the reader has scrolled up.
  useEffect(() => {
    if (!reply) following.current = true;
    const element = scroller.current;
    if (element && following.current) element.scrollTop = element.scrollHeight;
  }, [reply, error, caption, said, expanded]);

  return (
    <main className="panel" data-status={status} data-expanded={expanded}>
      <DotField status={status} level={level} />

      <div className="column">
        <header>
          <h1 aria-live="polite">{title(status)}</h1>
          <nav aria-label="Controls">
            {responding && <button onClick={actions.interrupt}>Stop</button>}
            {(reply.length > 180 || expanded) && (
              <button onClick={actions.toggleExpanded} aria-expanded={expanded}>
                {expanded ? "Shrink" : "Expand"}
              </button>
            )}
            {running && <button onClick={actions.pause}>Mic off</button>}
            {status === "stopped" && (
              <button className="primary" onClick={actions.resume}>Turn mic on</button>
            )}
            {status === "error" && (
              <button className="primary" onClick={actions.retry}>Try again</button>
            )}
            {(status === "stopped" || status === "error") && (
              <button onClick={actions.quit}>Quit</button>
            )}
            {running && (
              <button className="icon" onClick={actions.dismiss} aria-label="Close">×</button>
            )}
          </nav>
        </header>

        {said && (
          <p className="said" data-interim={interim} data-stale={stale}>{said}</p>
        )}

        <div
          className="reply"
          ref={scroller}
          data-stale={stale}
          tabIndex={0}
          aria-label="Reply"
          onScroll={({ currentTarget: e }) => {
            following.current = e.scrollHeight - e.scrollTop - e.clientHeight < 24;
          }}
        >
          {empty && <p className="hint">{hint(status)}</p>}
          {!reply && status === "thinking" && <p className="hint">Working on it…</p>}
          <div className="spoken-window" ref={spokenWindow} aria-live="off">
            <p className="spoken-line">{spokenText}</p>
          </div>
          {truncated && <p className="hint">This reply reached the length limit.</p>}
          {error && (
            <p className="error" role="alert"><Spans spans={parseInline(error)} /></p>
          )}
        </div>

      </div>
    </main>
  );
}
