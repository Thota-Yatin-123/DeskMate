import { useEffect, useRef, type RefObject } from "react";
import { parseInline } from "../state/markdown";
import { hint, isResponding, title, type Session } from "../state/session";
import { DotField } from "./DotField";
import { Reply, Spans } from "./Reply";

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
  const { status, said, interim, reply, error, caption, truncated, stale } = session;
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
          <Reply text={reply} />
          {truncated && <p className="hint">This reply reached the length limit.</p>}
          {error && (
            <p className="error" role="alert"><Spans spans={parseInline(error)} /></p>
          )}
        </div>

        {caption && <p className="caption">{caption}</p>}
      </div>
    </main>
  );
}
