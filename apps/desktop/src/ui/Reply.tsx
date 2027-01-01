import { memo } from "react";
import { parseMarkdown, type Span } from "../state/markdown";

export function Spans({ spans }: { spans: Span[] }) {
  return spans.map((span, i) => {
    if (span.kind === "strong") return <strong key={i}>{span.text}</strong>;
    if (span.kind === "em") return <em key={i}>{span.text}</em>;
    if (span.kind === "code") return <code key={i}>{span.text}</code>;
    return span.text;
  });
}

/** The full written reply, formatting preserved. */
export const Reply = memo(function Reply({ text }: { text: string }) {
  return parseMarkdown(text).map((block, i) => {
    switch (block.kind) {
      case "code":
        return <pre key={i}>{block.text}</pre>;
      case "list": {
        const List = block.ordered ? "ol" : "ul";
        return (
          <List key={i}>
            {block.items.map((item, j) => (
              <li key={j}><Spans spans={item} /></li>
            ))}
          </List>
        );
      }
      case "heading":
        return <h2 key={i}><Spans spans={block.spans} /></h2>;
      default:
        return <p key={i}><Spans spans={block.spans} /></p>;
    }
  });
});
