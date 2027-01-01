/**
 * A deliberately small Markdown reader for model replies. It produces plain
 * data that React renders as text, so no HTML from the model is ever injected.
 */

export type Span = { kind: "text" | "strong" | "em" | "code"; text: string };

export type Block =
  | { kind: "paragraph" | "heading"; spans: Span[] }
  | { kind: "list"; ordered: boolean; items: Span[][] }
  | { kind: "code"; text: string };

const INLINE =
  /(`[^`\n]+`)|(\*\*(?=\S)[^\n]*?\S\*\*)|(\*(?=[^\s*])[^*\n]*?[^\s*]\*)|((?<!\w)_(?=\S)[^_\n]*?\S_(?!\w))|!?\[([^\]\n]*)\]\([^)\s]*\)/g;

export function parseInline(source: string): Span[] {
  const spans: Span[] = [];
  const push = (kind: Span["kind"], text: string) => {
    if (!text) return;
    const last = spans.at(-1);
    if (kind === "text" && last?.kind === "text") last.text += text;
    else spans.push({ kind, text });
  };

  let index = 0;
  for (const match of source.matchAll(INLINE)) {
    const [whole, code, strong, star, underscore, label] = match;
    push("text", source.slice(index, match.index));
    if (code) push("code", code.slice(1, -1));
    else if (strong) push("strong", strong.slice(2, -2));
    else if (star || underscore) push("em", whole.slice(1, -1));
    // Links show their label only: following one would replace the panel.
    else push("text", label ?? "");
    index = match.index + whole.length;
  }
  push("text", source.slice(index));
  return spans;
}

export function parseMarkdown(source: string): Block[] {
  const blocks: Block[] = [];
  let paragraph: string[] = [];
  let code: string[] | null = null;

  const flush = () => {
    if (paragraph.length) {
      blocks.push({ kind: "paragraph", spans: parseInline(paragraph.join("\n")) });
      paragraph = [];
    }
  };

  for (const line of source.split("\n")) {
    if (line.trimStart().startsWith("```")) {
      if (code) {
        blocks.push({ kind: "code", text: code.join("\n") });
        code = null;
      } else {
        flush();
        code = [];
      }
      continue;
    }
    if (code) {
      code.push(line);
      continue;
    }

    const heading = /^\s{0,3}#{1,6}\s+(.*)$/.exec(line);
    const item = /^\s*(?:([-*+])|\d{1,3}[.)])\s+(.*)$/.exec(line);

    if (heading) {
      flush();
      blocks.push({ kind: "heading", spans: parseInline(heading[1]) });
    } else if (item) {
      flush();
      const ordered = !item[1];
      const last = blocks.at(-1);
      if (last?.kind === "list" && last.ordered === ordered) last.items.push(parseInline(item[2]));
      else blocks.push({ kind: "list", ordered, items: [parseInline(item[2])] });
    } else if (line.trim()) {
      paragraph.push(line);
    } else {
      flush();
    }
  }

  flush();
  // A fence that is still streaming renders as code straight away.
  if (code) blocks.push({ kind: "code", text: code.join("\n") });
  return blocks;
}
