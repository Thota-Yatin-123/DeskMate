import { describe, expect, it } from "vitest";
import { parseInline, parseMarkdown } from "./markdown";

describe("markdown", () => {
  it("separates emphasis and code from text", () => {
    expect(parseInline("a **b** *c* `d`").map((s) => s.kind)).toEqual([
      "text", "strong", "text", "em", "text", "code",
    ]);
  });

  it("leaves maths and identifiers alone", () => {
    expect(parseInline("3 * 4 * 5 and snake_case_name")).toEqual([
      { kind: "text", text: "3 * 4 * 5 and snake_case_name" },
    ]);
  });

  it("shows link labels without the address", () => {
    expect(parseInline("see [docs](https://x.dev)")).toEqual([{ kind: "text", text: "see docs" }]);
  });

  it("groups list items and handles an unfinished code fence", () => {
    const blocks = parseMarkdown("1. a\n2. b\n\n```js\nlet x");
    expect(blocks).toMatchObject([
      { kind: "list", ordered: true },
      { kind: "code", text: "let x" },
    ]);
  });
});
