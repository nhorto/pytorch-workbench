/**
 * Editor decorations drawn from describe(): shape hints at the end of each forward() line,
 * marked error/mismatch lines, the selected layer's lines and a short flash on lines that
 * changed from outside. Decorations, not text: the buffer is never touched.
 */
import { RangeSetBuilder, StateEffect, StateField, type Extension, type Text } from "@codemirror/state";
import { Decoration, EditorView, WidgetType, type DecorationSet } from "@codemirror/view";
import { resolveSelection } from "../api/selection";
import type { ModelDescription, Shape } from "../api/types";

export interface Hint {
  line: number;
  text: string;
  /** The line's own shape comment says something else: the comment is out of date. */
  stale: string | null;
}

export interface LineMark {
  line: number;
  kind: "error" | "mismatch";
  message: string;
}

export interface Annotations {
  hints: Hint[];
  marks: LineMark[];
  /** Lines of the selected layer: its definition and the forward() lines that call it. */
  selected: number[];
}

export const emptyAnnotations: Annotations = { hints: [], marks: [], selected: [] };

export function formatShape(shape: Shape | Shape[] | null | undefined): string {
  if (!shape) return "";
  if (shape.length && Array.isArray(shape[0])) return (shape as Shape[]).map((s) => `[${s.join(", ")}]`).join(", ");
  return `[${(shape as Shape).join(", ")}]`;
}

const SHAPE_COMMENT = /#\s*(\[[\d\s,[\]]*\](?:\s*,\s*\[[\d\s,[\]]*\])*)/;

/** The shape a line's comment states ("# [16, 28, 28]"), or null when it has none. */
export function shapeComment(line: string): string | null {
  const hash = line.indexOf("#");
  if (hash < 0) return null;
  const m = SHAPE_COMMENT.exec(line.slice(hash));
  return m ? m[1]!.replace(/\s+/g, "") : null;
}

/**
 * What the editor should show for a description of the text in `doc`. Pure.
 * A forward() line gets a shape hint only when it has no shape comment of its own, or when
 * its comment disagrees with the trace (then the hint is marked stale).
 */
export function annotationsFor(desc: ModelDescription | null, doc: Text | string, selected: string | null): Annotations {
  if (!desc) return emptyAnnotations;
  const lines = typeof doc === "string" ? doc.split("\n") : null;
  const count = lines ? lines.length : (doc as Text).lines;
  const lineText = (n: number) => (lines ? lines[n - 1]! : (doc as Text).line(n).text);
  const valid = (n: number | null | undefined): n is number => typeof n === "number" && n >= 1 && n <= count;

  const hints: Hint[] = [];
  for (const row of desc.forward ?? []) {
    if (!valid(row.line) || !row.shape) continue;
    const text = formatShape(row.shape);
    const comment = shapeComment(lineText(row.line));
    if (comment === text.replace(/\s+/g, "")) continue; // the comment already says it
    hints.push({ line: row.line, text, stale: comment });
  }
  const marks: LineMark[] = [];
  for (const m of desc.mismatches ?? []) {
    if (valid(m.line)) marks.push({ line: m.line, kind: "mismatch", message: m.message });
  }
  if (desc.error && valid(desc.error.line) && !marks.some((m) => m.line === desc.error!.line)) {
    marks.push({ line: desc.error.line, kind: "error", message: desc.error.message });
  }
  const sel = (resolveSelection(desc, selected)?.lines ?? []).filter(valid);
  return { hints, marks, selected: sel };
}

class TextWidget extends WidgetType {
  constructor(readonly text: string, readonly className: string, readonly title = "") {
    super();
  }

  override eq(other: TextWidget): boolean {
    return other.text === this.text && other.className === this.className && other.title === this.title;
  }

  toDOM(): HTMLElement {
    const span = document.createElement("span");
    span.className = this.className;
    span.textContent = this.text;
    if (this.title) span.title = this.title;
    span.setAttribute("aria-hidden", "true");
    return span;
  }

  override ignoreEvent(): boolean {
    return true;
  }
}

export const setAnnotations = StateEffect.define<Annotations>();

function build(doc: Text, a: Annotations): DecorationSet {
  type Item = { from: number; deco: Decoration; order: number };
  const items: Item[] = [];
  const marks = new Map(a.marks.map((m) => [m.line, m]));
  for (const n of new Set([...a.selected, ...marks.keys()])) {
    if (n > doc.lines) continue;
    const classes = [a.selected.includes(n) ? "cm-wb-selected" : "", marks.has(n) ? `cm-wb-${marks.get(n)!.kind}` : ""];
    items.push({ from: doc.line(n).from, deco: Decoration.line({ class: classes.filter(Boolean).join(" ") }), order: 0 });
  }
  for (const h of a.hints) {
    if (h.line > doc.lines) continue;
    const widget = h.stale
      ? new TextWidget(`now ${h.text}`, "cm-wb-hint cm-wb-hint-stale",
        `The comment says ${h.stale}, but the trace gives ${h.text}: the comment is out of date.`)
      : new TextWidget(h.text, "cm-wb-hint", "Shape from the meta-device trace");
    items.push({ from: doc.line(h.line).to, deco: Decoration.widget({ widget, side: 1 }), order: 1 });
  }
  for (const m of a.marks) {
    if (m.line > doc.lines) continue;
    const widget = new TextWidget(m.message, `cm-wb-message cm-wb-message-${m.kind}`, m.message);
    items.push({ from: doc.line(m.line).to, deco: Decoration.widget({ widget, side: 2 }), order: 2 });
  }
  items.sort((x, y) => x.from - y.from || x.order - y.order);
  const builder = new RangeSetBuilder<Decoration>();
  for (const item of items) builder.add(item.from, item.from, item.deco);
  return builder.finish();
}

const annotationField = StateField.define<DecorationSet>({
  create: () => Decoration.none,
  update(value, tr) {
    for (const effect of tr.effects) if (effect.is(setAnnotations)) return build(tr.state.doc, effect.value);
    return value.map(tr.changes);
  },
  provide: (field) => EditorView.decorations.from(field),
});

export const flashLines = StateEffect.define<number[]>();
export const clearFlash = StateEffect.define<null>();

const flashField = StateField.define<DecorationSet>({
  create: () => Decoration.none,
  update(value, tr) {
    for (const effect of tr.effects) {
      if (effect.is(clearFlash)) return Decoration.none;
      if (effect.is(flashLines)) {
        const builder = new RangeSetBuilder<Decoration>();
        for (const n of [...new Set(effect.value)].sort((x, y) => x - y)) {
          if (n >= 1 && n <= tr.state.doc.lines) builder.add(tr.state.doc.line(n).from, tr.state.doc.line(n).from, Decoration.line({ class: "cm-wb-flash" }));
        }
        return builder.finish();
      }
    }
    return value.map(tr.changes);
  },
  provide: (field) => EditorView.decorations.from(field),
});

const annotationTheme = EditorView.baseTheme({
  ".cm-wb-hint": {
    marginLeft: "1.5em",
    color: "#5fd4c4",
    opacity: "0.85",
    fontSize: "0.92em",
    fontFamily: "var(--font-code)",
    padding: "0 4px",
    borderRadius: "3px",
    backgroundColor: "rgba(95, 212, 196, 0.08)",
  },
  ".cm-wb-hint-stale": {
    color: "#eb8423",
    backgroundColor: "rgba(235, 132, 35, 0.1)",
    textDecoration: "none",
    boxShadow: "inset 0 -1px 0 rgba(235, 132, 35, 0.6)",
  },
  ".cm-wb-message": { marginLeft: "1.5em", fontSize: "0.9em", fontFamily: "var(--font-ui)" },
  ".cm-wb-message-error": { color: "#ff6b5e" },
  ".cm-wb-message-mismatch": { color: "#eb8423" },
  ".cm-wb-error": { backgroundColor: "rgba(255, 107, 94, 0.12)", boxShadow: "inset 3px 0 0 #ff6b5e" },
  ".cm-wb-mismatch": { backgroundColor: "rgba(235, 132, 35, 0.12)", boxShadow: "inset 3px 0 0 #eb8423" },
  ".cm-wb-selected": { backgroundColor: "rgba(255, 211, 90, 0.08)", boxShadow: "inset 3px 0 0 #ffd35a" },
  ".cm-wb-flash": { animation: "wb-flash 1.6s ease-out" },
  "@keyframes wb-flash": {
    from: { backgroundColor: "rgba(255, 211, 90, 0.35)" },
    to: { backgroundColor: "transparent" },
  },
});

export function annotations(): Extension {
  return [annotationField, flashField, annotationTheme];
}
