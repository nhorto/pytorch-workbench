/** CodeMirror theme and Python highlighting in the shared dark palette (see styles/tokens.css). */
import { HighlightStyle, syntaxHighlighting } from "@codemirror/language";
import { EditorView } from "@codemirror/view";
import { tags as t } from "@lezer/highlight";

const c = {
  bg: "#0b0b0a",
  gutter: "#0f0f0e",
  line: "#262520",
  activeLine: "#151412",
  selection: "#3a372f",
  fg: "#e9e5dc",
  fg2: "#b4ad9f",
  fg3: "#7d776b",
  fg4: "#58534a",
  look: "#ffd35a",
  keyword: "#d39a5f",
  string: "#a8c48e",
  number: "#b994ff",
  fn: "#e3cf9a",
  def: "#f3ead8",
  type: "#5fd4c4",
};

export const wbTheme = EditorView.theme(
  {
    "&": { color: c.fg, backgroundColor: c.bg, height: "100%", fontSize: "13px" },
    ".cm-scroller": { fontFamily: "var(--font-code)", lineHeight: "1.55" },
    ".cm-content": { caretColor: c.look, padding: "8px 0" },
    ".cm-cursor, .cm-dropCursor": { borderLeftColor: c.look, borderLeftWidth: "2px" },
    "&.cm-focused .cm-selectionBackground, .cm-selectionBackground, .cm-content ::selection": {
      backgroundColor: `${c.selection} !important`,
    },
    ".cm-gutters": { backgroundColor: c.gutter, color: c.fg4, border: "none", borderRight: `1px solid ${c.line}` },
    ".cm-activeLineGutter": { backgroundColor: c.activeLine, color: c.fg2 },
    ".cm-activeLine": { backgroundColor: c.activeLine },
    ".cm-matchingBracket": { backgroundColor: "#2d2a22", outline: `1px solid ${c.fg4}` },
    ".cm-panels": { backgroundColor: c.gutter, color: c.fg },
    ".cm-fat-cursor": { background: `${c.look} !important`, color: `${c.bg} !important` },
    "&:not(.cm-focused) .cm-fat-cursor": { background: "none !important", outline: `1px solid ${c.look}` },
    ".cm-vim-panel": { fontFamily: "var(--font-code)", padding: "2px 8px" },
    ".cm-vim-panel input": { color: c.fg, fontFamily: "var(--font-code)" },
  },
  { dark: true },
);

export const wbHighlight = syntaxHighlighting(
  HighlightStyle.define([
    { tag: [t.keyword, t.controlKeyword, t.definitionKeyword, t.moduleKeyword, t.operatorKeyword], color: c.keyword },
    { tag: [t.self, t.bool, t.null], color: c.keyword, fontStyle: "italic" },
    { tag: [t.string, t.special(t.string)], color: c.string },
    { tag: [t.number], color: c.number },
    { tag: [t.comment, t.lineComment], color: c.fg3, fontStyle: "italic" },
    { tag: [t.function(t.variableName), t.function(t.propertyName)], color: c.fn },
    { tag: [t.definition(t.variableName), t.definition(t.function(t.variableName))], color: c.def, fontWeight: "500" },
    { tag: [t.className, t.definition(t.className), t.typeName], color: c.type },
    { tag: [t.propertyName], color: c.fg },
    { tag: [t.operator, t.punctuation, t.bracket], color: c.fg2 },
    { tag: [t.meta, t.annotation], color: c.fg2 },
    { tag: t.invalid, color: "#ff6b5e" },
  ]),
);
