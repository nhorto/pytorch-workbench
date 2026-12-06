/**
 * Propose → preview → apply for typed edits. Every edit is a dry run first; the preview shows
 * the diff and the ripple, and is redone automatically if the file changes while it is open.
 */
import { useCallback, useEffect, useRef, useState } from "react";
import { applyEdit, previewEdit, type EditIntent, type Preview } from "../api/actions";
import { useDeps, useWb } from "../api/react";

export interface EditFlow {
  preview: Preview | null;
  /** The intent being previewed (kept while loading and on error, so the dialog can show it). */
  intent: EditIntent | null;
  busy: boolean;
  error: string | null;
  /** Set when the preview was redone because the file changed. */
  note: string | null;
  propose(intent: EditIntent): void;
  apply(): Promise<boolean>;
  cancel(): void;
}

export function useEditFlow(onApplied?: (intent: EditIntent) => void): EditFlow {
  const deps = useDeps();
  const version = useWb((s) => s.version);
  const [intent, setIntent] = useState<EditIntent | null>(null);
  const [preview, setPreview] = useState<Preview | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const request = useRef(0);

  const run = useCallback(async (next: EditIntent, why: string | null) => {
    const id = ++request.current;
    setIntent(next);
    setBusy(true);
    setError(null);
    setNote(why);
    try {
      const result = await previewEdit(deps, next);
      if (id === request.current) setPreview(result);
    } catch (e) {
      if (id === request.current) {
        setPreview(null);
        setError((e as Error).message);
      }
    } finally {
      if (id === request.current) setBusy(false);
    }
  }, [deps]);

  const propose = useCallback((next: EditIntent) => void run(next, null), [run]);

  // The file changed under an open preview: preview again on the new file.
  useEffect(() => {
    if (preview && !busy && version && version !== preview.baseVersion) {
      void run(preview.edit, "The file changed, so this preview was made again on the new code.");
    }
  }, [version, preview, busy, run]);

  const cancel = useCallback(() => {
    request.current++;
    setIntent(null);
    setPreview(null);
    setError(null);
    setNote(null);
    setBusy(false);
  }, []);

  const apply = useCallback(async () => {
    if (!preview) return false;
    const id = ++request.current;
    setBusy(true);
    setError(null);
    try {
      const outcome = await applyEdit(deps, preview);
      if (id !== request.current) return false;
      if (outcome.status === "changed") {
        setPreview(outcome.preview);
        setNote("The file changed and this edit now does something different. Check the new preview.");
        return false;
      }
      const applied = preview.edit;
      cancel();
      onApplied?.(applied);
      return true;
    } catch (e) {
      if (id === request.current) setError((e as Error).message);
      return false;
    } finally {
      if (id === request.current) setBusy(false);
    }
  }, [cancel, deps, onApplied, preview]);

  return { preview, intent, busy, error, note, propose, apply, cancel };
}

/** One line in words, for headings and history. */
export function describeIntent(intent: EditIntent): string {
  switch (intent.op) {
    case "set":
      return `Set ${intent.path}.${intent.param} = ${intent.value}`;
    case "add":
      return `Add ${intent.type_name}${intent.name ? ` as ${intent.name}` : ""} after ${intent.after}`;
    case "remove":
      return `Remove ${intent.path}`;
    case "rename":
      return `Rename ${intent.path} to ${intent.new_name}`;
    case "move":
      return `Move ${intent.path} after ${intent.after}`;
    default:
      return "Edit";
  }
}
