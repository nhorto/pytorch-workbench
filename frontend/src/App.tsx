/**
 * A plain shell over the foundation: header, layer list + inspector + history on the left,
 * the stage slot in the centre, the code editor on the right. Scaffolding, not the final
 * layout: every panel is a self-contained component that reads the shared store.
 */
import { useCallback, useState } from "react";
import type { EditIntent } from "./api/actions";
import { useDeps } from "./api/react";
import { CodeEditor } from "./editor/CodeEditor";
import { EditPreview } from "./model/EditPreview";
import { HistoryPanel } from "./model/HistoryPanel";
import { Inspector } from "./model/Inspector";
import { LayerList } from "./model/LayerList";
import { useEditFlow } from "./model/useEditFlow";
import { Header } from "./shell/Header";
import { StageSlot } from "./shell/StageSlot";

export function App() {
  const deps = useDeps();
  const [tab, setTab] = useState<"inspect" | "history">("inspect");
  const onApplied = useCallback((intent: EditIntent) => {
    // Follow the layer through a rename or an add.
    if (intent.op === "rename") deps.dispatch({ type: "select", path: intent.new_name });
    if (intent.op === "remove") deps.dispatch({ type: "select", path: null });
  }, [deps]);
  const flow = useEditFlow(onApplied);

  return (
    <div className="app">
      <Header />
      <main className="app-main">
        <aside className="panel panel--left" aria-label="Layers">
          <LayerList />
          <div className="tabs" role="tablist">
            <button type="button" role="tab" aria-selected={tab === "inspect"} onClick={() => setTab("inspect")}>Inspector</button>
            <button type="button" role="tab" aria-selected={tab === "history"} onClick={() => setTab("history")}>History</button>
          </div>
          <div className="panel__scroll">
            {tab === "inspect" ? <Inspector onPropose={flow.propose} busy={flow.busy} /> : <HistoryPanel />}
          </div>
        </aside>
        <section className="panel panel--stage" aria-label="Stage">
          <StageSlot />
        </section>
        <section className="panel panel--code" aria-label="Code">
          <CodeEditor />
        </section>
      </main>
      <EditPreview flow={flow} />
    </div>
  );
}
