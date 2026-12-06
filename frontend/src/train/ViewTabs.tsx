/** Model / Train / Runs: which view fills the window. The count shows runs still training. */
import { useMemo } from "react";
import { useWb } from "../api/react";
import { liveRuns } from "./runData";
import "./train.css";

export type AppView = "model" | "train" | "runs";

export function ViewTabs({ view, onChange }: { view: AppView; onChange(view: AppView): void }) {
  const runs = useWb((s) => s.runs);
  const training = useMemo(() => liveRuns(runs).length, [runs]);
  const tabs: [AppView, string][] = [["model", "Model"], ["train", "Train"], ["runs", "Runs"]];
  return (
    <nav className="view-tabs" role="tablist" aria-label="Views">
      {tabs.map(([key, label]) => (
        <button key={key} type="button" role="tab" aria-selected={view === key} onClick={() => onChange(key)}>
          {label}
          {key === "train" && training ? <span className="view-tabs__live" title={`${training} training`}>●</span> : null}
        </button>
      ))}
    </nav>
  );
}
