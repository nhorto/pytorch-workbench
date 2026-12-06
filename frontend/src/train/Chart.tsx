/**
 * A small uPlot line chart over training steps, in the shared dark palette. The plot is made
 * once per set of series and updated in place with setData, so live rows don't flicker.
 */
import { useEffect, useRef } from "react";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";

export interface ChartSeries {
  label: string;
  color: string;
  /** dashed line (validation, or the second run in a comparison) */
  dash?: boolean;
  /** draw points too (sparse series such as validation) */
  points?: boolean;
}

export interface ChartProps {
  title: string;
  series: ChartSeries[];
  data: [number[], ...(number | null)[][]];
  /** y axis as a percentage (accuracy) */
  percent?: boolean;
  /** log-scale y (loss) */
  log?: boolean;
  /** a vertical marker at this step (the snapshot on the stage) */
  marker?: number | null;
  height?: number;
}

/** Whole steps only on the x axis. */
const STEP_INCRS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000, 500000];

const AXIS = { stroke: "#7d776b", grid: { stroke: "#262520", width: 1 }, ticks: { stroke: "#37352e", width: 1 },
  font: "11px 'IBM Plex Mono', ui-monospace, monospace" };

export function Chart({ title, series, data, percent, log, marker, height = 200 }: ChartProps) {
  const host = useRef<HTMLDivElement>(null);
  const plot = useRef<uPlot | null>(null);
  const markerRef = useRef<number | null>(marker ?? null);
  markerRef.current = marker ?? null;
  // uPlot throws while drawing axes that have nothing to range over (no rows yet; a log scale
  // without positive values), so the plot is made once there is data, and made again as log
  // once the loss has values to show on it.
  const hasData = data[0].length >= 2 && data.slice(1).some((s) => s.some((v) => v !== null));
  const logScale = !!log && data.slice(1).some((s) => s.filter((v) => v !== null && v > 0).length >= 2);
  const signature = `${series.map((s) => s.label + s.color).join("|")}:${percent}:${logScale}:${hasData}`;

  useEffect(() => {
    const el = host.current;
    if (!el || !hasData) return undefined;
    const opts: uPlot.Options = {
      width: Math.max(200, el.clientWidth),
      height,
      legend: { show: true, live: true },
      cursor: { drag: { x: true, y: false }, points: { size: 6 } },
      scales: { x: { time: false }, y: logScale ? { distr: 3, log: 10 } : { auto: true, range: percent ? [0, 1] : undefined } },
      axes: [
        { ...AXIS, label: "step", labelSize: 14, labelFont: AXIS.font, size: 36, incrs: STEP_INCRS },
        { ...AXIS, size: 52, values: percent ? (_u, v) => v.map((x) => `${Math.round(x * 100)}%`) : undefined },
      ],
      series: [
        { label: "step" },
        ...series.map((s) => ({
          label: s.label,
          stroke: s.color,
          width: 1.6,
          dash: s.dash ? [6, 4] : undefined,
          spanGaps: true,
          points: { show: s.points ?? false, size: 5, fill: s.color },
          value: (_u: uPlot, v: number | null) => (v === null || v === undefined ? "–" : percent ? `${(v * 100).toFixed(1)}%` : v.toPrecision(4)),
        })),
      ],
      hooks: {
        draw: [(u) => {
          const step = markerRef.current;
          if (step === null) return;
          const x = u.valToPos(step, "x", true);
          if (!(x >= u.bbox.left && x <= u.bbox.left + u.bbox.width)) return;
          const ctx = u.ctx;
          ctx.save();
          ctx.strokeStyle = "#ffd35a";
          ctx.lineWidth = 1.5 * devicePixelRatio;
          ctx.setLineDash([4 * devicePixelRatio, 3 * devicePixelRatio]);
          ctx.beginPath();
          ctx.moveTo(x, u.bbox.top);
          ctx.lineTo(x, u.bbox.top + u.bbox.height);
          ctx.stroke();
          ctx.restore();
        }],
      },
    };
    const u = new uPlot(opts, data as uPlot.AlignedData, el);
    plot.current = u;
    const observer = new ResizeObserver(() => u.setSize({ width: Math.max(200, el.clientWidth), height }));
    observer.observe(el);
    return () => {
      observer.disconnect();
      u.destroy();
      plot.current = null;
    };
    // data is applied by the next effect; the plot is rebuilt only when its series change
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [signature, height]);

  useEffect(() => {
    plot.current?.setData(data as uPlot.AlignedData, true);
  }, [data]);

  useEffect(() => {
    plot.current?.redraw(false, false);
  }, [marker]);

  const empty = !hasData;
  return (
    <figure className="chart">
      <figcaption className="chart__title">{title}</figcaption>
      <div className="chart__plot" ref={host} style={hasData ? undefined : { height: height + 36 }} />
      {empty ? <div className="chart__empty muted small">no values yet</div> : null}
    </figure>
  );
}
