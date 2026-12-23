import { BarChart, CustomChart, HeatmapChart, LineChart, ScatterChart } from "echarts/charts";
import {
  GridComponent,
  LegendComponent,
  MarkAreaComponent,
  MarkLineComponent,
  MarkPointComponent,
  TooltipComponent,
  VisualMapComponent,
} from "echarts/components";
import * as echarts from "echarts/core";
import type { EChartsCoreOption } from "echarts/core";
import { CanvasRenderer } from "echarts/renderers";
import { useEffect, useRef } from "react";

echarts.use([
  BarChart,
  CustomChart,
  HeatmapChart,
  LineChart,
  ScatterChart,
  GridComponent,
  LegendComponent,
  MarkAreaComponent,
  MarkLineComponent,
  MarkPointComponent,
  TooltipComponent,
  VisualMapComponent,
  CanvasRenderer,
]);

interface Props {
  option: EChartsCoreOption;
  height: number;
  label: string;
  /** Called with the name of the point that was clicked, for the points that carry one. */
  onPick?: (name: string) => void;
}

/** The ECharts instance (this file is the only importer of echarts; EChart.tsx loads it on demand). Thin wrapper: resizes with its box and disposes on unmount.
 * ``height`` already includes the X axis, so the box never scrolls inside. */
export default function EChartCanvas({ option, height, label, onPick }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const chart = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const c = echarts.init(el);
    chart.current = c;
    const ro = new ResizeObserver(() => c.resize());
    ro.observe(el);
    return () => {
      ro.disconnect();
      c.dispose();
      chart.current = null;
    };
  }, []);

  useEffect(() => {
    chart.current?.setOption(option, true);
    // The canvas measures text once: draw again when the Geist font have finished loading.
    let live = true;
    void document.fonts?.ready.then(() => {
      if (live) chart.current?.setOption(option, true);
    });
    return () => {
      live = false;
    };
  }, [option]);

  useEffect(() => {
    const c = chart.current;
    if (!c || !onPick) return;
    const picked = (p: { data?: unknown }) => {
      const name = (p.data as { name?: unknown } | undefined)?.name;
      if (typeof name === "string") onPick(name);
    };
    c.on("click", picked);
    return () => {
      if (!c.isDisposed()) c.off("click", picked);
    };
  }, [onPick]);

  return <div ref={ref} role="img" aria-label={label} style={{ height, width: "100%" }} />;
}
