import { Suspense, lazy } from "react";
import type { EChartsCoreOption } from "echarts/core";

// ECharts is the heaviest dependency (about 600 kB): it loads in its own chunk, when the first
// chart is drawn, so the Runs page and the shell do not pay for it.
const Canvas = lazy(() => import("./EChartCanvas"));

interface Props {
  option: EChartsCoreOption;
  height: number;
  label: string;
  /** Called with the name of the point that was clicked, for the points that carry one. */
  onPick?: (name: string) => void;
}

/** A chart box: ``height`` already includes the X axis, so the box never scrolls inside. The
 * box keeps its height while the library loads, so the page does not jump. */
export function EChart(props: Props) {
  return (
    <Suspense fallback={<div role="img" aria-label={props.label} style={{ height: props.height, width: "100%" }} />}>
      <Canvas {...props} />
    </Suspense>
  );
}
