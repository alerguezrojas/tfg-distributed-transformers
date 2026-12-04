import { useMemo, useState } from "react";
import type { LayerStudy } from "../../lib/api";
import { heatHeight, themeFor } from "../../lib/charts";
import { type MapMode, epochMapOption, epochScale } from "../../lib/insideCharts";
import { useTheme } from "../../lib/theme";
import { EChart } from "../EChart";
import { ScaleBar } from "../ScaleBar";
import { Panel, Segmented } from "../ui/primitives";
import { HowToRead, Notice } from "./common";

export function EpochMapView({ study }: { study: LayerStudy }) {
  const { dark } = useTheme();
  const [key, setKey] = useState<string | null>(null);
  const [mode, setMode] = useState<MapMode>("values");
  const current = study.maps.find((m) => m.key === key) ?? study.maps[0];
  const option = useMemo(() => (current ? epochMapOption(current, mode, themeFor(dark)) : null), [current, mode, dark]);

  const scale = useMemo(() => (current ? epochScale(current, mode, themeFor(dark)) : null), [current, mode, dark]);

  if (!current || !option || !scale) return <Notice>This run did not record per-layer statistics.</Notice>;
  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center gap-x-6 gap-y-2">
        <Segmented
          label="Layer statistic"
          options={study.maps.map((m) => ({ value: m.key, label: m.label }))}
          value={current.key}
          onChange={setKey}
        />
        <Segmented
          label="Map mode"
          options={[
            { value: "values", label: "Values" },
            { value: "change", label: "Change vs epoch 1" },
          ]}
          value={mode}
          onChange={setMode}
        />
      </div>
      <Panel className="flex flex-col gap-2 px-5 py-4 sm:px-6">
        <EChart
          option={option}
          height={heatHeight(current.layers.length)}
          label={`${current.label} per layer and epoch (${mode})`}
        />
        <ScaleBar
          scale={scale}
          label={mode === "change" ? current.change_label : current.log ? `${current.label} (log10)` : current.label}
        />
      </Panel>
      {current.omitted_layers.length > 0 && (
        <p className="text-ui text-ink-2">
          Not drawn ({current.omitted_layers.length}): {current.omitted_layers.join(", ")}. {current.omitted_note}
        </p>
      )}
      <HowToRead>
        Each row is a layer (first layer on top) and each column an epoch: the median of the captures taken in it.{" "}
        {mode === "values"
          ? current.log && "Colours are on a log scale: each step is a factor of ten. "
          : `Colours show how far each layer moved from the first epoch (${current.change_label}); red is higher, blue lower${
              current.log ? ", and +1 means ten times larger" : ""
            }. `}
        {current.how_to_read}
      </HowToRead>
    </div>
  );
}
