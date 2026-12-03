import { useMemo, useState } from "react";
import type { LayerStudy } from "../../lib/api";
import { themeFor } from "../../lib/charts";
import { type MapMode, epochMapOption } from "../../lib/insideCharts";
import { useTheme } from "../../lib/theme";
import { EChart } from "../EChart";
import { Button } from "../ui/primitives";
import { HowToRead, Notice } from "./common";

const ROW_PX = 22;

export function EpochMapView({ study }: { study: LayerStudy }) {
  const { dark } = useTheme();
  const [key, setKey] = useState<string | null>(null);
  const [mode, setMode] = useState<MapMode>("values");
  const current = study.maps.find((m) => m.key === key) ?? study.maps[0];
  const option = useMemo(() => (current ? epochMapOption(current, mode, themeFor(dark)) : null), [current, mode, dark]);

  if (!current || !option) return <Notice>This run did not record per-layer statistics.</Notice>;
  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center gap-x-6 gap-y-2">
        <div role="group" aria-label="Layer statistic" className="flex flex-wrap gap-2">
          {study.maps.map((m) => (
            <Button key={m.key} active={m.key === current.key} onClick={() => setKey(m.key)}>
              {m.label}
            </Button>
          ))}
        </div>
        <div role="group" aria-label="Map mode" className="flex gap-2">
          <Button active={mode === "values"} onClick={() => setMode("values")}>
            Values
          </Button>
          <Button active={mode === "change"} onClick={() => setMode("change")}>
            Change vs epoch 1
          </Button>
        </div>
      </div>
      <EChart
        option={option}
        height={Math.max(260, current.layers.length * ROW_PX + 130)}
        label={`${current.label} per layer and epoch (${mode})`}
      />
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
