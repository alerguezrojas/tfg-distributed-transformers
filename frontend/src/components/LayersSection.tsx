import { useQuery } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { api } from "../lib/api";
import { heatHeight, heatmapOption, heatScale, themeFor } from "../lib/charts";
import { useTheme } from "../lib/theme";
import { EChart } from "./EChart";
import { HowToRead, Notice } from "./inside/common";
import { ScaleBar } from "./ScaleBar";
import { Panel, Section, Segmented } from "./ui/primitives";

export function LayersSection({ runId }: { runId: string }) {
  const { dark } = useTheme();
  const { data, error, isPending } = useQuery({ queryKey: ["layers", runId], queryFn: () => api.layers(runId) });
  const [selected, setSelected] = useState<string | null>(null);

  const metrics = data?.metrics ?? [];
  const current = metrics.find((m) => m.key === selected) ?? metrics[0];
  const option = useMemo(() => (current ? heatmapOption(current, themeFor(dark)) : null), [current, dark]);
  const scale = useMemo(() => (current ? heatScale(current, themeFor(dark)) : null), [current, dark]);

  let body;
  if (isPending) body = <p className="text-ink-2">Loading layer statistics...</p>;
  else if (error) body = <Notice>Could not load the layers: {error.message}</Notice>;
  else if (!current || !option || !scale) {
    body = <Notice>This run did not record layer statistics.</Notice>;
  } else {
    body = (
      <div className="flex flex-col gap-3">
        <Segmented
          label="Layer metric"
          options={metrics.map((m) => ({ value: m.key, label: m.label }))}
          value={current.key}
          onChange={setSelected}
        />
        <Panel className="flex flex-col gap-2 px-4 py-3">
          <EChart
            option={option}
            height={heatHeight(current.y.length)}
            label={`${current.label} per layer over training`}
          />
          <ScaleBar scale={scale} label={current.log ? `${current.label} (log10)` : current.label} />
        </Panel>
        <HowToRead>
          Each row is a layer (first layer on top) and each column a moment of training.{" "}
          {current.log && "Colours are on a log scale: each step is a factor of ten. "}
          {current.how_to_read}
        </HowToRead>
      </div>
    );
  }

  return (
    <Section title="Layers" description="Per-layer statistics over training, in depth order.">
      {body}
    </Section>
  );
}
