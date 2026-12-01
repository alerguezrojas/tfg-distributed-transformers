import { useQuery } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { api } from "../lib/api";
import { heatmapOption, themeFor } from "../lib/charts";
import { useTheme } from "../lib/theme";
import { EChart } from "./EChart";
import { Button, Card, CardBody, CardHeader, CardTitle } from "./ui/primitives";

const ROW_PX = 22;

export function LayersSection({ runId }: { runId: string }) {
  const { dark } = useTheme();
  const { data, error, isPending } = useQuery({ queryKey: ["layers", runId], queryFn: () => api.layers(runId) });
  const [selected, setSelected] = useState<string | null>(null);

  const metrics = data?.metrics ?? [];
  const current = metrics.find((m) => m.key === selected) ?? metrics[0];
  const option = useMemo(() => (current ? heatmapOption(current, themeFor(dark)) : null), [current, dark]);

  let body;
  if (isPending) body = <p className="text-muted-foreground">Loading layer statistics...</p>;
  else if (error) body = <p className="text-error">Could not load the layers: {error.message}</p>;
  else if (!current || !option) {
    body = <p className="text-muted-foreground">This run did not record layer statistics.</p>;
  } else {
    body = (
      <div className="flex flex-col gap-4">
        <div role="group" aria-label="Layer metric" className="flex flex-wrap gap-2">
          {metrics.map((m) => (
            <Button key={m.key} active={m.key === current.key} onClick={() => setSelected(m.key)}>
              {m.label}
            </Button>
          ))}
        </div>
        <EChart
          option={option}
          height={Math.max(260, current.y.length * ROW_PX + 130)}
          label={`${current.label} per layer over training`}
        />
        <p className="text-sm text-muted-foreground">
          <span className="font-medium text-foreground">How to read it. </span>
          Each row is a layer (first layer on top) and each column a moment of training.{" "}
          {current.log && "Colours are on a log scale: each step is a factor of ten. "}
          {current.how_to_read}
        </p>
      </div>
    );
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle>Layers</CardTitle>
        <p className="text-sm text-muted-foreground">Per-layer statistics over training, in depth order.</p>
      </CardHeader>
      <CardBody>{body}</CardBody>
    </Card>
  );
}
