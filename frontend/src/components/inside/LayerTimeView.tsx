import { useQuery } from "@tanstack/react-query";
import { useLiveMs } from "../../lib/live";
import { useMemo, useState } from "react";
import { useT } from "../../i18n";
import { api } from "../../lib/api";
import { heatHeight, heatmapOption, heatScale, themeFor } from "../../lib/charts";
import { useTheme } from "../../lib/theme";
import { EChart } from "../EChart";
import { HowToRead, Notice } from "./common";
import { ScaleBar } from "../ScaleBar";
import { Panel, Segmented } from "../ui/primitives";

/** Layer x time: each column is one monitor capture (about 700 in a long run), not an epoch. */
export function LayerTimeView({ runId }: { runId: string }) {
  const t = useT();
  const { dark } = useTheme();
  const live = useLiveMs(runId);
  const { data, error, isPending } = useQuery({ queryKey: ["layers", runId], queryFn: () => api.layers(runId), refetchInterval: live });
  const [selected, setSelected] = useState<string | null>(null);

  const metrics = data?.metrics ?? [];
  const current = metrics.find((m) => m.key === selected) ?? metrics[0];
  const option = useMemo(() => (current ? heatmapOption(current, themeFor(dark)) : null), [current, dark]);
  const scale = useMemo(() => (current ? heatScale(current, themeFor(dark)) : null), [current, dark]);

  let body;
  if (isPending) body = <p className="text-ink-2">{t("layertime.loading")}</p>;
  else if (error) body = <Notice>{t("layertime.error", { message: error.message })}</Notice>;
  else if (!current || !option || !scale) {
    body = <Notice>{t("layertime.none")}</Notice>;
  } else {
    body = (
      <div className="flex flex-col gap-3">
        <Segmented
          label={t("layertime.metric")}
          options={metrics.map((m) => ({ value: m.key, label: m.label }))}
          value={current.key}
          onChange={setSelected}
        />
        <Panel className="flex flex-col gap-2 px-5 py-4 sm:px-6">
          <EChart
            option={option}
            height={heatHeight(current.y.length)}
            label={t("layertime.label", { label: current.label })}
          />
          <ScaleBar scale={scale} label={current.log ? `${current.label} (log10)` : current.label} />
        </Panel>
        <HowToRead>
          {t("layertime.how")}{" "}
          {current.log && `${t("inside.logScale")} `}
          {current.how_to_read}
        </HowToRead>
      </div>
    );
  }

  return body;
}
