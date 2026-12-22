import { useMemo, useState } from "react";
import { useT } from "../../i18n";
import type { LayerStudy } from "../../lib/api";
import { blockName } from "../../lib/blocks";
import { heatHeight, themeFor } from "../../lib/charts";
import { type MapMode, epochMapOption, epochScale } from "../../lib/insideCharts";
import { useTheme } from "../../lib/theme";
import { EChart } from "../EChart";
import { ScaleBar } from "../ScaleBar";
import { Plate, Segmented } from "../ui/primitives";
import { HowToRead, Notice } from "./common";

/** Layer by epoch. The values block by block are in the "Blocks" view, so this one opens on how far
 * each layer has moved since the first epoch; the values stay for the layers that are not blocks. */
export function EpochMapView({ study }: { study: LayerStudy }) {
  const t = useT();
  const { dark } = useTheme();
  const [key, setKey] = useState<string | null>(null);
  const [mode, setMode] = useState<MapMode>("change");
  const current = study.maps.find((m) => m.key === key) ?? study.maps[0];
  const option = useMemo(() => (current ? epochMapOption(current, mode, themeFor(dark)) : null), [current, mode, dark]);

  const scale = useMemo(() => (current ? epochScale(current, mode, themeFor(dark)) : null), [current, mode, dark]);

  if (!current || !option || !scale) return <Notice>{t("inside.noStats")}</Notice>;
  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center gap-x-6 gap-y-2">
        <Segmented
          label={t("inside.statistic")}
          options={study.maps.map((m) => ({ value: m.key, label: m.label }))}
          value={current.key}
          onChange={setKey}
        />
        <Segmented
          label={t("inside.mapMode")}
          options={[
            { value: "values", label: t("inside.values") },
            { value: "change", label: t("inside.change") },
          ]}
          value={mode}
          onChange={setMode}
        />
      </div>
      <Plate className="flex flex-col gap-2">
        <EChart
          option={option}
          height={heatHeight(current.layers.length)}
          label={t("inside.mapLabel", { label: current.label, mode: t(mode === "change" ? "inside.modeChange" : "inside.modeValues") })}
        />
        <ScaleBar
          scale={scale}
          label={mode === "change" ? current.change_label : current.log ? `${current.label} (log10)` : current.label}
        />
      </Plate>
      {current.omitted_layers.length > 0 && (
        <p className="text-ui text-ink-2">
          {t("inside.omitted", { n: current.omitted_layers.length, names: current.omitted_layers.map(blockName).join(", "), note: current.omitted_note })}
        </p>
      )}
      <HowToRead>
        {t("inside.mapHow")}{" "}
        {mode === "values"
          ? current.log && `${t("inside.logScale")} `
          : `${t("inside.changeHow", { label: current.change_label, extra: current.log ? t("inside.changeLog") : "" })} `}
        {current.how_to_read}
      </HowToRead>
    </div>
  );
}
