import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { useT } from "../../i18n";
import { ApiError, api } from "../../lib/api";
import { themeFor } from "../../lib/charts";
import { useLiveMs } from "../../lib/live";
import { embeddingOption, embeddingRows, type ColourBy } from "../../lib/monitorCharts";
import { useTheme } from "../../lib/theme";
import { ChartCard } from "../ChartCard";
import { Segmented } from "../ui/primitives";
import { HowToRead, Notice, Slider, queryStatus } from "./common";

type Method = "pca" | "umap";

/** Embeddings: the monitored samples projected to 2-D (PCA or UMAP) at one epoch, coloured by true
 * class, predicted class or outcome. Each epoch is projected on its own axes. */
export function EmbeddingsView({ runId }: { runId: string }) {
  const t = useT();
  const { dark } = useTheme();
  const live = useLiveMs(runId);
  const [method, setMethod] = useState<Method>("pca");
  const [colour, setColour] = useState<ColourBy>("true");
  const [epoch, setEpoch] = useState<number | null>(null);
  const q = useQuery({
    queryKey: ["embeddings", runId, epoch, method],
    // While a run trains, the epoch on screen can lose its embeddings (docs/inspeccion.md): then the
    // one the server picks, not an error.
    queryFn: () =>
      api.embeddings(runId, epoch, method).catch((e: unknown) => {
        if (epoch === null || !(e instanceof ApiError) || e.status !== 400) throw e;
        setEpoch(null); // so that the next refresh asks for it directly
        return api.embeddings(runId, null, method);
      }),
    refetchInterval: live,
    placeholderData: keepPreviousData,
  });
  const view = q.data;
  const option = useMemo(() => (view?.available ? embeddingOption(view, colour, themeFor(dark)) : null), [view, colour, dark]);

  const status = queryStatus(q, t("emb.what"));
  if (status || !view) return status;
  if (!view.available || !option) return <Notice>{view.reason ?? t("emb.empty")}</Notice>;

  const idx = Math.max(view.epochs.indexOf(view.epoch ?? -1), 0);
  const used = view.method === "umap" ? "UMAP" : "PCA";
  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
        <Segmented
          label={t("emb.projection")}
          options={[
            { value: "pca", label: "PCA" },
            { value: "umap", label: "UMAP", muted: !view.umap_available },
          ]}
          value={method}
          onChange={setMethod}
        />
        <Segmented
          label={t("emb.colourBy")}
          options={[
            { value: "true", label: t("emb.byTrue") },
            { value: "pred", label: t("emb.byPred") },
            { value: "outcome", label: t("emb.byOutcome") },
          ]}
          value={colour}
          onChange={setColour}
        />
        {view.epochs.length > 1 && (
          <Slider
            label={t("chart.epoch")}
            max={view.epochs.length - 1}
            value={idx}
            text={(i) => String(view.epochs[i] ?? "-")}
            onCommit={(i) => setEpoch(view.epochs[i] ?? null)}
          />
        )}
      </div>
      {view.note && <p className="text-ui text-ink-2">{view.note}</p>}
      <ChartCard
        title={t("emb.title", { method: used, epoch: view.epoch ?? "-" })}
        note={t("emb.samples", { n: view.points.length })}
        option={option}
        label={t("emb.label", { method: used, epoch: view.epoch ?? "-" })}
        table={embeddingRows(view)}
        height={460}
      />
      <HowToRead>{t("emb.how")}</HowToRead>
    </div>
  );
}
