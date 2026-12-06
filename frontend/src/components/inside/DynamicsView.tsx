import { useQuery } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { useT } from "../../i18n";
import { api, type DynamicsView as Dynamics } from "../../lib/api";
import { themeFor } from "../../lib/charts";
import { sampleImageUrl } from "../../lib/errorsApi";
import { useLiveMs } from "../../lib/live";
import {
  MAX_REGION_SAMPLES,
  REGIONS,
  cartographyOption,
  cartographyRows,
  flipsOption,
  flipsRows,
  regionColour,
  regionLabel,
  regionSamples,
  type DynColour,
  type Region,
} from "../../lib/monitorCharts";
import { useTheme } from "../../lib/theme";
import { ChartCard } from "../ChartCard";
import { Panel, Segmented } from "../ui/primitives";
import { HowToRead, Notice, queryStatus } from "./common";

/** Dynamics: data cartography (Swayamdipta et al., 2020) of the monitored samples and the samples
 * that flip between right and wrong from one inspected epoch to the next. */
export function DynamicsView({ runId }: { runId: string }) {
  const t = useT();
  const live = useLiveMs(runId);
  const q = useQuery({ queryKey: ["dynamics", runId], queryFn: () => api.dynamics(runId), refetchInterval: live });
  const status = queryStatus(q, t("dyn.what"));
  if (status || !q.data) return status;
  const view = q.data;
  if (!view.available) return <Notice>{view.reason ?? t("dyn.none")}</Notice>;
  return <Loaded runId={runId} view={view} />;
}

function Loaded({ runId, view }: { runId: string; view: Dynamics }) {
  const t = useT();
  const { dark } = useTheme();
  const theme = themeFor(dark);
  const [colour, setColour] = useState<DynColour>("region");
  const [region, setRegion] = useState<Region>("hard");
  const map = useMemo(() => cartographyOption(view, colour, theme), [view, colour, theme]);
  const flips = useMemo(() => flipsOption(view, theme), [view, theme]);
  const first = view.epochs[0] ?? 1;
  const last = view.epochs[view.epochs.length - 1] ?? first;
  const part = useMemo(() => regionSamples(view.samples, region), [view.samples, region]);
  const shown = part.slice(0, MAX_REGION_SAMPLES);
  const name = (r: Region) => regionLabel(r);

  return (
    <div className="flex flex-col gap-5">
      <p className="max-w-4xl text-ui text-ink-2">{t("dyn.lead", { n: view.epochs.length, first, last })}</p>
      <Segmented
        label={t("emb.colourBy")}
        options={[
          { value: "region", label: t("dyn.byRegion") },
          { value: "correct", label: t("dyn.byCorrect") },
        ]}
        value={colour}
        onChange={setColour}
      />
      <ChartCard
        title={t("dyn.title")}
        note={t("dyn.note", { n: view.samples.length })}
        option={map}
        label={t("dyn.label")}
        table={cartographyRows(view)}
        height={440}
      />
      <HowToRead>{t("dyn.how")}</HowToRead>

      <dl className="m-0 grid grid-cols-3 gap-3">
        {([...REGIONS].reverse() as Region[]).map((r) => (
          <Panel key={r} className="px-5 py-4">
            <dt className="flex items-center gap-2 text-ui text-ink-2">
              <span aria-hidden className="inline-block size-2.5 rounded-full" style={{ background: regionColour(r, theme) }} />
              {name(r)}
            </dt>
            <dd className="m-0 text-2xl font-semibold tabular-nums">{view.counts[r] ?? 0}</dd>
          </Panel>
        ))}
      </dl>

      <section className="flex flex-col gap-3" aria-label={t("dyn.samplesOf")}>
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
          <h3 className="m-0 text-base font-semibold">{t("dyn.samplesOf")}</h3>
          <Segmented
            label={t("dyn.region")}
            options={REGIONS.map((r) => ({ value: r, label: name(r) }))}
            value={region}
            onChange={setRegion}
          />
        </div>
        {region === "hard" && <p className="max-w-4xl text-ui text-ink-2">{t("dyn.hardHint")}</p>}
        {part.length === 0 ? (
          <p className="text-ui text-ink-2">{t("dyn.noneInRegion")}</p>
        ) : (
          <>
            <p className="text-ui text-ink-2">
              {t("dyn.listCount", { n: part.length })}
              {part.length > shown.length ? ` ${t("dyn.listShowing", { shown: shown.length })}` : ""}
            </p>
            <ul className="m-0 grid list-none grid-cols-2 gap-3 p-0 sm:grid-cols-3 lg:grid-cols-4">
              {shown.map((s) => (
                <li key={s.pos} className="flex flex-col gap-1.5 rounded-[16px] bg-surface p-3">
                  {view.has_thumbs && (
                    <img
                      src={sampleImageUrl(runId, s.pos, "tissue", null, 160)}
                      alt={t("dyn.sampleAlt", { pos: s.pos, true: s.true })}
                      loading="lazy"
                      className="aspect-square w-full rounded-image object-cover"
                    />
                  )}
                  <span className="text-ui font-medium">{t("dyn.sampleTitle", { pos: s.pos, true: s.true })}</span>
                  <span className="text-xs text-ink-2">
                    {t("dyn.sampleLine", { pred: s.pred, confidence: s.confidence.toFixed(2), variability: s.variability.toFixed(2) })}
                  </span>
                </li>
              ))}
            </ul>
          </>
        )}
      </section>

      <ChartCard
        title={t("dyn.flipsTitle")}
        note={t("dyn.flipsNote")}
        option={flips}
        label={t("dyn.flipsLabel")}
        table={flipsRows(view)}
        height={300}
      />
    </div>
  );
}
