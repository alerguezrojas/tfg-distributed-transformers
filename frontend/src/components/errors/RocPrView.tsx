import { useMemo, useState } from "react";
import { useT } from "../../i18n";
import { prOption, rocOption, sweepOption, evolutionOption } from "../../lib/errorCharts";
import { themeFor } from "../../lib/charts";
import {
  BOOT_CHOICES,
  MACRO_LABELS,
  bootCost,
  curvesTable,
  defaultBoot,
  evolutionTable,
  f2,
  f3,
  firstClasses,
  fmtCount,
  intervalText,
  rocTable,
  sweepTable,
} from "../../lib/errors";
import { errorsApi, type CurvesResult, type DataChoice } from "../../lib/errorsApi";
import { useTheme } from "../../lib/theme";
import { ChartCard } from "../ChartCard";
import { HowToRead } from "../inside/common";
import { KpiStrip } from "../overview/KpiStrip";
import { Check, Panel } from "../ui/primitives";
import { ClassChips, DataSwitch, LabelledSelect, Result, ScopeNote, ThresholdSlider, useErrorQuery } from "./common";
import { useErrors } from "./context";
import { TableDetails } from "./TableDetails";

/** ROC and PR: the curves of each class, the metrics against the threshold, intervals and the
 * per-class table. */
export function RocPrView() {
  const { id, scope, ov } = useErrors();
  const t = useT();
  const data: DataChoice = scope.data ?? "full";
  const n = scope.source === "test" ? (ov.n_test ?? 0) : data === "full" ? (ov.n_full ?? ov.n_monitored ?? 0) : (ov.n_monitored ?? 0);
  const [boot, setBoot] = useState<number | null>(null);
  const [perClassCi, setPerClassCi] = useState(false);
  const nBoot = boot ?? defaultBoot(n, ov.classes.length);
  const sc = { ...scope, data };
  const q = useErrorQuery(["curves", sc.source, sc.epoch, data, sc.threshold ?? null, nBoot, perClassCi], () => errorsApi.curves(id, sc, { nBoot, perClassCi }));
  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
        <DataSwitch value={data} />
        {q.data?.sweep && q.data.threshold != null && <ThresholdSlider value={q.data.threshold} hint={t("err.cv.hint")} />}
        <LabelledSelect label={t("err.cv.ci")} value={nBoot} onChange={(v) => setBoot(Number(v))}>
          {BOOT_CHOICES.map((b) => (
            <option key={b} value={b}>
              {b === 0 ? t("err.cv.off") : t("err.cv.resamples", { n: fmtCount(b) })}
            </option>
          ))}
        </LabelledSelect>
        <Check label={t("err.cv.perClassCi")} checked={perClassCi} disabled={nBoot === 0} onChange={(e) => setPerClassCi(e.target.checked)} />
      </div>
      {bootCost(n, ov.classes.length, nBoot) && <p className="m-0 text-ui text-ink-2">{bootCost(n, ov.classes.length, nBoot)}</p>}
      <Result q={q} what={t("err.what.curves")}>
        {(r) => <Body r={r} />}
      </Result>
    </div>
  );
}

function Body({ r }: { r: CurvesResult }) {
  const { scope, ov } = useErrors();
  const t = useT();
  const { dark } = useTheme();
  const theme = themeFor(dark);
  const names = r.table.map((c) => c.name);
  const [picked, setPicked] = useState<string[] | null>(null);
  const shown = picked ?? firstClasses(names, 5);
  const roc = useMemo(() => rocOption(r, shown, theme), [r, shown, theme]);
  const pr = useMemo(() => prOption(r, shown, theme), [r, shown, theme]);
  const sweep = useMemo(() => sweepOption(r, theme), [r, theme]);
  const evolution = useMemo(() => (r.evolution ? evolutionOption(r.evolution, Object.keys(r.evolution.series), theme, scope.epoch) : null), [r.evolution, theme, scope.epoch]);
  const where = r.threshold == null ? t("err.cv.whereArgmax") : t("err.cv.whereThr", { t: f2(r.threshold) });
  const classes = r.classes.length > 0;
  return (
    <>
      <ScopeNote>{r.note}</ScopeNote>
      <KpiStrip
        label={t("err.cv.area")}
        items={[
          { label: t("err.macro.auc"), value: f3(r.macro_auc), note: t("err.cv.meanClasses") },
          { label: t("err.micro.auc"), value: f3(r.micro_auc), note: t("err.cv.pooled") },
          { label: t("err.macro.ap"), value: f3(r.macro_ap), note: t("err.cv.avgPrecision") },
          { label: t("err.micro.ap"), value: f3(r.micro_ap), note: t("err.cv.pooled") },
        ]}
      />
      {r.task === "multiclass" && <p className="m-0 text-ui text-ink-2">{t("err.cv.oneVsRest")}</p>}
      {classes && (
        <>
          <ClassChips label={t("err.cv.classes")} names={names} value={shown} onChange={setPicked} max={8} />
          <div className="grid grid-cols-[minmax(0,1fr)] gap-4 lg:grid-cols-2">
            <ChartCard title="ROC" note={t("err.cv.rocNote")} option={roc} label={t("err.cv.rocLabel")} height={360} table={rocTable(r, "roc", shown)} />
            <ChartCard title={t("err.cv.prTitle")} note={t("err.cv.prNote")} option={pr} label={t("err.cv.prLabel")} height={360} table={rocTable(r, "pr", shown)} />
          </div>
        </>
      )}
      {!classes && <p className="m-0 text-ui text-ink-2">{t("err.cv.tooMany", { n: fmtCount(ov.classes.length) })}</p>}
      <HowToRead>
        {t("err.cv.how")}
      </HowToRead>
      {r.sweep ? (
        <ChartCard
          title={t("err.cv.sweep")}
          note={r.threshold_note ?? undefined}
          option={sweep}
          label={t("err.cv.sweepLabel")}
          height={320}
          table={sweepTable(r)}
        >
          {r.threshold_warning && <p className="m-0 pb-2 text-ui text-critical">{r.threshold_warning}</p>}
        </ChartCard>
      ) : (
        <p className="m-0 text-ui text-ink-2">{t("err.cv.noThreshold")}</p>
      )}
      {r.intervals && (
        <section className="flex flex-col gap-3">
          <h3 className="m-0 text-base font-semibold">{t("err.cv.withCi")}</h3>
          <KpiStrip
            label={t("err.cv.withCiLabel")}
            items={Object.entries(r.intervals.metrics).map(([k, v]) => ({
              label: MACRO_LABELS[k] ? t(MACRO_LABELS[k]) : k,
              value: f3(v.estimate),
              note: v.lo != null && v.hi != null ? `[${f3(v.lo)}, ${f3(v.hi)}]` : undefined,
            }))}
          />
          <ScopeNote>
            {t("err.cv.ciNote", { note: r.intervals.note, where })}
          </ScopeNote>
        </section>
      )}
      <Panel className="p-2 sm:p-4">
        <h3 className="m-0 px-2 pb-3 text-base font-semibold">{t("err.cv.perClass", { where })}</h3>
        <div className="overflow-x-auto">
          <table className="w-full border-separate border-spacing-0 text-ui">
            <caption className="sr-only">{t("err.cv.caption", { where })}</caption>
            <thead>
              <tr>
                {(["err.col.class", "err.col.samples", "err.col.auc", "err.col.ap", "err.col.f1", "err.col.sensitivity", "err.col.specificity", "err.col.precision"] as const).map((h, k) => (
                  <th key={h} scope="col" className={`sticky top-[var(--sticky-top)] h-9 border-b border-rule-soft bg-surface-2 px-3 text-xs font-medium whitespace-nowrap text-ink-2 ${k === 0 ? "text-left" : "text-right"}`}>
                    {t(h)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {r.table.map((c) => (
                <tr key={c.name} className="hover:bg-surface-2">
                  <th scope="row" className="h-9 border-b border-rule-soft px-3 text-left font-normal [overflow-wrap:anywhere]">
                    {c.name}
                  </th>
                  <td className="h-9 border-b border-rule-soft px-3 text-right tabular-nums">{fmtCount(c.support)}</td>
                  {(["auc", "ap", "f1", "sensitivity", "specificity"] as const).map((k) => (
                    <td key={k} className="h-9 border-b border-rule-soft px-3 text-right whitespace-nowrap tabular-nums">
                      {c.ci?.[k] ? intervalText(c.ci[k]) : f3(c[k])}
                    </td>
                  ))}
                  <td className="h-9 border-b border-rule-soft px-3 text-right tabular-nums">{f3(c.precision)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
      <TableDetails title={t("err.cv.table")} data={curvesTable(r)} />
      {evolution && r.evolution && (
        <ChartCard title={t("err.cv.evolution")} note={t("err.cv.evolutionNote")} option={evolution} label={t("err.cv.evolutionLabel")} height={260} table={evolutionTable(r.evolution)} />
      )}
    </>
  );
}
