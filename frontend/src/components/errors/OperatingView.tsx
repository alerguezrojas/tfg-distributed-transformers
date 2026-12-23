import { useMemo, useState } from "react";
import { useT } from "../../i18n";
import type { MessageKey } from "../../i18n/en";
import { themeFor } from "../../lib/charts";
import { operatingRocOption } from "../../lib/errorCharts";
import { BOOT_CHOICES, POINT_HELP, POINT_LABELS, cutoffTable, defaultThreshold, f3, fmtCount, operatingTable, twoByTwo } from "../../lib/errors";
import { errorsApi, type Criterion, type DataChoice, type OperatingResult } from "../../lib/errorsApi";
import { useTheme } from "../../lib/theme";
import { ChartCard } from "../ChartCard";
import { HowToRead } from "../inside/common";
import { KpiStrip } from "../overview/KpiStrip";
import { Check, Input, Plate, Segmented } from "../ui/primitives";
import { DataSwitch, LabelledSelect, Result, ScopeNote, ThresholdSlider, useErrorQuery } from "./common";
import { useErrors } from "./context";
import { TableDetails } from "./TableDetails";
import { ValueTable } from "../ValueTable";

const CRITERION_LABELS: Record<Criterion, MessageKey> = {
  fixed: "err.op.fixed",
  validation: "err.op.recorded",
  sensitivity: "err.op.target",
  youden: "err.op.youden",
};
const TARGETS = [0.8, 0.9, 0.95, 0.99];

/** Operating point: pick a threshold for one class and read what it costs and what it buys. */
export function OperatingView() {
  const { id, scope, ov } = useErrors();
  const t = useT();
  const data: DataChoice = scope.data ?? "full";
  const [cls, setCls] = useState(0);
  const [criterion, setCriterion] = useState<Criterion>("fixed");
  const [target, setTarget] = useState(0.9);
  const [ownPrevalence, setOwnPrevalence] = useState(false);
  const [prevalencePct, setPrevalencePct] = useState(10);
  const [boot, setBoot] = useState(200);
  const prevalence = ownPrevalence ? Math.min(Math.max(prevalencePct, 0.1), 99.9) / 100 : null;
  const sc = { ...scope, data };
  const q = useErrorQuery(["operating", sc.source, sc.epoch, data, sc.threshold ?? null, cls, criterion, target, prevalence, boot], () =>
    errorsApi.operating(id, sc, { cls, criterion, target, prevalence, nBoot: boot }),
  );
  const criteria = (q.data?.criteria ?? ["fixed", "sensitivity", "youden"]) as Criterion[];
  const chosen = criteria.includes(criterion) ? criterion : "fixed";
  const names = ov.classes;
  return (
    <div className="flex flex-col gap-4">
      {ov.task === "multiclass" && <p className="m-0 max-w-3xl text-ui text-ink-2">{t("err.op.oneVsRest")}</p>}
      <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
        <DataSwitch value={data} />
        {names.length > 1 && (
          <LabelledSelect label={t("err.mis.class")} value={cls} onChange={(v) => setCls(Number(v))}>
            {names.map((n, i) => (
              <option key={n} value={i}>
                {n}
              </option>
            ))}
          </LabelledSelect>
        )}
        <Segmented label={t("err.op.how")} options={criteria.map((c) => ({ value: c, label: t(CRITERION_LABELS[c]) }))} value={chosen} onChange={setCriterion} />
      </div>
      <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
        {chosen === "fixed" && <ThresholdSlider value={scope.threshold ?? defaultThreshold(ov.threshold)} hint={t("err.op.fixedHint")} />}
        {chosen === "sensitivity" && (
          <LabelledSelect label={t("err.op.atLeast")} value={target} onChange={(v) => setTarget(Number(v))}>
            {TARGETS.map((v) => (
              <option key={v} value={v}>
                {v.toFixed(2)}
              </option>
            ))}
          </LabelledSelect>
        )}
        <Check label={t("err.op.setPrev")} checked={ownPrevalence} onChange={(e) => setOwnPrevalence(e.target.checked)} />
        {ownPrevalence && (
          <label className="inline-flex items-center gap-2 text-ui">
            <span className="text-ink-2">{t("err.op.prevalence")}</span>
            <Input type="number" min={0.1} max={99.9} step={0.1} value={prevalencePct} onChange={(e) => setPrevalencePct(Number(e.target.value))} className="w-28" />
          </label>
        )}
        <LabelledSelect label={t("err.cv.ci")} value={boot} onChange={(v) => setBoot(Number(v))}>
          {BOOT_CHOICES.map((b) => (
            <option key={b} value={b}>
              {b === 0 ? t("err.cv.off") : t("err.cv.resamples", { n: fmtCount(b) })}
            </option>
          ))}
        </LabelledSelect>
      </div>
      <Result q={q} what={t("err.what.operating")}>
        {(r) => <Body r={r} prevalenceSet={prevalence != null} />}
      </Result>
      {q.data && !q.data.available && q.data.cutoffs.length > 0 && <Cutoffs r={q.data} />}
    </div>
  );
}

function Body({ r, prevalenceSet }: { r: OperatingResult; prevalenceSet: boolean }) {
  const t = useT();
  const { dark } = useTheme();
  const theme = themeFor(dark);
  const roc = useMemo(() => operatingRocOption(r.roc_x, r.roc_y, r.auc, r.point, r.threshold, theme), [r, theme]);
  const name = r.classes[r.cls] ?? "";
  const observed = r.prevalence_observed;
  const used = r.prevalence_used;
  return (
    <>
      <ScopeNote>{r.note}</ScopeNote>
      <section className="flex flex-col gap-3">
        <h3 className="m-0 text-base font-semibold">
          {t("err.op.at", { name, t: r.threshold?.toFixed(3) ?? "" })}
        </h3>
        <KpiStrip
          label={t("err.op.point", { name })}
          items={Object.keys(POINT_LABELS).map((k) => {
            const v = r.metrics[k];
            return { label: t(POINT_LABELS[k] ?? "err.col.f1"), value: f3(v?.estimate), note: v?.lo != null && v.hi != null ? `[${f3(v.lo)}, ${f3(v.hi)}]` : undefined };
          })}
        />
        <ScopeNote>
          {t("err.op.prev", { p: observed != null ? `${(observed * 100).toFixed(1)}%` : "-", n: fmtCount(r.n), used: prevalenceSet && used != null ? t("err.op.prevSet", { p: `${(used * 100).toFixed(1)}%` }) : t("err.op.prevThat") })}
          {r.interval_note ? ` ${r.interval_note}` : ""}
          {r.interval_note && (r.criterion === "sensitivity" || r.criterion === "youden") ? ` ${t("err.op.chosenOnSame")}` : ""}
        </ScopeNote>
        {r.threshold_note && <ScopeNote>{r.threshold_note}</ScopeNote>}
        {r.threshold_warning && <p className="m-0 text-ui text-critical">{r.threshold_warning}</p>}
      </section>
      <div className="grid grid-cols-[minmax(0,1fr)] gap-4 lg:grid-cols-2">
        <Plate className="flex flex-col gap-3">
          <h3 className="m-0 text-base font-semibold">{t("err.op.called")}</h3>
          <ValueTable data={twoByTwo(r.counts)} caption={t("err.op.calledCaption")} />
          <dl className="m-0 grid gap-x-4 gap-y-1.5 text-ui sm:grid-cols-[auto_1fr]">
            {Object.keys(POINT_LABELS).map((k) => (
              <div key={k} className="contents">
                <dt className="font-medium">{t(POINT_LABELS[k] ?? "err.col.f1")}</dt>
                <dd className="m-0 text-ink-2">{t(POINT_HELP[k] ?? "err.help.f1")}</dd>
              </div>
            ))}
          </dl>
        </Plate>
        <ChartCard title={t("err.op.roc", { name })} note={t("err.op.rocNote")} option={roc} label={t("err.op.rocLabel", { name })} height={360} table={operatingTable(r)} />
      </div>
      <HowToRead>
        {t("err.op.howRead")}
      </HowToRead>
      {r.cutoffs.length > 0 && <Cutoffs r={r} />}
    </>
  );
}

function Cutoffs({ r }: { r: OperatingResult }) {
  const t = useT();
  return (
    <section className="flex flex-col gap-3">
      <div>
        <h3 className="m-0 text-base font-semibold">{t("err.op.cutoffs")}</h3>
        <p className="m-0 max-w-3xl text-ui text-ink-2">
          {t("err.op.cutoffsNote")}
        </p>
      </div>
      <TableDetails title={t("err.op.cutoffsTable")} data={cutoffTable(r)} open />
    </section>
  );
}
