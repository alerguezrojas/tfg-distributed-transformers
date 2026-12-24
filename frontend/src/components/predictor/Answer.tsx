import { Link } from "react-router-dom";
import { t as tr, useT } from "../../i18n";
import type { PredictionView, RunRow } from "../../lib/api";
import { boundText, fmtGb, fmtSpan, fmtWh, leadSentence, runLabel, trustLine } from "../../lib/predictor";
import { modelName } from "../../lib/names";
import { KpiStrip, type Kpi } from "../overview/KpiStrip";
import { NoteList } from "../ui/primitives";

export function answerKpis(v: PredictionView): Kpi[] {
  const { answer: a, params: p } = v;
  const distributed = p.n_gpus > 1;
  return [
    { label: tr("pred.kpi.epoch"), value: fmtSpan(a.epoch_s), note: tr("pred.kpi.epochNote", { train: fmtSpan(a.train_epoch_s), eval: fmtSpan(a.eval_epoch_s) }) },
    {
      label: tr("pred.kpi.epochs", { n: a.epochs }),
      value: fmtSpan(a.total_s),
      note: distributed ? tr("pred.kpi.faster", { bound: boundText(a.bottleneck), speedup: a.speedup.toFixed(2) }) : boundText(a.bottleneck),
    },
    {
      label: tr("pred.kpi.memory"),
      value: fmtGb(a.vram_gb),
      note: a.fits ? tr("pred.kpi.fits", { gb: a.gpu_vram_gb?.toFixed(0) }) : tr("pred.kpi.noFit", { gb: a.gpu_vram_gb?.toFixed(0), batch: a.recommended_batch }),
    },
    { label: tr("pred.kpi.energy"), value: fmtWh(a.energy_total_wh), note: tr("pred.kpi.energyNote", { wh: fmtWh(a.energy_epoch_wh) }) },
  ];
}

/** The answer for the configuration: one sentence, the four figures, how far to trust it and, when
 * real runs have this very configuration, the way to them. */
export function Answer({ view, runs }: { view: PredictionView; runs: RunRow[] }) {
  const t = useT();
  const { answer: a } = view;
  const label = modelName(view.params.model);
  return (
    <div className="flex flex-col gap-3">
      <p className="m-0 max-w-[880px] text-base font-medium">{leadSentence(view, label)}</p>
      <KpiStrip items={answerKpis(view)} label={t("pred.answer.label")} />
      {!a.fits && (
        <NoteList items={[{ level: "warn", text: t("pred.answer.oom", { vram: fmtGb(a.vram_gb), gb: a.gpu_vram_gb?.toFixed(0), batch: a.recommended_batch }) }]} />
      )}
      {a.warning && <NoteList items={[{ level: "warn", text: a.warning }]} />}
      <div className="flex flex-col gap-1 text-ui text-ink-2">
        {!a.warning && <RangeLine range={a.range} />}
        <p className="m-0">{trustLine(view.trust)} {t("pred.answer.epochDef")}</p>
        {runs.length > 0 && <RealRuns runs={runs} />}
      </div>
    </div>
  );
}

/** Where the time will probably fall, or that the runs do not back a range. */
function RangeLine({ range: r }: { range: PredictionView["answer"]["range"] }) {
  const t = useT();
  if (!r) return <p className="m-0">{t("pred.range.none")}</p>;
  const tenths = (share: number) => Math.round(share * 10);
  return (
    <>
      <p className="tnum m-0 text-ink">
        {t("pred.range.line", { low: fmtSpan(r.epoch_low_s), high: fmtSpan(r.epoch_high_s), totalLow: fmtSpan(r.total_low_s), totalHigh: fmtSpan(r.total_high_s) })}
      </p>
      <p className="m-0">{t("pred.range.record", { setups: r.setups, n: tenths(r.coverage), pct: Math.round(r.new_dataset_coverage * 100) })}</p>
    </>
  );
}

/** The runs of logs/ that have this configuration. */
function RealRuns({ runs }: { runs: RunRow[] }) {
  const t = useT();
  const shown = runs.slice(0, 3);
  return (
    <p className="m-0">
      {runs.length === 1 ? t("pred.answer.realOne") : t("pred.answer.realMany", { n: runs.length })}{" "}
      {shown.map((r, i) => (
        <span key={r.id}>
          {i > 0 && ", "}
          <Link to={`/runs/${encodeURIComponent(r.id)}`} className="text-accent">
            {runLabel(r)}
          </Link>
        </span>
      ))}
      {runs.length > shown.length && t("pred.answer.more", { n: runs.length - shown.length })}.
    </p>
  );
}
