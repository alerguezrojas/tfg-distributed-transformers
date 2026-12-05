import { Link } from "react-router-dom";
import type { PredictionView, RunRow } from "../../lib/api";
import { fmtGb, fmtSpan, fmtWh, leadSentence, runLabel, trustLine } from "../../lib/predictor";
import { modelName } from "../../lib/names";
import { KpiStrip, type Kpi } from "../overview/KpiStrip";
import { NoteList } from "../ui/primitives";

export function answerKpis(v: PredictionView): Kpi[] {
  const { answer: a, params: p } = v;
  const distributed = p.n_gpus > 1;
  return [
    { label: "Epoch time", value: fmtSpan(a.epoch_s), note: `training ${fmtSpan(a.train_epoch_s)}, validation ${fmtSpan(a.eval_epoch_s)}` },
    {
      label: `${a.epochs} epochs`,
      value: fmtSpan(a.total_s),
      note: distributed ? `${a.bottleneck}-bound, ${a.speedup.toFixed(2)}x faster than one GPU` : `${a.bottleneck}-bound`,
    },
    {
      label: "Memory per GPU",
      value: fmtGb(a.vram_gb),
      note: a.fits ? `fits in ${a.gpu_vram_gb?.toFixed(0)} GB` : `does not fit in ${a.gpu_vram_gb?.toFixed(0)} GB, largest batch ${a.recommended_batch}`,
    },
    { label: "Energy", value: fmtWh(a.energy_total_wh), note: `${fmtWh(a.energy_epoch_wh)} per epoch, all GPUs` },
  ];
}

/** The answer for the configuration: one sentence, the four figures, how far to trust it and, when
 * real runs have this very configuration, the way to them. */
export function Answer({ view, runs }: { view: PredictionView; runs: RunRow[] }) {
  const { answer: a } = view;
  const label = modelName(view.params.model);
  return (
    <div className="flex flex-col gap-5">
      <p className="m-0 max-w-[880px] text-[clamp(20px,2.4vw,26px)] leading-[1.4] tracking-[-0.01em]">{leadSentence(view, label)}</p>
      <KpiStrip items={answerKpis(view)} label="Prediction for this configuration" />
      {!a.fits && (
        <NoteList items={[{ level: "warn", text: `It would run out of memory: ${fmtGb(a.vram_gb)} per GPU is more than the ${a.gpu_vram_gb?.toFixed(0)} GB the card has. Batch ${a.recommended_batch} is the largest that fits.` }]} />
      )}
      <div className="flex flex-col gap-1 text-ui text-ink-2">
        <p className="m-0">{trustLine(view.trust)}</p>
        <p className="m-0">An epoch is training plus validation; the monitor and the inspection of a run are not part of it.</p>
        {runs.length > 0 && <RealRuns runs={runs} />}
      </div>
    </div>
  );
}

/** The runs of logs/ that have this configuration. */
function RealRuns({ runs }: { runs: RunRow[] }) {
  const shown = runs.slice(0, 3);
  return (
    <p className="m-0">
      {runs.length === 1 ? "A real run has this configuration: " : `${runs.length} real runs have this configuration: `}
      {shown.map((r, i) => (
        <span key={r.id}>
          {i > 0 && ", "}
          <Link to={`/runs/${encodeURIComponent(r.id)}`} className="text-accent">
            {runLabel(r)}
          </Link>
        </span>
      ))}
      {runs.length > shown.length && `, and ${runs.length - shown.length} more`}.
    </p>
  );
}
