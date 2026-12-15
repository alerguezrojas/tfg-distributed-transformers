import { useState } from "react";
import { useT } from "../../i18n";
import type { ReplaySamples } from "../../lib/api";
import { classTag } from "../../lib/cases";
import { sampleImageUrl } from "../../lib/errorsApi";
import { changesOf, storedIndex, type ReplayClock } from "../../lib/replay";
import { useEpochIndex } from "../../lib/replayHooks";
import { cn } from "../../lib/utils";
import { Button } from "../ui/primitives";

/** One sample through the run: its picture, the probability the model gave to its true class at
 * every epoch and what it answered. ``order`` is the list the two buttons move along. */
export function ReplaySample({
  runId, clock, samples, epochs, pos, order, onPick,
}: { runId: string; clock: ReplayClock; samples: ReplaySamples; epochs: number[]; pos: number; order: number[]; onPick: (i: number) => void }) {
  const t = useT();
  const { classes, labels, preds, true_prob: probs } = samples;
  const now = storedIndex(samples.epochs, epochs[useEpochIndex(clock)] ?? 0);
  const label = labels[pos] ?? 0;
  const answer = preds[now]?.[pos];
  const changes = changesOf(preds, pos);
  const at = order.indexOf(pos);
  const name = (c: number) => classes[c] ?? String(c);
  const step = (by: number) => onPick(order[(at + by + order.length) % order.length] ?? pos);
  return (
    <div className="flex min-w-0 flex-col gap-3 border-t border-ink pt-3">
      <div className="flex gap-3">
        <Thumb key={pos} src={sampleImageUrl(runId, pos, "tissue", null)} alt={t("replay.sampleAlt", { n: pos + 1, label: name(label) })} />
        <div className="min-w-0 text-ui">
          <p className="m-0 font-semibold">{t("replay.sampleN", { n: pos + 1 })}</p>
          <p className="m-0 text-ink-2">{t("replay.sampleTruth", { label: name(label) })}</p>
          {answer !== undefined && (
            <p className={cn("m-0", answer === label ? "text-accent" : "text-serious")}>
              {t(answer === label ? "replay.sampleRight" : "replay.sampleWrong", { label: name(answer) })}
            </p>
          )}
          <p className="m-0 text-ink-2">{t(changes === 1 ? "replay.changes1" : "replay.changes", { n: changes })}</p>
        </div>
      </div>
      <div>
        <p className="m-0 mb-1.5 text-ui text-ink-2">{t("replay.trueProb", { label: name(label) })}</p>
        <ol className="m-0 flex h-28 list-none items-stretch gap-px border-b border-ink p-0">
          {samples.epochs.map((e, k) => {
            const p = probs[k]?.[pos] ?? 0;
            const ok = preds[k]?.[pos] === label;
            return (
              <li key={e} className="min-w-0 flex-1">
                <button
                  type="button"
                  aria-label={t("replay.barLabel", { epoch: e, pct: p, pred: name(preds[k]?.[pos] ?? 0) })}
                  title={t("replay.barLabel", { epoch: e, pct: p, pred: name(preds[k]?.[pos] ?? 0) })}
                  onClick={() => {
                    const i = epochs.indexOf(e);
                    if (i < 0) return; // stored, but not in the curves yet (a live run)
                    clock.pause();
                    clock.seek(i);
                  }}
                  className={cn("flex size-full cursor-pointer flex-col justify-end p-0 hover:bg-surface-2", k > now && "opacity-30", k === now && "bg-surface-2")}
                >
                  <span className={cn("block w-full", ok ? "bg-accent" : "bg-serious")} style={{ height: `${Math.max(p, 1)}%` }} />
                </button>
              </li>
            );
          })}
        </ol>
        {samples.epochs.length <= 20 && (
          <div aria-hidden className="mt-1 flex gap-px text-center text-xs">
            {samples.epochs.map((e, k) => (
              <span key={e} className={cn("min-w-0 flex-1 truncate", k === now ? "font-semibold text-ink" : "text-ink-2")}>
                {classTag(classes, preds[k]?.[pos] ?? 0)}
              </span>
            ))}
          </div>
        )}
        <p className="m-0 mt-1.5 text-xs text-ink-2">{t(samples.epochs.length <= 20 ? "replay.barsNote" : "replay.barsNoteShort")}</p>
      </div>
      <div className="flex gap-2">
        <Button onClick={() => step(-1)}>{t("replay.prev")}</Button>
        <Button onClick={() => step(1)}>{t("replay.next")}</Button>
      </div>
      <p className="m-0 text-xs text-ink-2">{t("replay.order")}</p>
    </div>
  );
}

function Thumb({ src, alt }: { src: string; alt: string }) {
  const [broken, setBroken] = useState(false);
  if (broken) return null;
  return <img src={src} alt={alt} onError={() => setBroken(true)} className="size-24 shrink-0 rounded-image bg-surface-2 object-cover" />;
}
