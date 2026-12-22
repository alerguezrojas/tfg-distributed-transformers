import { useQuery } from "@tanstack/react-query";
import { Pause, Play } from "lucide-react";
import { useMemo, useState } from "react";
import { useT } from "../../i18n";
import { api, type ReplaySamples, type RunDetail } from "../../lib/api";
import { useLiveMs } from "../../lib/live";
import { SPEEDS, byChanges, epochSentence, fmtTrained, olderEpoch, type ReplayClock, type Speed } from "../../lib/replay";
import { useEpochIndex, usePlaying, useReplayClock, useSpeed } from "../../lib/replayHooks";
import { Notice } from "../inside/common";
import { Button, Section, Segmented } from "../ui/primitives";
import { ReplayCams } from "./ReplayCams";
import { ReplayCurves } from "./ReplayCurves";
import { ReplayMatrix } from "./ReplayMatrix";
import { ReplayProfile } from "./ReplayProfile";
import { ReplaySample } from "./ReplaySample";

/** The training played back in a few seconds: one clock moves the curves, the monitored samples
 * from answer to answer, the maps of where the model looked and the profile by depth. What the run
 * did not record is left out, with the reason when it is the samples. */
export function ReplayView({ detail }: { detail: RunDetail }) {
  const id = detail.run.id;
  const live = useLiveMs(id);
  const q = useQuery({ queryKey: ["replay", id], queryFn: () => api.replay(id), refetchInterval: live });
  const epochs = useMemo(() => detail.curves.map((c) => c.epoch), [detail.curves]);
  const clock = useReplayClock(epochs.length);
  const samples = q.data?.samples;
  const elapsed = useMemo(() => {
    const at = new Map((q.data?.epochs ?? []).map((e, i) => [e, q.data?.elapsed_s[i] ?? null] as const));
    return epochs.map((e) => at.get(e) ?? null);
  }, [q.data, epochs]);

  return (
    <div className="flex flex-col gap-4">
      <div className="plate pt-0">
        <Transport clock={clock} epochs={epochs} elapsed={elapsed} />
        <Happened detail={detail} clock={clock} samples={samples} />
        <ReplayCurves detail={detail} clock={clock} />
      </div>
      {samples && !samples.available && <Notice>{samples.reason}</Notice>}
      {samples?.available && (
        <>
          <Samples key={id} runId={id} clock={clock} samples={samples} epochs={epochs} />
          <ReplayCams runId={id} clock={clock} samples={samples} epochs={epochs} />
        </>
      )}
      {detail.has_layers && <ReplayProfile runId={id} clock={clock} epochs={epochs} />}
    </div>
  );
}

/** Play, the epoch, the slider and the speed. It stays in sight while the figures below move. */
function Transport({ clock, epochs, elapsed }: { clock: ReplayClock; epochs: number[]; elapsed: (number | null)[] }) {
  const t = useT();
  const index = useEpochIndex(clock);
  const playing = usePlaying(clock);
  const speed = useSpeed(clock);
  const last = epochs.length - 1;
  const now = fmtTrained(elapsed[index]);
  const total = fmtTrained(elapsed[last]);
  const text = t("replay.epochOf", { epoch: epochs[index] ?? "-", total: epochs[last] ?? "-" });
  return (
    <div className="sticky top-[var(--sticky-top)] z-10 -mx-4 flex flex-wrap items-center gap-x-5 gap-y-2 rounded-t-surface border-b border-rule-soft bg-surface px-4 py-2.5">
      <Button primary onClick={() => (playing ? clock.pause() : clock.play())} className="w-28 justify-center">
        {playing ? <Pause aria-hidden size={14} /> : <Play aria-hidden size={14} />}
        {t(playing ? "xray.pause" : "xray.play")}
      </Button>
      <span className="w-32 text-base font-semibold">{text}</span>
      <input
        type="range"
        min={0}
        max={last}
        step={1}
        value={index}
        aria-label={t("chart.epoch")}
        aria-valuetext={text}
        onChange={(e) => {
          clock.pause();
          clock.seek(Number(e.target.value));
        }}
        className="min-w-40 flex-1 accent-ink"
      />
      {now && total && <span className="w-44 text-ui text-ink-2">{t("replay.trained", { now, total })}</span>}
      <Segmented
        label={t("replay.speed")}
        options={SPEEDS.map((s) => ({ value: String(s), label: `${s}x` }))}
        value={String(speed)}
        onChange={(v) => clock.setSpeed(Number(v) as Speed)}
      />
    </div>
  );
}

/** What changed at the epoch, in words. Announced only when someone moves there, not while it plays. */
function Happened({ detail, clock, samples }: { detail: RunDetail; clock: ReplayClock; samples: ReplaySamples | undefined }) {
  const index = useEpochIndex(clock);
  const playing = usePlaying(clock);
  return (
    <p aria-live={playing ? "off" : "polite"} className="m-0 min-h-[4.5rem] max-w-prose py-3 text-base sm:min-h-[3.5rem]">
      {epochSentence(detail, index, samples)}
    </p>
  );
}

function Samples({ runId, clock, samples, epochs }: { runId: string; clock: ReplayClock; samples: ReplaySamples; epochs: number[] }) {
  const t = useT();
  const order = useMemo(() => byChanges(samples.preds), [samples]);
  const [picked, setPicked] = useState<number | null>(null);
  const pos = picked ?? order[0] ?? 0;
  const older = olderEpoch(samples.epochs, epochs[useEpochIndex(clock)]);
  return (
    <Section title={t("replay.samples")} description={t("replay.samplesDesc", { n: samples.labels.length })}>
      {older !== null && <p className="m-0 text-ui text-ink-2">{t("replay.older", { epoch: older })}</p>}
      <div className="grid gap-x-8 gap-y-6 xl:grid-cols-[minmax(0,1fr)_17rem]">
        <ReplayMatrix clock={clock} samples={samples} epochs={epochs} picked={pos} onPick={setPicked} />
        <ReplaySample runId={runId} clock={clock} samples={samples} epochs={epochs} pos={pos} order={order} onPick={setPicked} />
      </div>
    </Section>
  );
}
