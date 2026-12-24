import { useQuery } from "@tanstack/react-query";
import { useMemo } from "react";
import { useT } from "../../i18n";
import { api, caseImageUrl, type ReplaySamples } from "../../lib/api";
import { useLiveMs } from "../../lib/live";
import { byChanges, olderEpoch, storedIndex, type ReplayClock } from "../../lib/replay";
import { useEpochIndex } from "../../lib/replayHooks";
import { cn } from "../../lib/utils";
import { Section } from "../ui/primitives";

const SHOWN = 4;

/** Where the model looked at each epoch: the Grad-CAM map of the panel cases whose answer changed
 * the most. Nothing without stored maps. */
export function ReplayCams({ runId, clock, samples, epochs }: { runId: string; clock: ReplayClock; samples: ReplaySamples; epochs: number[] }) {
  const t = useT();
  const q = useQuery({ queryKey: ["cases", runId], queryFn: () => api.cases(runId), refetchInterval: useLiveMs(runId) });
  const epoch = epochs[useEpochIndex(clock)];
  const now = storedIndex(samples.epochs, epoch ?? 0);
  const older = olderEpoch(samples.epochs, epoch);
  const withCam = useMemo(() => new Set((q.data?.cases ?? []).filter((c) => c.has_cam).map((c) => c.index)), [q.data]);
  const shown = useMemo(
    () =>
      byChanges(samples.preds, samples.panel)
        .map((pos) => ({ pos, k: samples.panel.indexOf(pos) }))
        .filter((c) => withCam.has(c.k))
        .slice(0, SHOWN),
    [samples, withCam],
  );
  if (shown.length === 0) return null;
  const name = (c: number) => samples.classes[c] ?? String(c);
  return (
    <Section title={t("replay.cams")} description={`${t("replay.camsDesc", { n: samples.panel.length })} ${t("cam.caveat")}`}>
      {older !== null && <p className="m-0 text-ui text-ink-2">{t("replay.older", { epoch: older })}</p>}
      <ul className="m-0 grid list-none grid-cols-2 gap-x-4 gap-y-5 p-0 xl:grid-cols-4">
        {shown.map(({ pos, k }) => {
          const label = samples.labels[pos] ?? 0;
          const answer = samples.preds[now]?.[pos];
          return (
            <li key={k} className="min-w-0">
              <div
                role="img"
                aria-label={t("replay.camAlt", { label: name(label), epoch: samples.epochs[now] ?? "-" })}
                className="relative aspect-square overflow-hidden rounded-image bg-surface-2"
              >
                {/* The maps around the current epoch stay loaded, so each one is there on time. */}
                {samples.epochs.map((e, i) =>
                  i >= now - 1 && i <= now + 3 ? (
                    <img
                      key={e}
                      src={caseImageUrl(runId, k, "cam", e)}
                      alt=""
                      className={cn(
                        "absolute inset-0 size-full object-cover transition-opacity duration-300 motion-reduce:transition-none",
                        i <= now ? "opacity-100" : "opacity-0",
                      )}
                    />
                  ) : null,
                )}
              </div>
              <p className="m-0 mt-2 text-ui font-semibold">{name(label)}</p>
              {answer !== undefined && (
                <p className={cn("m-0 text-ui", answer === label ? "text-accent" : "text-serious")}>
                  {t(answer === label ? "replay.sampleRight" : "replay.sampleWrong", { label: name(answer) })}
                </p>
              )}
              <p className="m-0 text-ui text-ink-2">{t("replay.camProb", { pct: samples.true_prob[now]?.[pos] ?? 0 })}</p>
            </li>
          );
        })}
      </ul>
    </Section>
  );
}
