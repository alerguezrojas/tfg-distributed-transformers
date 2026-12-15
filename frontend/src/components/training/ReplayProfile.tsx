import { useQuery } from "@tanstack/react-query";
import { useCallback, useMemo, useRef, useState } from "react";
import { useT } from "../../i18n";
import { api } from "../../lib/api";
import { fmtValue } from "../../lib/charts";
import { useLiveMs } from "../../lib/live";
import { blend, limits, linePath, profileOf, storedIndex, type Profile, type ReplayClock } from "../../lib/replay";
import { useEpochIndex, useFrame } from "../../lib/replayHooks";
import { Section, Select } from "../ui/primitives";

const W = 1000;
const H = 240;
/** How much of its input each block rewrites: the statistic that says most by itself. */
const FIRST_CHOICE = "rel_update";

/** The network from its first block to its last at each epoch: one line that changes shape, over
 * the trace of the epochs before it. Nothing without the statistics per layer. */
export function ReplayProfile({ runId, clock, epochs }: { runId: string; clock: ReplayClock; epochs: number[] }) {
  const t = useT();
  const q = useQuery({ queryKey: ["layer-study", runId], queryFn: () => api.layerStudy(runId), refetchInterval: useLiveMs(runId) });
  const maps = useMemo(
    () => (q.data?.maps ?? []).map((m) => ({ map: m, profile: profileOf(m) })).filter((x): x is { map: typeof x.map; profile: Profile } => x.profile !== null),
    [q.data],
  );
  const [key, setKey] = useState(FIRST_CHOICE);
  const cur = maps.find((m) => m.map.key === key) ?? maps[0];
  if (!cur) return null;
  return (
    <Section
      title={t("replay.profile")}
      description={t("replay.profileDesc")}
      actions={
        <label className="flex flex-col gap-1 text-ui text-ink-2">
          {t("replay.statistic")}
          <Select value={cur.map.key} onChange={(e) => setKey(e.target.value)} className="max-w-52">
            {maps.map((m) => <option key={m.map.key} value={m.map.key}>{m.map.label}</option>)}
          </Select>
        </label>
      }
    >
      <Figure key={cur.map.key} profile={cur.profile} label={cur.map.label} clock={clock} epochs={epochs} />
      <p className="m-0 max-w-prose text-ui text-ink-2">{cur.map.how_to_read}</p>
    </Section>
  );
}

function Figure({ profile, label, clock, epochs }: { profile: Profile; label: string; clock: ReplayClock; epochs: number[] }) {
  const t = useT();
  const line = useRef<SVGPathElement>(null);
  const range = useMemo(() => limits(profile.rows), [profile]);
  const now = storedIndex(profile.epochs, epochs[useEpochIndex(clock)] ?? 0);
  const draw = useCallback(() => {
    if (!line.current || !range) return;
    const i = Math.floor(clock.pos);
    const a = storedIndex(profile.epochs, epochs[i] ?? 0);
    const b = storedIndex(profile.epochs, epochs[Math.min(i + 1, epochs.length - 1)] ?? 0);
    const row = profile.rows[a];
    line.current.setAttribute("d", row ? linePath(blend(row, b > a ? profile.rows[b] : undefined, clock.pos - i), range, W, H) : "");
  }, [clock, epochs, profile, range]);
  useFrame(clock, draw);
  if (!range) return null;

  const { names } = profile;
  const last = names.length - 1;
  const step = Math.max(1, Math.ceil(names.length / 14));
  const back = (v: number) => fmtValue(profile.log ? 10 ** v : v);
  const first = profile.raw[now]?.[0];
  const final = profile.raw[now]?.[last];
  return (
    <figure className="m-0 min-w-0">
      <div className="grid grid-cols-[3.75rem_minmax(0,1fr)] gap-x-2">
        <div aria-hidden className="flex flex-col justify-between text-right text-xs text-ink-2" style={{ height: H }}>
          <span>{back(range[1])}</span>
          <span>{back(range[0])}</span>
        </div>
        <div
          role="img"
          aria-label={t("replay.profileLabel", { label, epoch: profile.epochs[now] ?? "-", first: first == null ? "-" : fmtValue(first), last: final == null ? "-" : fmtValue(final) })}
          className="relative border-y border-t-rule border-b-ink"
          style={{ height: H }}
        >
          <svg aria-hidden viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className="absolute inset-0 size-full overflow-visible" fill="none">
            {profile.rows.slice(0, Math.max(0, now)).map((row, i) => (
              <path key={i} d={linePath(row, range, W, H)} stroke="var(--ink-2)" strokeWidth={1} opacity={0.22} vectorEffect="non-scaling-stroke" />
            ))}
            <path ref={line} stroke="var(--accent)" strokeWidth={2.5} strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
          </svg>
        </div>
        <span />
        <div aria-hidden className="relative mt-1 h-5 text-xs text-ink-2">
          {names.map((n, i) =>
            i % step === 0 || i === last ? (
              <span key={n} className="absolute" style={{ left: `${(i / last) * 100}%`, transform: i === 0 ? undefined : `translateX(${i === last ? "-100%" : "-50%"})` }}>
                {n}
              </span>
            ) : null,
          )}
        </div>
      </div>
      <figcaption className="mt-1 pl-[4.25rem] text-ui text-ink-2">
        {t(profile.log ? "replay.profileCapLog" : "replay.profileCap")}
      </figcaption>
    </figure>
  );
}
