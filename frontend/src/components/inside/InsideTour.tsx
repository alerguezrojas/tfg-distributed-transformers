import { useQuery } from "@tanstack/react-query";
import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { useT } from "../../i18n";
import { api, caseImageUrl, type AttentionEntropy, type Case, type CaseSet, type LayerStudy, type RunAlerts } from "../../lib/api";
import { initialCase } from "../../lib/cases";
import { fmtValue } from "../../lib/charts";
import {
  alertsByEpoch, blockColors, blockMaps, blockNumber, epochIndex, extremes, largestExcursion, narrowHeads, ratioText,
  stagesOf, type BlockSeries, type Stage,
} from "../../lib/insideTour";
import { useLiveMs } from "../../lib/live";
import { cn } from "../../lib/utils";
import { Button } from "../ui/primitives";
import { NetworkFigure, type BlockPaint, type OutputBars } from "./NetworkFigure";
import { Slider } from "./common";

// The violet-on-dark ramp of the slab (lib/blocks.ts SLAB_RAMP), as hex stops.
export const SLAB_HEX = ["#241f3a", "#4c3fb0", "#b9b0f2", "#f2efff"];

type StepId = "input" | "scale" | "step" | "attention" | "gradcam" | "alerts";
const METRIC: Partial<Record<StepId, string>> = { scale: "act_rms", step: "step_norm", attention: "attn_entropy" };

interface Data {
  study: LayerStudy;
  stages: Stage[];
  series: Map<string, BlockSeries>;
  attention: AttentionEntropy | undefined;
  cases: CaseSet | undefined;
  alerts: RunAlerts | undefined;
}

/** "Inside the model" as a guided tour: the run's real network stays fixed on the left and each
 * step on the right lights the part it explains, with the figure the monitor measured there.
 * Steps without data in this run are left out. */
export function InsideTour({ runId, bestEpoch, onBench }: { runId: string; bestEpoch: number | null; onBench: () => void }) {
  const t = useT();
  const live = useLiveMs(runId);
  const study = useQuery({ queryKey: ["layer-study", runId], queryFn: () => api.layerStudy(runId), refetchInterval: live });
  const arch = useQuery({ queryKey: ["architecture", runId, {}], queryFn: () => api.architecture(runId, {}), retry: false });
  const attention = useQuery({ queryKey: ["attention", runId, null], queryFn: () => api.attention(runId, null), retry: false, refetchInterval: live });
  const cases = useQuery({ queryKey: ["cases", runId], queryFn: () => api.cases(runId), retry: false });
  const alerts = useQuery({ queryKey: ["alerts", runId], queryFn: () => api.alerts(runId), retry: false, refetchInterval: live });

  const data: Data | null = useMemo(() => {
    if (!study.data) return null;
    const series = new Map(blockMaps(study.data.maps).map((s) => [s.key, s]));
    return {
      study: study.data, stages: stagesOf(arch.data?.table ?? [], arch.data?.has_spec ?? false), series,
      attention: attention.data, cases: cases.data, alerts: alerts.data,
    };
  }, [study.data, arch.data, attention.data, cases.data, alerts.data]);

  if (study.isPending) return <p className="text-ink-2">{t("status.loading", { what: t("inside.study") })}</p>;
  if (!data || !data.series.size) return null;
  return <Tour data={data} runId={runId} bestEpoch={bestEpoch} onBench={onBench} />;
}

function Tour({ data, runId, bestEpoch, onBench }: { data: Data; runId: string; bestEpoch: number | null; onBench: () => void }) {
  const t = useT();
  const base = data.series.get("act_rms") ?? [...data.series.values()][0]!;
  const epochs = base.epochs;
  const [epoch, setEpoch] = useState(() => epochIndex(epochs, bestEpoch));
  const caseSet = data.cases?.available ? data.cases : undefined;
  const caseK = caseSet?.cases.length ? initialCase(caseSet.cases) : null;
  const theCase: Case | undefined = caseK == null ? undefined : caseSet?.cases[caseK];

  const steps = useMemo(() => {
    const out: StepId[] = ["input"];
    for (const id of ["scale", "step", "attention"] as const) if (data.series.has(METRIC[id]!)) out.push(id);
    if (theCase) out.push("gradcam");
    if (data.alerts) out.push("alerts");
    return out;
  }, [data, theCase]);
  const [active, setActive] = useState<StepId>(steps[0] ?? "input");
  const refs = useRef(new Map<StepId, HTMLElement>());

  // The step in the middle band of the viewport is the active one.
  useEffect(() => {
    if (typeof IntersectionObserver === "undefined") return;
    const io = new IntersectionObserver(
      (entries) => {
        for (const e of entries) if (e.isIntersecting) setActive((e.target as HTMLElement).dataset.step as StepId);
      },
      { rootMargin: "-45% 0px -45% 0px" },
    );
    for (const el of refs.current.values()) io.observe(el);
    return () => io.disconnect();
  }, [steps]);

  const preBlocks = new Set<string>();
  for (const s of data.stages) {
    if (s.blocks > 0) break;
    preBlocks.add(s.key);
  }
  const lastStages = data.stages.slice(data.stages.findIndex((s) => s.blocks > 0) + 1).map((s) => s.key);
  const lit: Record<StepId, Set<string>> = {
    input: new Set(["input", ...preBlocks]),
    scale: new Set(["blocks"]),
    step: new Set(["blocks"]),
    attention: new Set(["blocks"]),
    gradcam: new Set(["input", "output", ...lastStages]),
    alerts: new Set(),
  };
  const metric = METRIC[active];
  const s = metric ? data.series.get(metric) : undefined;
  const paint: BlockPaint | null = s
    ? { colors: blockColors(s, epoch, SLAB_HEX), values: s.rows.map((r) => r[epoch] ?? null), log: s.log }
    : null;
  const output: OutputBars | null = theCase && caseSet ? { classes: caseSet.classes, probs: theCase.probs, label: theCase.label, pred: theCase.pred } : null;
  const input = theCase && caseK != null ? <Thumb small src={caseImageUrl(runId, caseK, "tissue", null)} alt={t("tour.inputAlt")} /> : null;

  const slider = (
    <Slider
      label={t("chart.epoch")}
      max={epochs.length - 1}
      value={epoch}
      text={(i) => String(epochs[i] ?? "")}
      onCommit={setEpoch}
    />
  );

  return (
    <div className="grid gap-8 lg:grid-cols-[minmax(320px,400px)_minmax(0,1fr)] lg:gap-14">
      <div className="lg:sticky lg:top-[calc(var(--sticky-top)+var(--sticky-gap))] lg:self-start">
        <div className="rounded-slab bg-slab p-5 sm:p-6">
          <NetworkFigure
            stages={data.stages}
            blockNames={base.names}
            lit={lit[active]}
            paint={paint}
            input={input}
            output={active === "gradcam" ? output : null}
          />
          {s && (
            <p className="m-0 mt-3 text-xs text-slab-ink-2">
              {t("tour.paintNote", { label: s.label, epoch: epochs[epoch] ?? "" })}
            </p>
          )}
        </div>
      </div>
      <ol className="m-0 flex list-none flex-col p-0">
        {steps.map((id, i) => (
          <li
            key={id}
            data-step={id}
            ref={(el) => {
              if (el) refs.current.set(id, el);
              else refs.current.delete(id);
            }}
            className="flex min-h-[70vh] flex-col justify-center py-10 first:pt-0 last:min-h-[50vh]"
          >
            <p className="m-0 text-ui text-ink-2">{t("tour.stepOf", { n: i + 1, total: steps.length })}</p>
            <div className={cn("mt-2 max-w-xl motion-safe:transition-opacity motion-safe:duration-500", active === id ? "opacity-100" : "opacity-45")}>
              <StepBody id={id} data={data} epoch={epoch} slider={slider} runId={runId} caseK={caseK} theCase={theCase} onBench={onBench} />
            </div>
          </li>
        ))}
      </ol>
    </div>
  );
}

function Thumb({ src, alt, grid, small }: { src: string; alt: string; grid?: number; small?: boolean }) {
  return (
    <div className={cn("relative aspect-square w-full overflow-hidden bg-white/[0.04]", small ? "max-w-16 rounded-lg" : "max-w-40 rounded-image")}>
      <img src={src} alt={alt} className="block h-full w-full object-cover" loading="lazy" />
      {grid && (
        <span
          aria-hidden
          className="absolute inset-0"
          style={{
            backgroundImage:
              "linear-gradient(to right, rgba(255,255,255,0.45) 1px, transparent 1px), linear-gradient(to bottom, rgba(255,255,255,0.45) 1px, transparent 1px)",
            backgroundSize: `${100 / grid}% ${100 / grid}%`,
          }}
        />
      )}
    </div>
  );
}

function H({ children }: { children: ReactNode }) {
  return <h3 className="m-0 text-[clamp(24px,2.6vw,32px)] leading-[1.15] font-semibold tracking-[-0.02em]">{children}</h3>;
}

function Lead({ children }: { children: ReactNode }) {
  return <p className="m-0 mt-3 text-[17px] leading-7 text-ink-2">{children}</p>;
}

function Facts({ rows }: { rows: [string, ReactNode][] }) {
  return (
    <dl className="m-0 mt-5 grid grid-cols-[auto_1fr] gap-x-5 gap-y-1.5 text-ui">
      {rows.map(([k, v]) => (
        <div key={k} className="contents">
          <dt className="text-ink-2">{k}</dt>
          <dd className="m-0 tabular-nums">{v}</dd>
        </div>
      ))}
    </dl>
  );
}

function Reading({ children }: { children: ReactNode }) {
  return <p className="m-0 mt-4 border-l-2 border-accent pl-4 text-base leading-7">{children}</p>;
}

/** Square patch grid of a stage shaped "N × D" with N a perfect square (ViT patch embedding). */
function patchGrid(stages: Stage[]): number | null {
  const m = stages.find((s) => s.blocks === 0 && /^\d+ × \d+$/.test(s.shape))?.shape.match(/^(\d+) ×/);
  const n = m ? Number(m[1]) : 0;
  const side = Math.round(Math.sqrt(n));
  return side > 1 && side * side === n ? side : null;
}

interface BodyProps {
  id: StepId;
  data: Data;
  epoch: number;
  slider: ReactNode;
  runId: string;
  caseK: number | null;
  theCase: Case | undefined;
  onBench: () => void;
}

function StepBody(p: BodyProps) {
  switch (p.id) {
    case "input":
      return <InputStep {...p} />;
    case "scale":
    case "step":
      return <BlockStep {...p} />;
    case "attention":
      return <AttentionStep {...p} />;
    case "gradcam":
      return <CamStep {...p} />;
    case "alerts":
      return <AlertsStep {...p} />;
  }
}

function InputStep({ data, runId, caseK }: BodyProps) {
  const t = useT();
  const pre = data.stages.filter((_, i) => i < data.stages.findIndex((s) => s.blocks > 0));
  const grid = patchGrid(data.stages);
  const total = data.stages.reduce((n, s) => n + s.blocks, 0);
  return (
    <>
      <H>{t("tour.s.input.title")}</H>
      <Lead>{t(grid ? "tour.s.input.leadPatches" : "tour.s.input.lead", { n: grid ? grid * grid : 0, side: grid ?? 0 })}</Lead>
      {grid && caseK != null && (
        <div className="mt-5 flex items-end gap-4">
          <Thumb src={caseImageUrl(runId, caseK, "tissue", null)} alt={t("tour.inputAlt")} grid={grid} />
          <p className="m-0 max-w-56 text-ui text-ink-2">{t("tour.s.input.grid", { side: grid, n: grid * grid })}</p>
        </div>
      )}
      <Facts
        rows={[
          ...pre.map((s) => [s.name, `${s.shape}${s.params ? `, ${s.params} ${t("tour.params")}` : ""}`] as [string, string]),
          ...(total ? [[t("tour.blocks"), String(total)] as [string, string]] : []),
        ]}
      />
    </>
  );
}

function BlockStep({ id, data, epoch, slider }: BodyProps) {
  const t = useT();
  const s = data.series.get(METRIC[id]!)!;
  const e = s.epochs[epoch] ?? 0;
  const peak = largestExcursion(s, epoch);
  const ext = extremes(s, epoch);
  const llrd = data.study.llrd;
  return (
    <>
      <H>{t(id === "scale" ? "tour.s.scale.title" : "tour.s.step.title")}</H>
      <Lead>{t(id === "scale" ? "tour.s.scale.lead" : "tour.s.step.lead")}</Lead>
      <div className="mt-5 max-w-md">{slider}</div>
      {ext && (
        <Facts
          rows={[
            [t("tour.lowest"), t("tour.atBlock", { v: fmtValue(ext.low[1], 3), n: blockNumber(ext.low[0]) })],
            [t("tour.highest"), t("tour.atBlock", { v: fmtValue(ext.high[1], 3), n: blockNumber(ext.high[0]) })],
          ]}
        />
      )}
      {peak && id === "scale" && (
        <Reading>
          {t(peak.peakEpoch === peak.nowEpoch ? "tour.grew" : "tour.peaked", {
            n: blockNumber(peak.block), first: fmtValue(peak.first, 3), e0: peak.firstEpoch,
            peak: fmtValue(peak.peak, 3), ep: peak.peakEpoch, now: fmtValue(peak.now, 3), e: peak.nowEpoch,
            f: peak.factor != null ? ratioText(peak.factor, (v) => fmtValue(v, 2)) : `${peak.delta >= 0 ? "+" : ""}${fmtValue(peak.delta, 2)}`,
          })}
        </Reading>
      )}
      {id === "step" && llrd.applicable && llrd.sentence && <Reading>{llrd.sentence}</Reading>}
      {epoch === 0 && <p className="m-0 mt-3 text-ui text-ink-2">{t("tour.firstEpoch", { e })}</p>}
    </>
  );
}

function AttentionStep({ data, epoch, slider }: BodyProps) {
  const t = useT();
  const s = data.series.get("attn_entropy")!;
  const ext = extremes(s, epoch);
  const a = data.attention?.available ? data.attention : undefined;
  const sample = a && a.sample != null ? a.samples[a.sample] : undefined;
  // The block whose heads are narrowest at the sample the attention view drew.
  const rows = a?.z ?? [];
  let pick = -1;
  let best = Infinity;
  rows.forEach((row, b) => {
    const v = row.filter((x): x is number => x != null);
    const m = v.length ? v.reduce((x, y) => x + y, 0) / v.length : Infinity;
    if (m < best) {
      best = m;
      pick = b;
    }
  });
  const heads = pick >= 0 ? (rows[pick] ?? []) : [];
  const narrow = narrowHeads(heads);
  return (
    <>
      <H>{t("tour.s.attention.title")}</H>
      <Lead>{t("tour.s.attention.lead")}</Lead>
      <div className="mt-5 max-w-md">{slider}</div>
      {ext && (
        <Facts
          rows={[
            [t("tour.lowest"), t("tour.atBlock", { v: fmtValue(ext.low[1], 2), n: blockNumber(ext.low[0]) })],
            [t("tour.highest"), t("tour.atBlock", { v: fmtValue(ext.high[1], 2), n: blockNumber(ext.high[0]) })],
          ]}
        />
      )}
      {pick >= 0 && sample && (
        <figure className="m-0 mt-6">
          <figcaption className="text-ui text-ink-2">
            {t("tour.heads", { n: blockNumber(pick), heads: heads.length, epoch: sample.epoch, batch: sample.batch })}
          </figcaption>
          <div className="mt-2 flex flex-wrap gap-1">
            {heads.map((v, h) => (
              <span
                key={h}
                title={t("tour.headTip", { h, v: v == null ? "-" : fmtValue(v, 2) })}
                className={cn(
                  "flex h-10 w-10 items-end justify-center rounded-lg pb-1 text-[11px] tabular-nums",
                  v != null && v < 0.3 ? "bg-[#f0885a] text-[#1d1d1f]" : "bg-accent-soft text-ink",
                )}
                style={v != null && v >= 0.3 ? { opacity: 0.45 + 0.55 * v } : undefined}
              >
                {v == null ? "-" : fmtValue(v, 2)}
              </span>
            ))}
          </div>
          <Reading>
            {narrow.length
              ? t("tour.narrow", { k: narrow.length, heads: heads.length, n: blockNumber(pick) })
              : t("tour.noNarrow", { n: blockNumber(pick), v: fmtValue(best, 2) })}
          </Reading>
        </figure>
      )}
    </>
  );
}

function CamStep({ data, runId, caseK, theCase }: BodyProps) {
  const t = useT();
  const evo = useQuery({
    queryKey: ["cam-evolution", runId, caseK],
    queryFn: () => api.camEvolution(runId, caseK!),
    enabled: caseK != null,
    retry: false,
  });
  const set = data.cases!;
  if (!theCase || caseK == null) return null;
  const first = evo.data?.epochs[0]?.epoch ?? null;
  const at = set.epoch;
  const pct = Math.round((theCase.probs[theCase.pred] ?? 0) * 100);
  const name = (i: number) => set.classes[i] ?? String(i);
  return (
    <>
      <H>{t("tour.s.gradcam.title")}</H>
      <Lead>{t("tour.s.gradcam.lead")}</Lead>
      <div className="mt-5 grid max-w-lg grid-cols-3 gap-3">
        <Shot src={caseImageUrl(runId, caseK, "tissue", null)} label={t("tour.tissue")} />
        {first != null && first !== at && <Shot src={caseImageUrl(runId, caseK, "cam", first)} label={t("tour.camAt", { e: first })} />}
        {theCase.has_cam && <Shot src={caseImageUrl(runId, caseK, "cam", at ?? null)} label={t("tour.camAt", { e: at ?? "" })} />}
      </div>
      <Facts
        rows={[
          [t("tour.sample"), [theCase.sample_id?.slice(0, 8), theCase.provider, theCase.detail].filter(Boolean).join(", ") || `#${caseK}`],
          [t("tour.truthLong"), name(theCase.label)],
          [t("tour.model", { e: at ?? "" }), `${name(theCase.pred)}, ${pct} %`],
        ]}
      />
      <Reading>{t(theCase.pred === theCase.label ? "tour.camRight" : "tour.camWrong")}</Reading>
    </>
  );
}

function Shot({ src, label }: { src: string; label: string }) {
  return (
    <figure className="m-0">
      <img src={src} alt={label} loading="lazy" className="block aspect-square w-full rounded-image object-cover" />
      <figcaption className="mt-1.5 text-xs text-ink-2">{label}</figcaption>
    </figure>
  );
}

function AlertsStep({ data, onBench }: BodyProps) {
  const t = useT();
  const a = data.alerts!;
  const epochs = [...data.series.values()][0]?.epochs ?? [];
  const by = alertsByEpoch(a.alerts, epochs);
  const top = Math.max(1, ...by.map((r) => r.warning + r.critical));
  return (
    <>
      <H>{t("tour.s.alerts.title")}</H>
      <Lead>
        {a.n_critical + a.n_warning === 0
          ? t("tour.s.alerts.none")
          : t("tour.s.alerts.lead", { w: a.n_warning, c: a.n_critical })}
      </Lead>
      {by.length > 0 && (
        <figure className="m-0 mt-5">
          <div className="flex h-20 items-end gap-1" role="img" aria-label={t("tour.alertsAria")}>
            {by.map((r) => (
              <span key={r.epoch} className="flex h-full min-w-0 flex-1 flex-col justify-end" title={t("tour.alertsTip", { e: r.epoch, w: r.warning, c: r.critical })}>
                {r.critical > 0 && <span className="block rounded-t bg-critical" style={{ height: `${(r.critical / top) * 100}%` }} />}
                <span className={cn("block bg-warning", r.critical ? "" : "rounded-t")} style={{ height: `${(r.warning / top) * 100}%`, minHeight: r.warning ? 2 : 0 }} />
              </span>
            ))}
          </div>
          <div className="mt-1 flex gap-1 text-[11px] text-ink-2">
            {by.map((r, i) => (
              <span key={r.epoch} className="min-w-0 flex-1 text-center tabular-nums">
                {i % Math.max(1, Math.ceil(by.length / 15)) === 0 ? r.epoch : ""}
              </span>
            ))}
          </div>
          <figcaption className="mt-1 text-xs text-ink-2">{t("tour.alertsCaption")}</figcaption>
        </figure>
      )}
      {a.summary.length > 0 && (
        <ul className="m-0 mt-5 flex list-disc flex-col gap-2 pl-5 text-base leading-7">
          {a.summary.map((line) => (
            <li key={line}>{line}</li>
          ))}
        </ul>
      )}
      <div className="mt-8">
        <Button onClick={onBench}>{t("tour.toBench")}</Button>
      </div>
    </>
  );
}
