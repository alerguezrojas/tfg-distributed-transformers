import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { ChevronDown, ChevronRight, X } from "lucide-react";
import { useMemo, useState } from "react";
import { useT } from "../../i18n";
import { api, type XrayIndex, type XrayModule, type XrayStep } from "../../lib/api";
import { cn } from "../../lib/utils";
import { heatBackground, heatInk } from "../../lib/heat";
import {
  barWidth, binEdges, byTime, fmtMs, fmtShare, fmtStat, groupByBlock, matrixScale, matrixUnit, maxForward, MODULE_METRICS, moduleMatrix,
  moduleValue, outsideShare, partTotals, pickEpoch, shortName, stepParts, type ModuleMetric, type ModuleOrder, type StepPartKind,
} from "../../lib/xray";
import { Select, Segmented } from "../ui/primitives";
import { Notice, queryStatus } from "./common";
import { BigHistogram, MiniHistogram } from "./XrayParts";

// Forward in the blue of the interface's data, backward in the pink of the loss it comes from.
const FWD = "var(--accent)";
const BWD = "var(--val-loss)";
const AXIS = "var(--ink-2)";
const PART_COLOR: Record<StepPartKind, string> = {
  fwdOut: "color-mix(in srgb, var(--accent) 45%, var(--surface))",
  fwd: FWD,
  bwd: BWD,
  rest: "var(--rule-strong)",
  restAll: "var(--rule-strong)",
  overhead: "repeating-linear-gradient(135deg, var(--rule-strong) 0 1px, transparent 1px 5px)",
};

export interface StepState {
  epoch: number | null;
  order: ModuleOrder;
}

/** One real training step opened up: the time of each block, the time the modules do not account
 * for, and the stack of modules with the distribution of their output. */
export function XrayStepPanel({
  runId, index, bestEpoch, state, set,
}: { runId: string; index: XrayIndex; bestEpoch: number | null; state: StepState; set: (u: Partial<Record<"stepEpoch" | "order", string | number | null>>) => void }) {
  const t = useT();
  const epochs = index.step_epochs;
  const epoch = pickEpoch(epochs, state.epoch, bestEpoch);
  const q = useQuery({
    queryKey: ["xray-step", runId, epoch],
    queryFn: () => api.xrayStep(runId, epoch ?? 0),
    enabled: epoch != null,
    placeholderData: keepPreviousData,
    retry: false,
  });
  if (epoch == null) return <Notice>{t("xray.step.none")}</Notice>;
  const status = queryStatus(q.data ? { isPending: false, error: null } : q, t("xray.what"));
  if (status) return status;
  return <StepBody step={q.data!} epochs={epochs} epoch={epoch} order={state.order} set={set} />;
}

function StepBody({
  step, epochs, epoch, order, set,
}: { step: XrayStep; epochs: number[]; epoch: number; order: ModuleOrder; set: (u: Partial<Record<"stepEpoch" | "order", string | number | null>>) => void }) {
  const t = useT();
  const [selected, setSelected] = useState<number | null>(null);
  const [open, setOpen] = useState<Set<number>>(new Set());
  const groups = useMemo(() => groupByBlock(step.modules), [step.modules]);
  const sorted = useMemo(() => byTime(step.modules), [step.modules]);
  const maxFwd = maxForward(step.modules);
  // A block's bar and figure are its own forward, measured around the whole block; the leaf modules
  // inside add up to less. The modules outside the blocks have no such time: their sum is used.
  const groupFwd = (block: number, leaf: number) => (block >= 0 ? (step.blocks[block]?.fwd_ms ?? leaf) : leaf);
  const maxGroup = Math.max(0, ...groups.map((g) => groupFwd(g.block, g.fwdMs)));
  const share = outsideShare(step);
  const toggle = (block: number) =>
    setOpen((prev) => {
      const next = new Set(prev);
      if (!next.delete(block)) next.add(block);
      return next;
    });
  const mod = selected != null ? step.modules[selected] : undefined;
  const blockName = (b: number) => (b < 0 ? t("xray.group.outside") : t("xray.group", { n: b + 1 }));

  const row = (index: number, m: XrayModule, withBlock: boolean) => (
    <li key={index}>
      <button
        type="button"
        aria-pressed={selected === index}
        onClick={() => setSelected(selected === index ? null : index)}
        className={cn(
          "grid w-full cursor-pointer items-center gap-x-3 gap-y-0.5 rounded-[2px] border-0 bg-transparent px-2 py-1.5 text-left text-ui text-ink hover:bg-surface-2",
          "grid-cols-[minmax(0,1fr)_7rem] sm:grid-cols-[minmax(0,1.5fr)_72px_4.5rem_4.5rem_4rem_8rem]",
          selected === index && "bg-surface-2",
        )}
      >
        <span className="min-w-0 truncate">
          {withBlock && m.block >= 0 ? `${blockName(m.block)}: ` : ""}
          {shortName(m.name, m.block)} <span className="text-ink-2">{m.kind}</span>
        </span>
        <span className="max-sm:hidden"><MiniHistogram counts={m.hist} color={FWD} /></span>
        <span className="tnum max-sm:hidden">{fmtStat(m.act.rms)}</span>
        <span className="tnum max-sm:hidden">{fmtStat(m.grad_rms)}</span>
        <span className="tnum max-sm:hidden">{m.units_off == null ? "-" : fmtShare(m.units_off)}</span>
        <TimeBar ms={m.fwd_ms} max={maxFwd} />
        <span className="tnum col-span-2 text-xs text-ink-2 sm:hidden">
          {t("xray.col.act")} {fmtStat(m.act.rms)}, {t("xray.col.grad")} {fmtStat(m.grad_rms)}
        </span>
      </button>
    </li>
  );

  return (
    <section aria-labelledby="xray-step" className="flex flex-col gap-5">
      <div className="max-w-2xl">
        <h2 id="xray-step" className="m-0 text-xl font-semibold tracking-[-0.01em]">{t("xray.step.title")}</h2>
        <p className="m-0 mt-2 text-base text-ink-2">{t("xray.step.lead", { epoch, batch: step.batch })}</p>
      </div>
      <div className="flex flex-wrap items-end gap-x-6 gap-y-4">
        <label className="flex flex-col gap-1 text-ui text-ink-2">
          {t("xray.epochStep")}
          <Select value={epoch} onChange={(e) => set({ stepEpoch: Number(e.target.value) })}>
            {epochs.map((e) => <option key={e} value={e}>{e}</option>)}
          </Select>
        </label>
        <p className="m-0 pb-1.5 text-ui text-ink-2">{t(step.timer === "cpu_wall" ? "xray.clock.cpu_wall" : "xray.clock.cuda_event")}</p>
      </div>

      <div className="flex flex-col gap-9">
        <StepBar step={step} />

        <div className="flex max-w-3xl flex-col gap-1">
          <h3 className="m-0 text-base font-semibold">{t("xray.outside.title")}</h3>
          <p className="m-0 text-ui text-ink-2">
            {t(step.overhead_ms == null ? "xray.outside" : "xray.outside.split", {
              step: fmtMs(step.step_ms), measured: fmtMs(step.measured_ms), outside: fmtMs(step.outside_ms),
              overhead: fmtMs(step.overhead_ms), share: share == null ? "-" : `${Math.round(share)}%`,
            })}
          </p>
        </div>

        <div className={cn("grid gap-6", mod && "lg:grid-cols-[minmax(0,1fr)_20rem]")}>
          <ModuleMatrix step={step} selected={selected} onSelect={(i) => setSelected(selected === i ? null : i)} />
          {mod && (
            <div className="min-w-0 lg:sticky lg:top-[calc(var(--sticky-top)+var(--sticky-gap))] lg:self-start">
              <ModuleCard module={mod} onClose={() => setSelected(null)} />
            </div>
          )}
        </div>

        <div>
          <div className="flex min-w-0 flex-col gap-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="m-0 text-base font-semibold">{t("xray.list")}</h3>
              <div className="flex flex-wrap items-center gap-3">
              <Segmented
                label={t("xray.order")}
                options={[
                  { value: "depth", label: t("xray.order.depth") },
                  { value: "time", label: t("xray.order.time") },
                ]}
                value={order}
                onChange={(o) => set({ order: o })}
              />
              {order === "depth" && (
                <button
                  type="button"
                  onClick={() => setOpen(open.size ? new Set() : new Set(groups.map((g) => g.block)))}
                  className="h-8 cursor-pointer rounded-control border border-rule-strong bg-transparent px-3 text-ui text-ink hover:bg-surface-2"
                >
                  {t(open.size ? "xray.collapseAll" : "xray.expandAll")}
                </button>
              )}
              </div>
            </div>
            <p className="m-0 max-w-3xl text-xs text-ink-2">{t("xray.groupNote")}</p>
            <div aria-hidden className="grid grid-cols-[minmax(0,1fr)_7rem] gap-x-3 px-2 text-xs text-ink-2 max-sm:hidden sm:grid-cols-[minmax(0,1.5fr)_72px_4.5rem_4.5rem_4rem_8rem]">
              <span>{t("xray.col.module")}</span>
              <span>{t("xray.col.dist")}</span>
              <span>{t("xray.col.act")}</span>
              <span>{t("xray.col.grad")}</span>
              <span>{t("xray.col.off")}</span>
              <span>{t("xray.col.time")}</span>
            </div>
            {order === "time" ? (
              <ul className="m-0 flex list-none flex-col p-0">{sorted.map((i) => row(i, step.modules[i]!, true))}</ul>
            ) : (
              <ul className="m-0 flex list-none flex-col p-0">
                {groups.map((g) => {
                  const expanded = open.has(g.block);
                  return (
                    <li key={g.block}>
                      <button
                        type="button"
                        aria-expanded={expanded}
                        onClick={() => toggle(g.block)}
                        className="grid w-full cursor-pointer grid-cols-[1rem_minmax(0,1fr)_7rem] items-center gap-x-3 border-0 border-t border-rule-soft bg-transparent px-2 py-1.5 text-left text-ui text-ink hover:bg-surface-2 sm:grid-cols-[1rem_minmax(0,1.5fr)_8rem]"
                      >
                        {expanded ? <ChevronDown className="size-4" aria-hidden /> : <ChevronRight className="size-4" aria-hidden />}
                        <span className="min-w-0">
                          <span className="font-medium">{blockName(g.block)}</span>{" "}
                          <span className="text-xs text-ink-2">
                            {g.block >= 0
                              ? t("xray.group.summary", { count: g.modules.length, fwd: fmtMs(groupFwd(g.block, g.fwdMs)), leaf: fmtMs(g.fwdMs) })
                              : t("xray.group.summaryOut", { count: g.modules.length, fwd: fmtMs(g.fwdMs) })}
                          </span>
                        </span>
                        <TimeBar ms={groupFwd(g.block, g.fwdMs)} max={maxGroup} />
                      </button>
                      {expanded && <ul className="m-0 mt-1 flex list-none flex-col p-0 pl-3">{g.modules.map((x) => row(x.index, x.module, false))}</ul>}
                    </li>
                  );
                })}
              </ul>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}

/** The whole step as one bar: each piece as wide as the time it took. The numbers of each block are
 * in the list below for those who cannot see or hover the bar. */
function StepBar({ step }: { step: XrayStep }) {
  const t = useT();
  const parts = stepParts(step);
  const totals = partTotals(parts);
  const sum = parts.reduce((s, p) => s + p.ms, 0);
  if (!sum) return null;
  const tip = (p: (typeof parts)[number]) =>
    p.block == null
      ? `${t(`xray.part.${p.kind}`)}: ${fmtMs(p.ms)}`
      : t(p.kind === "bwd" ? "xray.part.tipBwd" : "xray.part.tipFwd", { n: p.block + 1, ms: fmtMs(p.ms) });
  return (
    <figure className="m-0 flex flex-col gap-3">
      <h3 className="m-0 text-base font-semibold">{t("xray.step.scale")}</h3>
      <div
        role="img"
        aria-label={t("xray.step.scaleAria", { parts: totals.map((p) => `${t(`xray.part.${p.kind}`)} ${fmtMs(p.ms)}`).join(", ") })}
        className="flex h-14 w-full"
      >
        {parts.map((p, i) => (
          <span
            key={i}
            title={tip(p)}
            className={cn("block h-full min-w-px border-r border-surface last:border-r-0 hover:opacity-80", p.kind === "overhead" && "border-y border-y-rule-strong")}
            style={{ width: `${(100 * p.ms) / sum}%`, background: PART_COLOR[p.kind] }}
          />
        ))}
      </div>
      <ul className="m-0 flex list-none flex-wrap gap-x-7 gap-y-2 p-0 text-ui">
        {totals.map((p) => (
          <li key={p.kind} className="flex items-start gap-2">
            <span aria-hidden className={cn("mt-1 size-3", p.kind === "overhead" && "border border-rule-strong")} style={{ background: PART_COLOR[p.kind] }} />
            <span>
              <span className="block text-ink-2">{t(`xray.part.${p.kind}`)}</span>
              <span className="tnum font-semibold">{fmtMs(p.ms)}</span>
              <span className="tnum text-ink-2">{`, ${Math.round((100 * p.ms) / sum)}%`}</span>
            </span>
          </li>
        ))}
      </ul>
      <figcaption className="text-ui text-ink-2">{t("xray.step.scaleNote")}</figcaption>
    </figure>
  );
}

const METRIC_LABEL = { time: "xray.col.time", act: "xray.col.act", grad: "xray.col.grad", wgrad: "xray.stat.wgrad", off: "xray.col.off" } as const;

/** Modules x blocks shaded by one measure, with the figure in each cell; a cell opens its module. */
function ModuleMatrix({ step, selected, onSelect }: { step: XrayStep; selected: number | null; onSelect: (i: number) => void }) {
  const t = useT();
  const [metric, setMetric] = useState<ModuleMetric>("time");
  const n = step.blocks.length;
  const rows = useMemo(() => moduleMatrix(step.modules, n), [step.modules, n]);
  const value = (i: number | null) => (i == null ? null : moduleValue(step.modules[i]!, metric));
  const scale = matrixScale(rows.flatMap((r) => r.cells.map(value)), metric !== "time" && metric !== "off");
  if (!rows.length) return null;
  const fmt = (v: number | null) => (v == null ? "" : metric === "time" ? fmtMs(v) : metric === "off" ? fmtShare(v) : fmtStat(v));
  // The unit goes in the name of the measure; inside the cells only the number.
  const short = (v: number | null) => (metric === "time" && v != null ? v.toPrecision(2) : fmt(v));
  const whole = [
    { label: t("xray.fwd"), of: (i: number) => step.blocks[i]!.fwd_ms },
    { label: t("xray.bwd"), of: (i: number) => step.blocks[i]!.bwd_ms },
  ];
  return (
    <figure className="m-0 flex min-w-0 flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h3 className="m-0 text-base font-semibold">{t("xray.matrix.title")}</h3>
        <label className="flex items-center gap-2 text-ui text-ink-2">
          {t("xray.matrix.metric")}
          <Select value={metric} onChange={(e) => setMetric(e.target.value as ModuleMetric)}>
            {MODULE_METRICS.map((m) => (
              <option key={m} value={m}>{t(METRIC_LABEL[m])}{m === "time" ? " (ms)" : ""}</option>
            ))}
          </Select>
        </label>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full table-fixed border-collapse text-xs" style={{ minWidth: 208 + n * 46 }}>
          <thead>
            <tr className="text-ink-2">
              <th scope="col" className="w-52 pb-1 text-left font-normal">{t("xray.col.module")}</th>
              {step.blocks.map((b, i) => (
                <th key={b.name} scope="col" title={b.name} className="pb-1 text-center font-normal">{i + 1}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.name}>
                <th scope="row" title={r.kind} className="truncate pr-3 text-left font-normal">
                  {r.name}
                </th>
                {r.cells.map((i, b) => {
                  const v = value(i);
                  const u = matrixUnit(v, scale);
                  return (
                    <td key={b} className="h-8 border border-surface p-0">
                      {i != null && (
                        <button
                          type="button"
                          aria-pressed={selected === i}
                          aria-label={t("xray.matrix.cell", { name: r.name, n: b + 1, value: fmt(v) || "-" })}
                          title={t("xray.matrix.cell", { name: r.name, n: b + 1, value: fmt(v) || "-" })}
                          onClick={() => onSelect(i)}
                          className={cn(
                            "narrow tnum block size-full cursor-pointer truncate px-0.5 text-center outline-offset-[-2px] hover:outline-2 hover:outline-ink",
                            v == null ? "text-ink-2" : heatInk(u),
                            selected === i && "outline-2 outline-ink",
                          )}
                          style={{ background: v == null ? "transparent" : heatBackground(u) }}
                        >
                          {v == null ? "-" : short(v)}
                        </button>
                      )}
                    </td>
                  );
                })}
              </tr>
            ))}
            {whole.map((w, k) => (
              <tr key={w.label} className={k === 0 ? "border-t border-ink" : undefined}>
                <th scope="row" className="truncate pt-1 pr-3 text-left font-normal text-ink-2">{t("xray.matrix.whole")}, {w.label.toLowerCase()} (ms)</th>
                {step.blocks.map((b, i) => (
                  <td
                    key={b.name}
                    aria-label={k === 0 ? t("xray.blockTime", { n: i + 1, fwd: fmtMs(b.fwd_ms), bwd: fmtMs(b.bwd_ms) }) : undefined}
                    className="narrow tnum pt-1 text-center"
                  >
                    {w.of(i) == null ? "-" : w.of(i)!.toPrecision(2)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <figcaption className="max-w-prose text-ui text-ink-2">
        {t("xray.matrix.caption")}{" "}
        {scale.max > 0 && t(scale.log ? "xray.matrix.log" : scale.capped ? "xray.matrix.capped" : "xray.matrix.linear", { min: fmt(scale.min), max: fmt(scale.max) })}
      </figcaption>
    </figure>
  );
}

function TimeBar({ ms, max }: { ms: number | null | undefined; max: number }) {
  return (
    <span className="flex items-center gap-2">
      <span aria-hidden className="block h-1.5 min-w-0 flex-1  bg-rule-soft">
        <span className="block h-full " style={{ width: `${barWidth(ms, max)}%`, background: FWD }} />
      </span>
      <span className="tnum w-16 shrink-0 whitespace-nowrap text-right text-xs text-ink-2">{fmtMs(ms)}</span>
    </span>
  );
}

function ModuleCard({ module: m, onClose }: { module: XrayModule; onClose: () => void }) {
  const t = useT();
  const { min, max } = { min: m.act.min ?? 0, max: m.act.max ?? 0 };
  const top = Math.max(0, ...m.hist);
  const mode = m.hist.indexOf(top);
  const edges = binEdges(min, max, m.hist.length);
  const center = mode >= 0 ? ((edges[mode] ?? min) + (edges[mode + 1] ?? max)) / 2 : min;
  const rows: [string, string][] = [
    [t("xray.col.act"), fmtStat(m.act.rms)],
    [t("xray.stat.mean"), fmtStat(m.act.mean)],
    [t("xray.stat.std"), fmtStat(m.act.std)],
    [t("xray.stat.min"), fmtStat(m.act.min)],
    [t("xray.stat.max"), fmtStat(m.act.max)],
    [t("xray.stat.zero"), fmtShare(m.act.zero_frac)],
    [t("xray.col.off"), m.units_off == null ? "-" : fmtShare(m.units_off)],
    [t("xray.col.grad"), fmtStat(m.grad_rms)],
    [t("xray.stat.w"), fmtStat(m.w_rms)],
    [t("xray.stat.wgrad"), fmtStat(m.wgrad_rms)],
    [t("xray.col.time"), fmtMs(m.fwd_ms)],
  ];
  return (
    <div className="flex flex-col gap-3 rounded-surface border border-ink bg-surface p-4">
      <div className="flex items-start justify-between gap-3">
        <h4 className="m-0 min-w-0 text-base font-semibold [overflow-wrap:anywhere]">{t("xray.card.title", { name: m.name })}</h4>
        <button
          type="button"
          aria-label={t("xray.card.close")}
          onClick={onClose}
          className="inline-flex size-8 shrink-0 cursor-pointer items-center justify-center  border-0 bg-transparent text-ink hover:bg-surface-2"
        >
          <X className="size-4" aria-hidden />
        </button>
      </div>
      <p className="m-0 text-xs text-ink-2">{m.kind}</p>
      <BigHistogram
        counts={m.hist}
        min={min}
        max={max}
        color={FWD}
        axis={AXIS}
        label={t("xray.hist.alt", { name: m.name, min: fmtStat(min), max: fmtStat(max), mode: fmtStat(center) })}
        caption={`${t("xray.hist.x")}. ${t("xray.hist.y", { max: top })}`}
      />
      <dl className="m-0 grid grid-cols-[1fr_auto] gap-x-4 gap-y-1 text-ui">
        {rows.map(([k, v]) => (
          <div key={k} className="contents">
            <dt className="text-ink-2">{k}</dt>
            <dd className="tnum m-0 text-right">{v}</dd>
          </div>
        ))}
      </dl>
      {m.units_off != null && <p className="m-0 text-xs text-ink-2">{t("xray.offHelp")}</p>}
    </div>
  );
}
