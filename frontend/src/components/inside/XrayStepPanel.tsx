import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { ChevronDown, ChevronRight, X } from "lucide-react";
import { useMemo, useState } from "react";
import { useT } from "../../i18n";
import { api, type XrayIndex, type XrayModule, type XrayStep } from "../../lib/api";
import { cn } from "../../lib/utils";
import {
  barWidth, binEdges, byTime, fmtMs, fmtShare, fmtStat, groupByBlock, maxBlockTime, maxForward, outsideShare, pickEpoch,
  shortName, type ModuleOrder,
} from "../../lib/xray";
import { Select, Segmented } from "../ui/primitives";
import { Notice, queryStatus } from "./common";
import { BigHistogram, MiniHistogram } from "./XrayParts";

const FWD = "#b9b0f2";
const BWD = "#7c6fe0";
const AXIS = "#b4b0c8";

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
  const maxBlock = maxBlockTime(step);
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
          "grid w-full cursor-pointer items-center gap-x-3 gap-y-0.5 rounded-lg border-0 bg-transparent px-2 py-1.5 text-left text-ui text-slab-ink hover:bg-white/[0.06]",
          "grid-cols-[minmax(0,1fr)_7rem] sm:grid-cols-[minmax(0,1.5fr)_72px_4.5rem_4.5rem_4rem_8rem]",
          selected === index && "bg-white/10",
        )}
      >
        <span className="min-w-0 truncate">
          {withBlock && m.block >= 0 ? `${blockName(m.block)}: ` : ""}
          {shortName(m.name, m.block)} <span className="text-slab-ink-2">{m.kind}</span>
        </span>
        <span className="max-sm:hidden"><MiniHistogram counts={m.hist} color={FWD} /></span>
        <span className="tnum max-sm:hidden">{fmtStat(m.act.rms)}</span>
        <span className="tnum max-sm:hidden">{fmtStat(m.grad_rms)}</span>
        <span className="tnum max-sm:hidden">{m.units_off == null ? "-" : fmtShare(m.units_off)}</span>
        <TimeBar ms={m.fwd_ms} max={maxFwd} />
        <span className="tnum col-span-2 text-xs text-slab-ink-2 sm:hidden">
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
        <Segmented
          label={t("xray.order")}
          options={[
            { value: "depth", label: t("xray.order.depth") },
            { value: "time", label: t("xray.order.time") },
          ]}
          value={order}
          onChange={(o) => set({ order: o })}
        />
      </div>

      <div className="flex flex-col gap-8 rounded-slab bg-slab p-5 text-slab-ink sm:p-6">
        <p className="m-0 text-ui text-slab-ink">{t(step.timer === "cpu_wall" ? "xray.clock.cpu_wall" : "xray.clock.cuda_event")}</p>

        <div className="flex flex-col gap-3">
          <h3 className="m-0 text-base font-semibold">{t("xray.blocks.title")}</h3>
          <ul className="m-0 flex list-none flex-wrap gap-x-5 gap-y-1 p-0 text-xs text-slab-ink-2">
            <Swatch color={FWD} text={t("xray.fwd")} />
            <Swatch color={BWD} text={t("xray.bwd")} />
          </ul>
          <ul className="m-0 flex list-none flex-col gap-2 p-0">
            {step.blocks.map((b, i) => (
              <li
                key={b.name + i}
                aria-label={t("xray.blockTime", { n: i + 1, fwd: fmtMs(b.fwd_ms), bwd: fmtMs(b.bwd_ms) })}
                className="grid grid-cols-[4.5rem_minmax(0,1fr)] items-center gap-x-3 text-ui sm:grid-cols-[4.5rem_minmax(0,1fr)_9rem]"
              >
                <span className="text-slab-ink-2">{t("xray.group", { n: i + 1 })}</span>
                <span className="flex flex-col gap-1">
                  <span aria-hidden className="block h-2 rounded-full" style={{ width: `${barWidth(b.fwd_ms, maxBlock)}%`, background: FWD }} />
                  <span aria-hidden className="block h-2 rounded-full" style={{ width: `${barWidth(b.bwd_ms, maxBlock)}%`, background: BWD }} />
                </span>
                <span className="tnum col-span-2 text-xs text-slab-ink-2 sm:col-span-1 sm:text-ui">{fmtMs(b.fwd_ms)} / {fmtMs(b.bwd_ms)}</span>
              </li>
            ))}
          </ul>
        </div>

        <div className="flex max-w-3xl flex-col gap-1">
          <h3 className="m-0 text-base font-semibold">{t("xray.outside.title")}</h3>
          <p className="m-0 text-ui text-slab-ink-2">
            {t(step.overhead_ms == null ? "xray.outside" : "xray.outside.split", {
              step: fmtMs(step.step_ms), measured: fmtMs(step.measured_ms), outside: fmtMs(step.outside_ms),
              overhead: fmtMs(step.overhead_ms), share: share == null ? "-" : `${Math.round(share)}%`,
            })}
          </p>
        </div>

        <div className={cn("grid gap-6", mod && "lg:grid-cols-[minmax(0,1fr)_22rem]")}>
          <div className="flex min-w-0 flex-col gap-2 lg:order-1">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="m-0 text-base font-semibold">{t("xray.stack.title")}</h3>
              {order === "depth" && (
                <button
                  type="button"
                  onClick={() => setOpen(open.size ? new Set() : new Set(groups.map((g) => g.block)))}
                  className="h-8 cursor-pointer rounded-control border border-white/25 bg-transparent px-3 text-ui text-slab-ink hover:bg-white/10"
                >
                  {t(open.size ? "xray.collapseAll" : "xray.expandAll")}
                </button>
              )}
            </div>
            <p className="m-0 max-w-3xl text-xs text-slab-ink-2">{t("xray.groupNote")}</p>
            <div aria-hidden className="grid grid-cols-[minmax(0,1fr)_7rem] gap-x-3 px-2 text-xs text-slab-ink-2 max-sm:hidden sm:grid-cols-[minmax(0,1.5fr)_72px_4.5rem_4.5rem_4rem_8rem]">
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
              <ul className="m-0 flex list-none flex-col gap-1 p-0">
                {groups.map((g) => {
                  const expanded = open.has(g.block);
                  return (
                    <li key={g.block}>
                      <button
                        type="button"
                        aria-expanded={expanded}
                        onClick={() => toggle(g.block)}
                        className="grid w-full cursor-pointer grid-cols-[1rem_minmax(0,1fr)_7rem] items-center gap-x-3 rounded-lg border-0 bg-white/[0.04] px-2 py-2 text-left text-ui text-slab-ink hover:bg-white/[0.08] sm:grid-cols-[1rem_minmax(0,1.5fr)_8rem]"
                      >
                        {expanded ? <ChevronDown className="size-4" aria-hidden /> : <ChevronRight className="size-4" aria-hidden />}
                        <span className="min-w-0">
                          <span className="font-medium">{blockName(g.block)}</span>{" "}
                          <span className="text-xs text-slab-ink-2">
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
          {mod && (
            <div className="min-w-0 lg:order-2 lg:sticky lg:top-[calc(var(--sticky-top)+var(--sticky-gap))] lg:self-start">
              <ModuleCard module={mod} onClose={() => setSelected(null)} />
            </div>
          )}
        </div>
      </div>
    </section>
  );
}

function Swatch({ color, text }: { color: string; text: string }) {
  return (
    <li className="inline-flex items-center gap-1.5">
      <span aria-hidden className="size-2.5 rounded-full" style={{ background: color }} />
      {text}
    </li>
  );
}

function TimeBar({ ms, max }: { ms: number | null | undefined; max: number }) {
  return (
    <span className="flex items-center gap-2">
      <span aria-hidden className="block h-1.5 min-w-0 flex-1 rounded-full bg-white/10">
        <span className="block h-full rounded-full" style={{ width: `${barWidth(ms, max)}%`, background: FWD }} />
      </span>
      <span className="tnum w-16 shrink-0 whitespace-nowrap text-right text-xs text-slab-ink-2">{fmtMs(ms)}</span>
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
    <div className="flex flex-col gap-3 rounded-image bg-white/[0.06] p-4">
      <div className="flex items-start justify-between gap-3">
        <h4 className="m-0 min-w-0 text-base font-semibold [overflow-wrap:anywhere]">{t("xray.card.title", { name: m.name })}</h4>
        <button
          type="button"
          aria-label={t("xray.card.close")}
          onClick={onClose}
          className="inline-flex size-8 shrink-0 cursor-pointer items-center justify-center rounded-full border-0 bg-transparent text-slab-ink hover:bg-white/10"
        >
          <X className="size-4" aria-hidden />
        </button>
      </div>
      <p className="m-0 text-xs text-slab-ink-2">{m.kind}</p>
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
            <dt className="text-slab-ink-2">{k}</dt>
            <dd className="tnum m-0 text-right">{v}</dd>
          </div>
        ))}
      </dl>
      {m.units_off != null && <p className="m-0 text-xs text-slab-ink-2">{t("xray.offHelp")}</p>}
    </div>
  );
}
