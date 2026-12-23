import { useQuery } from "@tanstack/react-query";
import { ArrowLeft, ArrowRight, Pause, Play } from "lucide-react";
import type { ReactNode } from "react";
import { useT } from "../../i18n";
import { api, type FlowIndex, type FlowShape } from "../../lib/api";
import { fmtInt } from "../../lib/format";
import type { Cell } from "../../lib/net3d/block";
import type { Matrix } from "../../lib/net3d/data";
import { looksAt, STOPS, type StopKey } from "../../lib/net3d/figure";
import type { Ink } from "../../lib/net3d/layout";
import { LINKS } from "../../lib/net3d/network";
import { rampCss } from "../../lib/net3d/ramps";
import { cn } from "../../lib/utils";
import { Button, Check, Fold, Segmented, Select } from "../ui/primitives";
import type { NetParam } from "./netParams";
import { blockSteps, fmtValue, formulaOf, matrixLabel, walkStops } from "./netText";

const percent = (p: number | null | undefined): string => (p == null ? "-" : `${(100 * p).toFixed(p < 0.0995 ? 1 : 0)} %`);

function Group({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="flex flex-col gap-2">
      <h3 className="m-0 text-ui font-semibold">{title}</h3>
      {children}
    </section>
  );
}

/** What a colour means, from zero to the top of its scale. */
function Key({ ink, children }: { ink: Ink; children: ReactNode }) {
  return (
    <p className="m-0 flex items-center gap-2 text-xs text-ink-2">
      <span aria-hidden className="h-2 w-14 shrink-0" style={{ background: rampCss(ink) }} />
      {children}
    </p>
  );
}

/** A line of values over the snapshots, with the current one marked. Gaps where there is no value. */
function Curve({ values, now, max, min = 0, className }: { values: (number | null)[]; now: number; max: number; min?: number; className?: string }) {
  const n = Math.max(1, values.length - 1);
  const y = (v: number) => 100 - (100 * (v - min)) / (max - min || 1);
  const d = values.map((v, i) => (v === null ? "" : `${i > 0 && values[i - 1] != null ? "L" : "M"}${(1000 * i) / n} ${y(v).toFixed(2)}`)).join("");
  const v = values[now];
  return (
    <span aria-hidden className={cn("relative block", className)}>
      <svg viewBox="0 0 1000 100" preserveAspectRatio="none" className="block h-full w-full overflow-visible">
        {min < 0 && <line x1="0" x2="1000" y1={y(0)} y2={y(0)} stroke="var(--rule-strong)" strokeWidth="1" vectorEffect="non-scaling-stroke" />}
        <path d={d} fill="none" stroke="var(--ink-2)" strokeWidth="1.5" vectorEffect="non-scaling-stroke" />
      </svg>
      {v != null && <span className="absolute size-2 -translate-1/2 rounded-full bg-ink" style={{ left: `${(100 * now) / n}%`, top: `${y(v)}%` }} />}
    </span>
  );
}

export function NetTimeline({ index: x, sample, now, playing, following, live, onStep, onPlay, onFollow }: {
  index: FlowIndex;
  sample: number;
  now: number;
  playing: boolean;
  following: boolean;
  live: boolean;
  onStep: (i: number) => void;
  onPlay: () => void;
  onFollow: () => void;
}) {
  const t = useT();
  const snap = x.snapshots[now]!;
  const truth = x.samples[sample]?.label[0];
  const where = `${t("net.step", { s: fmtInt(snap.step) })}, ${snap.step === 0 ? t("net.start") : t("net.epoch", { e: snap.epoch })}`;
  const values = truth === undefined ? null : x.snapshots.map((s) => s.probs[sample]?.[truth] ?? null);
  return (
    <div className="flex flex-wrap items-end gap-x-5 gap-y-2 border-t border-rule px-4 py-3">
      <Button onClick={onPlay} className="min-w-44 justify-center">
        {playing ? <Pause size={15} aria-hidden /> : <Play size={15} aria-hidden />}
        {t(playing ? "net.pause" : "net.play")}
      </Button>
      <div className="flex min-w-64 flex-1 flex-col gap-1">
        <p className="tnum m-0 flex flex-wrap justify-between gap-x-6 text-ui">
          <span>{where}</span>
          {values && (
            <span className="text-ink-2">
              {t("net.probTrue")} ({x.classes[truth!]}): <span className="text-ink">{percent(values[now])}</span>
            </span>
          )}
        </p>
        {/* The thumb of the range is 16 px wide: half of it on each side keeps the curve under it. */}
        {values && <Curve values={values} now={now} max={1} className="mx-2 h-9" />}
        <input
          type="range"
          aria-label={t("net.timeline")}
          aria-valuetext={where}
          min={0}
          max={x.snapshots.length - 1}
          value={now}
          onChange={(e) => onStep(Number(e.target.value))}
          className="m-0 h-4 w-full cursor-pointer accent-accent"
        />
      </div>
      {live && !following && <Button onClick={onFollow}>{t("net.follow")}</Button>}
    </div>
  );
}

function ImagePicker({ index: x, sample, onSample }: { index: FlowIndex; sample: number; onSample: (s: number) => void }) {
  const t = useT();
  return (
    <div role="group" aria-label={t("net.images")} className="flex flex-wrap gap-1.5">
      {x.samples.map((s, i) => {
        const name = s.label.map((c) => x.classes[c]).join(", ") || `${i + 1}`;
        return (
          <button
            key={s.index}
            type="button"
            aria-pressed={i === sample}
            aria-label={`${t("net.images")} ${i + 1}: ${name}`}
            title={name}
            onClick={() => onSample(i)}
            className={cn("size-14 cursor-pointer overflow-hidden border-2 bg-surface-2 p-0", i === sample ? "border-ink" : "border-transparent opacity-65 hover:opacity-100")}
          >
            {s.thumbnail ? <img src={s.thumbnail} alt="" className="block size-full object-cover" /> : i + 1}
          </button>
        );
      })}
    </div>
  );
}

function Answer({ index: x, probs, truth }: { index: FlowIndex; probs: (number | null)[]; truth: number[] }) {
  const t = useT();
  const all = x.classes.map((name, i) => ({ name, i, p: probs[i] ?? null }));
  // With many classes, the most likely ones and the correct ones, always in the order of the dataset.
  const top = new Set([...all].sort((a, b) => (b.p ?? 0) - (a.p ?? 0)).slice(0, 8).map((c) => c.i));
  return (
    <ul className="m-0 flex list-none flex-col gap-1.5 p-0 text-ui">
      {all.filter((c) => all.length <= 10 || top.has(c.i) || truth.includes(c.i)).map(({ name, i, p }) => (
        <li key={name} className="flex flex-col gap-0.5">
          <span className="flex justify-between gap-3">
            <span className="min-w-0 truncate" title={name}>
              {name}
              {truth.includes(i) && <span className="text-ink-2"> ({t("net.true")})</span>}
            </span>
            <span className="tnum whitespace-nowrap">{percent(p)}</span>
          </span>
          <span aria-hidden className="block h-1 bg-surface-2">
            <span className={cn("block h-full", truth.includes(i) ? "bg-ink" : "bg-ink-2")} style={{ width: `${100 * (p ?? 0)}%` }} />
          </span>
        </li>
      ))}
    </ul>
  );
}

/** Beside the whole network: the walk through it, the open block and the image. */
export function OverviewPanel({ runId, index: x, sample, snap, stop, block, kept, head, change, neuron, units, looks, onSample, onHead, onChange, onForget, onRecenter, onSet }: {
  runId: string;
  index: FlowIndex;
  sample: number;
  snap: FlowIndex["snapshots"][number];
  stop: StopKey | null;
  block: number;
  /** The tokens of this image were stored at this step. */
  kept: boolean;
  head: number | null;
  change: boolean;
  neuron: { block: number; index: number } | null;
  units: Matrix | null;
  /** Attention over the patches in the open block, as it was measured. */
  looks: Float32Array | null;
  onSample: (s: number) => void;
  onHead: (h: number | null) => void;
  onChange: (on: boolean) => void;
  onForget: () => void;
  onRecenter: () => void;
  onSet: (updates: Partial<Record<NetParam, number | null>>) => void;
}) {
  const t = useT();
  const s = x.shape!;
  const stops = walkStops(s, t);
  const at = stop ? STOPS.indexOf(stop) : -1;
  const go = (i: number) => {
    onSet({ stop: i < 0 ? null : i + 1 });
    if (i === at) onRecenter();
  };
  return (
    <>
      <Group title={t("net.walk")}>
        <div className="flex gap-2">
          <Button disabled={at < 0} onClick={() => go(at - 1)}>{t("net.prev")}</Button>
          <Button primary disabled={at === stops.length - 1} onClick={() => go(at + 1)}>{t(at < 0 ? "net.begin" : "net.next")}</Button>
          <Button onClick={onRecenter}>{t("net.recenter")}</Button>
        </div>
        <ol className="m-0 flex list-none flex-col p-0 text-ui">
          <StepRow on={at < 0} onClick={() => go(-1)} name={t("net.whole")} text={t("net.whole.text", { b: s.blocks })} />
          {stops.map((w, i) => (
            <StepRow
              key={w.key} on={at === i} onClick={() => go(i)} name={w.name} text={w.text}
              more={<Measured stop={w.key} index={x} snap={snap} sample={sample} block={block} head={head} kept={kept} units={units} looks={looks} />}
            />
          ))}
        </ol>
      </Group>
      <Group title={t("net.open")}>
        <div className="flex flex-wrap gap-2">
          <Select aria-label={t("net.open")} value={block} onChange={(e) => onSet({ block: Number(e.target.value) + 1 })}>
            {Array.from({ length: s.blocks }, (_, b) => <option key={b} value={b}>{t("net.block", { n: b + 1 })}</option>)}
          </Select>
          <Button onClick={() => onSet({ op: 0, block: block + 1 })}>{t("net.matrices")}</Button>
        </div>
        {s.heads > 1 && (
          <Select aria-label={t("net.head")} value={head ?? ""} onChange={(e) => onHead(e.target.value === "" ? null : Number(e.target.value))}>
            <option value="">{t("net.head.all")}</option>
            {Array.from({ length: s.heads }, (_, h) => <option key={h} value={h}>{t("net.head.only", { n: h + 1 })}</option>)}
          </Select>
        )}
      </Group>
      <Group title={t("net.images")}>
        <ImagePicker index={x} sample={sample} onSample={onSample} />
        <Answer index={x} probs={snap.probs[sample] ?? []} truth={x.samples[sample]?.label ?? []} />
      </Group>
      <Group title={t("net.neuron")}>
        {neuron && units ? (
          <Followed runId={runId} index={x} sample={sample} step={snap.step} neuron={neuron} value={units.data[neuron.block * s.units + neuron.index]!} onForget={onForget} />
        ) : (
          <p className="m-0 text-ui text-ink-2">{t("net.neuronHint")}</p>
        )}
      </Group>
      <Group title={t("net.colour")}>
        <Key ink="attention">{t(s.has_cls ? "net.key.attn" : "net.key.attnMean")}</Key>
        <Key ink="neurons">{t(change ? "net.key.change" : "net.key.units")}</Key>
        <Key ink="signed">{t("net.key.signed")}</Key>
        <Check label={t("net.showChange")} checked={change} onChange={(e) => onChange(e.target.checked)} />
      </Group>
      <Fold summary={t("net.about")}>
        <p className="m-0 text-ui text-ink-2">{t(s.has_cls ? "net.note" : "net.noteMean", { n: LINKS })}</p>
        {x.notes.map((n) => <p key={n} className="m-0 text-ui text-ink-2">{n}</p>)}
      </Fold>
    </>
  );
}

/** What was measured at a stop of the walk, for this image, step and block. */
function Measured({ stop, index: x, snap, sample, block, head, kept, units, looks }: {
  stop: StopKey;
  index: FlowIndex;
  snap: FlowIndex["snapshots"][number];
  sample: number;
  block: number;
  head: number | null;
  kept: boolean;
  units: Matrix | null;
  looks: Float32Array | null;
}) {
  const t = useT();
  const s = x.shape!;
  if (stop === "tokens" || stop === "final") return kept ? null : <p className="m-0 text-ink-2">{t("net.tokensKept")}</p>;
  if (stop === "attention" && looks) {
    const top = Math.max(1, Math.round(looks.length / 10));
    const { best, share } = looksAt(looks, top);
    if (!(share > 0)) return null;
    return (
      <p className="tnum m-0">
        {t(head === null ? "net.now.attention" : "net.now.attentionHead", {
          b: block + 1, h: (head ?? 0) + 1, k: top, v: percent(share), r: Math.floor(best / s.grid[1]!) + 1, c: (best % s.grid[1]!) + 1,
        })}
      </p>
    );
  }
  if (stop === "mlp" && units) {
    const on = units.data.subarray(block * s.units, (block + 1) * s.units).reduce((n, v) => n + (v > 0 ? 1 : 0), 0);
    return <p className="tnum m-0">{t(s.has_cls ? "net.now.mlp" : "net.now.mlpMean", { b: block + 1, k: fmtInt(on), u: fmtInt(s.units) })}</p>;
  }
  if (stop === "answer") {
    const p = snap.probs[sample] ?? [];
    const best = p.reduce<number>((m, v, i) => ((v ?? -1) > (p[m] ?? -1) ? i : m), 0);
    return p[best] == null ? null : <p className="tnum m-0">{t("net.now.answer", { c: x.classes[best]!, v: percent(p[best]) })}</p>;
  }
  return null;
}

function Followed({ runId, index: x, sample, step, neuron, value, onForget }: {
  runId: string;
  index: FlowIndex;
  sample: number;
  step: number;
  neuron: { block: number; index: number };
  value: number;
  onForget: () => void;
}) {
  const t = useT();
  const last = x.snapshots.at(-1)!.step;
  const q = useQuery({
    queryKey: ["flow", runId, "neuron", sample, neuron.block, neuron.index, last],
    queryFn: () => api.flowNeuron(runId, sample, neuron.block, neuron.index),
    staleTime: Infinity,
  });
  const values = q.data?.values ?? [];
  const known = values.filter((v): v is number => v !== null);
  return (
    <>
      <p className="tnum m-0 flex flex-wrap justify-between gap-x-3 text-ui">
        <span>{t("net.neuronAt", { b: neuron.block + 1, j: neuron.index + 1, n: x.shape!.units })}</span>
        <span className="text-ink-2">{t(value > 0 ? "net.neuronNow" : "net.neuronOff", { v: fmtValue(value) })}</span>
      </p>
      {known.length > 0 && (
        <Curve values={values} now={q.data!.steps.indexOf(step)} min={Math.min(0, ...known)} max={Math.max(...known, 1e-6)} className="my-1 h-12" />
      )}
      <Button className="self-start" onClick={onForget}>{t("net.unfollow")}</Button>
    </>
  );
}

export function BlockPanel({ index: x, block, sample, op, head, moment, hasTensors, hasWeights, error, cell, token, onSet }: {
  index: FlowIndex;
  block: number;
  sample: number;
  op: number | null;
  head: number;
  moment: number | null;
  hasTensors: boolean;
  hasWeights: boolean;
  error: Error | null;
  cell: Cell | null;
  token: (i: number) => string;
  onSet: (updates: Partial<Record<NetParam, number | null>>) => void;
}) {
  const t = useT();
  const s = x.shape!;
  const epochOf = (step: number) => x.snapshots.find((v) => v.step === step)?.epoch;
  return (
    <>
      <div className="flex items-center justify-between gap-2">
        <Button onClick={() => onSet({ op: null })}><ArrowLeft size={15} aria-hidden />{t("net.whole")}</Button>
        <span className="flex gap-1">
          <Button aria-label={t("net.prevBlock")} disabled={block === 0} onClick={() => onSet({ block })}><ArrowLeft size={15} aria-hidden /></Button>
          <Button aria-label={t("net.nextBlock")} disabled={block === s.blocks - 1} onClick={() => onSet({ block: block + 2 })}><ArrowRight size={15} aria-hidden /></Button>
        </span>
      </div>
      <h3 className="m-0 text-base font-semibold">{t("net.block", { n: block + 1 })}</h3>
      {error && <p className="m-0 text-ui text-serious">{error.message}</p>}
      {moment !== null && (
        <Group title={t("net.moment")}>
          <Segmented
            label={t("net.moment")}
            options={x.tensor_steps.map((v) => ({
              value: String(v),
              label: v === 0 ? t("net.start") : epochOf(v) === undefined ? t("net.step", { s: fmtInt(v) }) : t("net.after", { e: epochOf(v)! }),
            }))}
            value={String(moment)}
            onChange={(v) => onSet({ at: Number(v) })}
          />
          {sample !== 0 && <p className="m-0 text-ui text-ink-2">{t("net.onlyFirst")}</p>}
        </Group>
      )}
      <Group title={t("net.value")}>
        <div className="min-h-24 text-ui">{cell ? <Reading cell={cell} index={x} token={token} /> : <p className="m-0 text-ink-2">{t("net.valueHint")}</p>}</div>
      </Group>
      <StepList shape={s} op={op} onOp={(i) => onSet({ op: i === null ? 0 : i + 1 })} />
      {s.heads > 1 && (
        <Group title={t("net.head")}>
          <Select aria-label={t("net.head")} value={head} onChange={(e) => onSet({ head: Number(e.target.value) + 1 })}>
            {Array.from({ length: s.heads }, (_, h) => <option key={h} value={h}>{t("net.head.n", { n: h + 1 })}</option>)}
          </Select>
        </Group>
      )}
      <div className="flex flex-col gap-1.5">
        <Key ink="signed">{t("net.key.signed")}</Key>
        <Key ink="attention">{t("net.m.attn")}</Key>
        <Key ink="neurons">{t("net.m.hidden")}</Key>
      </div>
      <p className="m-0 text-ui text-ink-2">
        {t("net.blockNote")} {!hasTensors ? t("net.noTensors") : !hasWeights ? t("net.noWeights") : ""}
      </p>
    </>
  );
}

/** The operations of a block in order; the open one says what it does. */
function StepList({ shape: s, op, onOp }: { shape: FlowShape; op: number | null; onOp: (i: number | null) => void }) {
  const t = useT();
  const steps = blockSteps(s, t);
  return (
    <Group title={t("net.steps")}>
      <div className="flex gap-2">
        <Button disabled={op === null} onClick={() => onOp(op ? op - 1 : null)}>{t("net.prev")}</Button>
        <Button primary disabled={op === steps.length - 1} onClick={() => onOp(op === null ? 0 : op + 1)}>{t(op === null ? "net.begin" : "net.next")}</Button>
      </div>
      <ol className="m-0 flex list-none flex-col p-0 text-ui">
        <StepRow on={op === null} onClick={() => onOp(null)} name={t("net.allBlock")} />
        {steps.map((st, i) => <StepRow key={st.name} on={op === i} onClick={() => onOp(i)} name={st.name} text={st.text} />)}
      </ol>
    </Group>
  );
}

function StepRow({ on, name, text, more, onClick }: { on: boolean; name: string; text?: string; more?: ReactNode; onClick: () => void }) {
  return (
    <li className={cn("border-l-2 pl-3", on ? "border-ink" : "border-rule")}>
      <button type="button" aria-expanded={text ? on : undefined} aria-current={on ? "step" : undefined} onClick={onClick} className={cn("w-full cursor-pointer py-1 text-left", on ? "font-semibold text-ink" : "text-ink-2 hover:text-ink")}>
        {name}
      </button>
      {on && text && (
        <div className="flex flex-col gap-2 pb-2">
          <p className="m-0">{text}</p>
          {more}
        </div>
      )}
    </li>
  );
}

function Reading({ cell, index: x, token }: { cell: Cell; index: FlowIndex; token: (i: number) => string }) {
  const t = useT();
  const { slab, row, col, value } = cell;
  const isAttention = slab.source === "attn";
  return (
    <>
      <p className="m-0 flex justify-between gap-3">
        <span>
          {matrixLabel(slab, x.shape!.heads).name}
          {isAttention && `, ${t("net.headCell", { n: slab.offset + 1 })}`}
        </span>
        <span className="tnum font-semibold">{value === null ? t("net.notStored") : fmtValue(value)}</span>
      </p>
      <p className="tnum m-0 text-ink-2">
        {t("net.cell", { r: row + 1, c: col + 1 })}
        {!slab.weights && ` (${isAttention ? t("net.looks", { a: token(row), b: token(col) }) : token(row)})`}
      </p>
      <p className="m-0 mt-1">{t("net.is", { what: formulaOf(cell, x.shape!) })}</p>
    </>
  );
}
