import { keepPreviousData, useQuery, useQueryClient } from "@tanstack/react-query";
import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import { useSearchParams } from "react-router-dom";
import { useT } from "../../i18n";
import { api, type FlowIndex, type FlowShape } from "../../lib/api";
import { useLiveMs } from "../../lib/live";
import type { Cell } from "../../lib/net3d/block";
import { brightness, decode, mixValues, tokenPlace, type Matrix } from "../../lib/net3d/data";
import { LINKS, type Picked } from "../../lib/net3d/overview";
import { clampInt } from "../../lib/xray";
import { Notice, queryStatus } from "./common";
import { BlockPanel, NetTimeline, OverviewPanel } from "./NetPanels";
import { useViewer } from "./netHooks";
import type { NetParam } from "./netParams";
import { fmtValue, matrixLabel } from "./netText";

/** The network of the run in 3D (docs/diseno_red3d.md): the whole of it with every neuron, or one
 * block matrix by matrix. Only draws numbers the training stored. */
export function Net3D({ runId }: { runId: string }) {
  const t = useT();
  const live = useLiveMs(runId);
  const index = useQuery({ queryKey: ["flow", runId], queryFn: () => api.flow(runId), retry: false, refetchInterval: live });
  const status = queryStatus(index, t("net.what"));
  if (status) return status;
  const x = index.data!;
  if (!x.available || !x.shape || !x.snapshots.length) return <Notice>{x.reason ?? t("net.noTensors")}</Notice>;
  return <View runId={runId} index={x} live={!!live} />;
}

function View({ runId, index: x, live }: { runId: string; index: FlowIndex; live: boolean }) {
  const t = useT();
  const shape = x.shape!;
  const [params, setParams] = useSearchParams();
  const set = useCallback(
    (updates: Partial<Record<NetParam, number | null>>) =>
      setParams(
        (prev) => {
          const next = new URLSearchParams(prev);
          for (const [k, v] of Object.entries(updates)) {
            if (v === null || v === undefined) next.delete(k);
            else next.set(k, String(v));
          }
          return next;
        },
        { replace: true },
      ),
    [setParams],
  );
  const steps = useMemo(() => x.snapshots.map((s) => s.step), [x]);
  const at = params.has("step") ? steps.indexOf(Number(params.get("step"))) : -1;
  const now = at < 0 ? steps.length - 1 : at;                 // without a step: the latest one
  const sample = clampInt(params.get("sample"), 0, x.samples.length - 1, 0);
  const block = params.has("block") ? clampInt(params.get("block"), 1, shape.blocks, 1) - 1 : null;
  const head = params.has("head") ? clampInt(params.get("head"), 1, shape.heads, 1) - 1 : null;
  const op = params.has("op") ? clampInt(params.get("op"), 1, 10, 1) - 1 : null;
  const moments = x.tensor_steps;
  const moment = moments.includes(Number(params.get("at"))) && params.has("at") ? Number(params.get("at")) : (moments.at(-1) ?? null);

  const [change, setChange] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [neuron, setNeuron] = useState<{ block: number; index: number } | null>(null);
  const [tip, setTip] = useState<{ x: number; y: number; text: string; left: boolean } | null>(null);
  const [cell, setCell] = useState<Cell | null>(null);

  const client = useQueryClient();
  const frameQuery = useCallback(
    (step: number) => ({
      queryKey: ["flow", runId, "frame", step, sample],
      queryFn: () => api.flowFrame(runId, step, sample).then((f) => ({ step: f.step, attn: decode(f.attn), units: decode(f.units), write: decode(f.write) })),
      staleTime: Infinity,
      gcTime: 60_000,
    }),
    [runId, sample],
  );
  const frame = useQuery({ ...frameQuery(steps[now]!), placeholderData: keepPreviousData });
  const first = useQuery({ ...frameQuery(steps[0]!), enabled: change });
  const tensors = useQuery({
    queryKey: ["flow", runId, "tensors", moment, block],
    queryFn: () => api.flowTensors(runId, moment!, block!).then((r) => Object.fromEntries(Object.entries(r.arrays).map(([k, v]) => [k, decode(v)]))),
    enabled: block !== null && moment !== null,
    staleTime: Infinity,
    gcTime: 60_000,
  });

  // The canvas lives as long as the view; what is in it changes (lib/net3d/viewer.ts).
  const { mount, viewer, broken } = useViewer(t("net.aria"));

  // The index is polled during a live run: with the same sizes the scene stays as it is.
  const sizes = JSON.stringify(shape);
  const names = JSON.stringify(x.classes);
  const whole = block === null;
  useEffect(() => {
    if (!viewer || !whole) return;
    viewer.showNetwork({
      shape: JSON.parse(sizes) as FlowShape,
      classes: JSON.parse(names) as string[],
      imageLabel: t("net.image"),
      blockTitle: (n) => t("net.enterBlock", { n }),
      onBlock: (b) => set({ block: b + 1, op: null }),
    });
    return () => viewer.clear();
  }, [viewer, whole, sizes, names, set, t]);

  const thumb = x.samples[sample]?.thumbnail ?? null;
  useEffect(() => viewer?.setImage(thumb), [viewer, thumb]);
  const snap = x.snapshots[now]!;
  const probs = snap.probs[sample];
  const answers = JSON.stringify(probs ?? []);
  const { attn_scale, units_scale, contrib_scale } = x;
  const scales = JSON.stringify([attn_scale, units_scale, contrib_scale]);
  useEffect(() => {
    const f = frame.data;
    if (!viewer || !f) return;
    const [attn, units, contrib] = JSON.parse(scales) as [number[], number[], number[]];
    const p = (JSON.parse(answers) as (number | null)[]).map((v) => v ?? 0);
    const values = {
      ...brightness(f, { attn, units, contrib }, { prefix: shape.n_prefix, head, since: change ? (first.data?.units ?? null) : null }),
      probs: p,
    };
    viewer.setFrame(values, (JSON.parse(names) as string[]).map((c, i) => `${Math.round((p[i] ?? 0) * 100)} %  ${c}`));
  }, [viewer, frame.data, first.data, change, head, answers, scales, names, shape.n_prefix]);
  useEffect(() => viewer?.setPicked(neuron), [viewer, neuron]);

  // Playing: the next snapshot as soon as it has been downloaded, two per second at most.
  useEffect(() => {
    for (const s of steps.slice(now + 1, now + 4)) void client.prefetchQuery(frameQuery(s));
  }, [client, frameQuery, now, steps]);
  const ready = frame.data?.step === steps[now];
  useEffect(() => {
    if (!playing || !ready) return;
    const id = setTimeout(() => {
      if (now >= steps.length - 1) setPlaying(false);
      else set({ step: steps[now + 1]! });
    }, 420);
    return () => clearTimeout(id);
  }, [playing, ready, now, steps, set]);

  const arrays = tensors.data;
  const waiting = block !== null && moment !== null && tensors.isPending;
  useEffect(() => {
    if (!viewer || whole || waiting) return;
    const all: Record<string, Matrix> | null = arrays ? { ...arrays } : null;
    if (all?.attn && all.v) all.mixed = mixValues(all.attn, all.v);
    const s = JSON.parse(sizes) as FlowShape;
    viewer.showBlock({ shape: s, arrays: all, name: (slab) => matrixLabel(slab, s.heads) });
    return () => viewer.clear();
  }, [viewer, whole, arrays, waiting, sizes]);
  useEffect(() => viewer?.setHead(head ?? 0), [viewer, head]);
  useEffect(() => viewer?.setStep(op), [viewer, op]);

  const token = (i: number): string => {
    const p = tokenPlace(shape, i);
    return p.kind === "patch" ? t("net.token.patch", { r: p.row, c: p.col }) : t(p.kind === "class" ? "net.token.class" : "net.token.register");
  };
  const describe = (p: Picked): string => {
    const f = frame.data;
    if (!f) return "";
    if (p.kind === "neuron") return t("net.tip.neuron", { b: p.block + 1, j: p.index + 1, v: fmtValue(f.units.data[p.block * shape.units + p.index]!) });
    const [, heads = 1, tokens = 0] = f.attn.shape;
    let v = 0;
    for (let h = head ?? 0; h < (head === null ? heads : head + 1); h++) v += f.attn.data[(p.block * heads + h) * tokens + shape.n_prefix + p.index]!;
    const cols = shape.grid[1]!;
    return t("net.tip.patch", { b: p.block + 1, r: Math.floor(p.index / cols) + 1, c: (p.index % cols) + 1, v: `${((100 * v) / (head === null ? heads : 1)).toFixed(1)} %` });
  };

  const pressed = useRef<{ x: number; y: number } | null>(null);
  const onMove = (e: ReactPointerEvent) => {
    const p = e.buttons ? null : viewer?.point(e.nativeEvent);
    setCell(p?.cell ?? null);
    if (!p || !(p.hit || p.cell)) return setTip(null);
    setTip({ x: p.x, y: p.y, left: p.left, text: p.hit ? describe(p.hit) : p.cell!.value === null ? t("net.notStored") : fmtValue(p.cell!.value) });
  };
  const onUp = (e: ReactPointerEvent) => {
    const from = pressed.current;
    pressed.current = null;
    if (!from || Math.hypot(e.clientX - from.x, e.clientY - from.y) > 4) return;    // it was a turn, not a click
    const hit = viewer?.point(e.nativeEvent)?.hit;
    if (hit?.kind === "neuron") setNeuron({ block: hit.block, index: hit.index });
  };

  if (broken) return <Notice>{t("net.noWebgl")}</Notice>;
  return (
    <div className="on-slab grid overflow-hidden rounded-slab bg-page lg:h-[max(560px,calc(100vh-var(--bars-h)-8rem))] lg:grid-cols-[minmax(0,1fr)_320px] lg:grid-rows-[minmax(0,1fr)]">
      <div className="flex min-h-0 min-w-0 flex-col">
        <div
          ref={mount}
          className="relative h-[56vh] cursor-grab touch-none overflow-hidden active:cursor-grabbing lg:h-auto lg:min-h-0 lg:flex-1"
          onPointerMove={onMove}
          onPointerLeave={() => {
            setTip(null);
            setCell(null);
            viewer?.leave();
          }}
          onPointerDown={(e) => {
            pressed.current = { x: e.clientX, y: e.clientY };
            setTip(null);
          }}
          onPointerUp={onUp}
        >
          {tip && (
            <span
              className="tnum pointer-events-none absolute z-10 rounded-control bg-ink px-2 py-1 text-xs whitespace-nowrap text-page"
              style={{ left: tip.x, top: tip.y, transform: `translate(${tip.left ? "calc(-100% - 12px)" : "14px"}, 14px)` }}
            >
              {tip.text}
            </span>
          )}
          {waiting && <p className="absolute top-4 left-4 m-0 text-ui text-ink-2">{t("status.loading", { what: t("net.block", { n: block + 1 }) })}</p>}
        </div>
        {block === null && (
          <NetTimeline
            index={x}
            sample={sample}
            now={now}
            playing={playing}
            following={live && !params.has("step")}
            live={live}
            onStep={(i) => {
              setPlaying(false);
              set({ step: steps[i]! });
            }}
            onPlay={() => {
              if (playing) return setPlaying(false);
              if (now >= steps.length - 1) set({ step: steps[0]! });
              setPlaying(true);
            }}
            onFollow={() => {
              setPlaying(false);
              set({ step: null });
            }}
          />
        )}
      </div>
      <aside className="flex min-h-0 flex-col gap-5 overflow-y-auto border-t border-rule p-4 lg:border-t-0 lg:border-l">
        {block === null ? (
          <OverviewPanel
            runId={runId}
            index={x}
            sample={sample}
            snap={snap}
            head={head}
            change={change}
            neuron={neuron}
            links={LINKS}
            units={frame.data?.units ?? null}
            onSample={(s) => set({ sample: s })}
            onHead={(h) => set({ head: h === null ? null : h + 1 })}
            onChange={setChange}
            onForget={() => setNeuron(null)}
            onPass={() => viewer?.signal()}
            onRecenter={() => viewer?.recenter()}
            onBlock={(b) => set({ block: b + 1, op: null })}
          />
        ) : (
          <BlockPanel
            index={x}
            block={block}
            sample={sample}
            op={op}
            head={head ?? 0}
            moment={moment}
            hasTensors={!!arrays}
            hasWeights={!!arrays?.w_qkv}
            error={tensors.error}
            cell={cell}
            token={token}
            onSet={set}
          />
        )}
      </aside>
    </div>
  );
}
