import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { Pause, Play } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { useT, type TFunction } from "../../i18n";
import { api, type XrayIndex, type XraySample } from "../../lib/api";
import { SLAB_HEX } from "../../lib/blocks";
import { fmtValue } from "../../lib/charts";
import { cn } from "../../lib/utils";
import {
  cellAt, cellBox, cellOf, clampInt, defaultScale, fmtPlain, fmtShare, frameStat, fmtSmallShare, hasScaleChoice, isTinyShare, isNotComparable, layerMax, layersAvailable, mapRange, meanOf,
  maxOf, nearestQuery, nextBlock, peakOf, pickEpoch, scaleEnds,
  type Grid, type ScaleMode, type XrayLayer,
} from "../../lib/xray";
import { Notice, queryStatus } from "./common";
import { Segmented, Select } from "../ui/primitives";
import { HeatCanvas, ScaleLegend } from "./XrayParts";

/** Milliseconds between two blocks while playing. */
const PLAY_MS = 800;

export interface XrayState {
  epoch: number | null;
  sample: number;
  /** Block and head as the page counts them: from one. */
  block: number;
  head: number;
  layer: XrayLayer;
  /** Chosen colour scale, or null for the one the layer starts with. */
  scale: ScaleMode | null;
  /** Chosen stored query (position in ``query_index``), or null. */
  query: number | null;
}

// The frames of the strip and the heads: the one shown is outlined in white.
const FRAME = "overflow-hidden rounded-[1px] outline-2 outline-offset-1";
const FRAME_ON = "outline-white";
const FRAME_OFF = "outline-transparent hover:outline-white/40";
// Under a map the picture is drawn in grey: its own colours would read as values of the map.
const GHOST = "absolute inset-0 size-full object-cover grayscale [image-rendering:pixelated]";
const QUERY_BOX = "absolute border-2 border-white outline outline-black";

function prefersReducedMotion(): boolean {
  return typeof window !== "undefined" && typeof window.matchMedia === "function" && !!window.matchMedia("(prefers-reduced-motion: reduce)")?.matches;
}

/** The picture the monitor follows beside the map of one block, the heads of that block as small
 * maps, where one patch looks and, below, a strip with the map of every block to move through. Everything of the map comes from one request
 * per (epoch, image); only the patch's attention rows are asked for when a patch is clicked. */
export function XraySamplePanel({
  runId, index, bestEpoch, state, set,
}: { runId: string; index: XrayIndex; bestEpoch: number | null; state: XrayState; set: (u: Partial<Record<keyof XrayState, string | number | null>>) => void }) {
  const t = useT();
  const epochs = index.sample_epochs;
  const epoch = pickEpoch(epochs, state.epoch, bestEpoch);
  const nBlocks = index.blocks.length;
  const nSamples = index.samples.length;
  const sample = clampInt(state.sample, 0, Math.max(0, nSamples - 1), 0);
  const setQuery = useCallback((q: number | null) => set({ query: q }), [set]);
  const [playing, setPlaying] = useState(false);
  const reduced = prefersReducedMotion();

  const data = useQuery({
    queryKey: ["xray-sample", runId, epoch, sample],
    queryFn: () => api.xraySample(runId, epoch ?? 0, sample),
    enabled: epoch != null && nSamples > 0,
    placeholderData: keepPreviousData,
    retry: false,
  });
  const hasAttention = !!data.data?.attn_cls;
  const layers = layersAvailable(hasAttention);
  const layer = layers.includes(state.layer) ? state.layer : "token_norm";
  const block = clampInt(state.block, 1, Math.max(1, nBlocks), nBlocks);
  const scale = state.scale ?? defaultScale(layer, layer === "token_norm" ? (data.data?.token_norm ?? []).map((m) => meanOf(m)) : []);
  const head = clampInt(state.head, 1, Math.max(1, index.heads ?? 1), 1);
  const canQuery = hasAttention && sample < index.attention_rows && index.query_index.length > 0;
  const activeQuery = canQuery && state.query != null && state.query < index.query_index.length ? state.query : null;

  const att = useQuery({
    queryKey: ["xray-attention", runId, epoch, sample, block - 1, head - 1],
    queryFn: () => api.xrayAttention(runId, epoch ?? 0, sample, block - 1, head - 1),
    enabled: activeQuery != null && epoch != null,
    placeholderData: keepPreviousData,
    retry: false,
  });

  // Play moves one block at a time, only after pressing the button, and stops at the last one.
  useEffect(() => {
    if (!playing) return;
    const timer = setTimeout(() => {
      const n = nextBlock(block - 1, nBlocks);
      if (n == null) setPlaying(false);
      else set({ block: n + 1 });
    }, PLAY_MS);
    return () => clearTimeout(timer);
  }, [playing, block, nBlocks, set]);

  const maxima = useMemo(() => {
    const d = data.data;
    return d
      ? { token_norm: layerMax(d.token_norm), token_change: layerMax(d.token_change), attn: layerMax(d.attn_cls), rollout: maxOf(d.rollout) }
      : { token_norm: 0, token_change: 0, attn: 0, rollout: 0 };
  }, [data.data]);

  if (!nSamples || epoch == null) return <Notice>{t("xray.sample.none")}</Notice>;
  const status = queryStatus(data.data ? { isPending: false, error: null } : data, t("xray.what"));
  if (status) return status;
  const d = data.data!;
  const info = index.samples[sample];
  const [gh, gw] = [index.grid[0] ?? 0, index.grid[1] ?? 0];

  // What is drawn: the stored query's attention if one is chosen, else the chosen layer.
  const attMap = activeQuery != null && att.data && att.data.block === block - 1 && att.data.head === head - 1 ? (att.data.maps[activeQuery] as Grid | undefined) : undefined;
  const shown = attMap
    ? { map: attMap, min: 0, max: maxOf(attMap), layer: "query" as const, fixed: false }
    : layerMap(d, layer, block - 1, head - 1, maxima, scale);
  const layerName = t(`xray.layer.${shown.layer}`);
  const peak = peakOf(shown.map);
  // The keys of a query are added up on kh x kw cells, each grouping n x m patches.
  const [kh, kw] = att.data && attMap ? [att.data.keys[0] ?? gh, att.data.keys[1] ?? gw] : [gh, gw];
  const cellN = kh > 0 ? gh / kh : 1;
  const cellM = kw > 0 ? gw / kw : 1;
  const alt = peak
    ? t(shown.layer === "query" ? "xray.mapAltQuery" : "xray.mapAlt", {
        layer: layerName, block, row: peak.row + 1, col: peak.col + 1, value: fmtValue(peak.value), n: cellN, m: cellM,
      })
    : layerName;
  const prefix = d.attn_prefix?.[block - 1]?.[head - 1] ?? null;
  const queryText = t(d.attn_query === "mean" ? "xray.query.mean" : "xray.query.cls");
  const qCell = activeQuery != null ? cellOf(index.query_index[activeQuery] ?? 0, gw) : null;
  const how =
    shown.layer === "query" && qCell
      ? t("xray.how.query", { row: qCell.row + 1, col: qCell.col + 1, head, block, n: cellN, m: cellM })
      : shown.layer === "attn" && prefix == null
        ? t("xray.how.attnNoPrefix", { head, block, query: queryText })
        : shown.layer === "attn" && isTinyShare(prefix)
          ? t("xray.how.attnTiny", { head, block, query: queryText })
          : t(`xray.how.${shown.layer}`, { block, head, query: queryText, prefix: fmtSmallShare(prefix) });

  // The keys of a query are added up on coarser cells only when the key grid is smaller than the maps.
  const keyFactor = index.key_grid.length === 2 && index.key_grid[0]! > 0 && index.key_grid[1]! > 0 ? Math.max(gh / index.key_grid[0]!, gw / index.key_grid[1]!) : 1;
  const header = predictionHeader(t, d.classes, d.label, d.pred, d.probs);

  const onPick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!canQuery) return;
    const r = e.currentTarget.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return;
    const c = cellAt((e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height, gh, gw);
    setQuery(nearestQuery(index.query_index, gw, c.row, c.col));
  };
  const choose = (l: XrayLayer) => set({ layer: l, scale: null, query: null });
  // With a query chosen the map stays on it (for the new head); else the map turns to attention.
  const pickHead = (h: number) => set(activeQuery != null ? { head: h + 1 } : { head: h + 1, layer: "attn", scale: null });
  // The heads are shown where they say something: the attention map, or the map of a patch (they
  // choose the head it reads). Within the block they share one scale, so they compare with each other.
  const showHeads = hasAttention && !!d.attn_cls && (layer === "attn" || activeQuery != null);
  const headsMax = maxOf(d.attn_cls?.[block - 1]);
  const [, headsHi] = scaleEnds(headsMax);

  return (
    <section aria-labelledby="xray-sample" className="flex flex-col gap-5">
      <div className="max-w-2xl">
        <h2 id="xray-sample" className="m-0 text-xl font-semibold tracking-[-0.01em]">{t("xray.sample.title")}</h2>
        <p className="m-0 mt-2 text-base text-ink-2">{t("xray.sample.lead")}</p>
      </div>

      <div className="flex flex-wrap items-end gap-x-6 gap-y-4">
        <label className="flex flex-col gap-1 text-ui text-ink-2">
          {t("xray.epochSample")}
          <Select value={epoch} onChange={(e) => set({ epoch: Number(e.target.value), query: null })}>
            {epochs.map((e) => <option key={e} value={e}>{e}</option>)}
          </Select>
        </label>
        <div role="group" aria-label={t("xray.images")} className="flex flex-wrap gap-2">
          {index.samples.map((s) => (
            <button
              key={s.index}
              type="button"
              aria-label={t("xray.imageN", { n: s.index + 1 })}
              aria-pressed={s.index === sample}
              onClick={() => set({ sample: s.index, query: null })}
              className={cn(
                "size-12 cursor-pointer overflow-hidden rounded-[2px] border-2 bg-surface-2 p-0",
                s.index === sample ? "border-ink" : "border-transparent opacity-70 hover:opacity-100",
              )}
            >
              {s.thumbnail ? <img src={s.thumbnail} alt="" className="block size-full object-cover [image-rendering:pixelated]" /> : <span className="text-xs">{s.index + 1}</span>}
            </button>
          ))}
        </div>
        <Segmented
          label={t("xray.layer")}
          options={layers.map((l) => ({ value: l, label: t(`xray.layer.${l}`) }))}
          value={layer}
          onChange={choose}
        />
        {hasScaleChoice(layer, activeQuery != null) && (
          <Segmented
            label={t("xray.scale")}
            options={[
              { value: "common" as const, label: t("xray.scale.common") },
              { value: "own" as const, label: t("xray.scale.own") },
            ]}
            value={scale}
            onChange={(v) => set({ scale: v })}
          />
        )}
      </div>

      <div className="rounded-slab bg-slab text-slab-ink">
        <p className="m-0 border-b border-white/15 px-4 py-2.5 text-ui sm:px-5">{t("xray.imageN", { n: sample + 1 })}. {header}</p>
        <div className="grid gap-x-5 gap-y-5 p-4 sm:p-5 md:grid-cols-2 xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)_19rem]">
          <figure className="m-0 flex flex-col gap-2">
            <div onClick={onPick} className={cn("relative aspect-square w-full overflow-hidden rounded-image bg-white/[0.06]", canQuery && "cursor-crosshair")}>
              {info?.thumbnail ? (
                <img src={info.thumbnail} alt={t("xray.thumbAlt", { n: sample + 1 })} className="absolute inset-0 size-full object-cover [image-rendering:pixelated]" />
              ) : (
                <p className="m-0 p-4 text-xs text-slab-ink-2">{t("xray.noThumb")}</p>
              )}
              {qCell && <span aria-hidden className={QUERY_BOX} style={boxStyle(cellBox(qCell.row, qCell.col, gh, gw))} />}
            </div>
            <figcaption className="text-xs text-slab-ink-2">{t("xray.stage.image")}</figcaption>
          </figure>
          <figure className="m-0 flex flex-col gap-2">
            <div onClick={onPick} className={cn("relative aspect-square w-full overflow-hidden rounded-image bg-white/[0.06]", canQuery && "cursor-crosshair")}>
              {info?.thumbnail && <img src={info.thumbnail} alt="" className={GHOST} />}
              <HeatCanvas map={shown.map} min={shown.min} max={shown.max} stops={SLAB_HEX} label={alt} alpha={0.96} floor={0.75} className="absolute inset-0 size-full" />
              {qCell && <span aria-hidden className={QUERY_BOX} style={boxStyle(cellBox(qCell.row, qCell.col, gh, gw))} />}
            </div>
            <figcaption className="flex flex-col gap-1.5">
              <ScaleLegend
                stops={SLAB_HEX}
                max={shown.max}
                min={shown.min}
                text={(lo, hi) => t(shown.fixed ? "xray.legend.fixed" : "xray.legend.own", { min: lo, max: hi })}
              />
              {shown.layer === "token_change" && isNotComparable(shown.map) && (
                <p className="m-0 text-xs text-slab-ink-2">{t("xray.notComparable")}</p>
              )}
            </figcaption>
          </figure>

          <div className="flex min-w-0 flex-col gap-4 md:col-span-2 xl:col-span-1">
            <p className="m-0 max-w-prose text-ui text-slab-ink">{how}</p>
            {showHeads && d.attn_cls ? (
              <div className="flex flex-col gap-2">
                <h3 className="m-0 text-ui font-semibold text-slab-ink">{t("xray.heads", { n: block })}</h3>
                <ul className="m-0 grid list-none grid-cols-[repeat(auto-fill,minmax(56px,1fr))] gap-1 p-0 xl:grid-cols-4">
                  {(d.attn_cls[block - 1] ?? []).map((m, h) => (
                    <li key={h}>
                      <button
                        type="button"
                        aria-label={t("xray.headAria", { head: h + 1, block })}
                        aria-pressed={h + 1 === head}
                        onClick={() => pickHead(h)}
                        className={cn("block w-full cursor-pointer p-0", FRAME, h + 1 === head ? FRAME_ON : FRAME_OFF)}
                      >
                        <HeatCanvas map={m} max={headsMax} stops={SLAB_HEX} label="" alpha={1} floor={1} className="aspect-square w-full" />
                      </button>
                    </li>
                  ))}
                </ul>
                <p className="m-0 text-xs text-slab-ink-2">{t("xray.headsNote", { max: headsHi })}</p>
              </div>
            ) : !hasAttention ? (
              <p className="m-0 text-ui text-slab-ink-2">{t("xray.noAttention")}</p>
            ) : null}

            {hasAttention && (
              <div className="flex flex-col gap-2">
                {canQuery ? (
                  <>
                    <label className="flex flex-col gap-1 text-ui text-slab-ink-2">
                      {t("xray.query")}
                      <select
                        value={activeQuery ?? ""}
                        onChange={(e) => setQuery(e.target.value === "" ? null : Number(e.target.value))}
                        className="h-8 w-full max-w-64 rounded-control border border-white/30 bg-slab px-2 text-ui text-slab-ink"
                      >
                        <option value="">{t("xray.query.none")}</option>
                        {index.query_index.map((idx, q) => {
                          const c = cellOf(idx, gw);
                          return <option key={idx} value={q}>{t("xray.query.option", { row: c.row + 1, col: c.col + 1 })}</option>;
                        })}
                      </select>
                    </label>
                    <p className="m-0 text-xs text-slab-ink-2">
                      {qCell ? t("xray.query.nearest", { row: qCell.row + 1, col: qCell.col + 1 }) : t("xray.query.hint")}
                    </p>
                    {activeQuery != null && (
                      <button
                        type="button"
                        onClick={() => setQuery(null)}
                        className="h-8 w-fit cursor-pointer rounded-control border border-white/30 px-2.5 text-ui text-slab-ink hover:bg-white/10"
                      >
                        {t("xray.query.clear")}
                      </button>
                    )}
                    {activeQuery != null && att.error && <p className="m-0 text-xs text-slab-ink-2">{att.error.message}</p>}
                  </>
                ) : (
                  <p className="m-0 text-xs text-slab-ink-2">
                    {index.attention_rows > 0 ? t("xray.query.few", { n: index.attention_rows }) : t("xray.query.noRows")}
                  </p>
                )}
              </div>
            )}
            {/* The index does not say which blocks were repeated to fit the grid; only the networks that
                shrink the image (Swin, ResNet) lack standard attention, so the note goes with that. */}
            {!hasAttention && <p className="m-0 text-xs text-slab-ink-2">{t("xray.gridNote", { h: gh, w: gw })}</p>}
            {keyFactor > 1 && (
              <p className="m-0 text-xs text-slab-ink-2">
                {t("xray.gridKeys", { kh: index.key_grid[0]!, kw: index.key_grid[1]!, n: gh / index.key_grid[0]!, m: gw / index.key_grid[1]! })}
              </p>
            )}
          </div>
        </div>

        <div className="flex flex-col gap-2 border-t border-white/15 p-4 sm:p-5">
          <div className="flex items-center gap-3">
            <button
              type="button"
              disabled={!playing && (reduced || layer === "rollout")}
              onClick={() => {
                if (playing) setPlaying(false);
                else {
                  if (block >= nBlocks) set({ block: 1 });
                  setPlaying(true);
                }
              }}
              aria-label={t(playing ? "xray.pause" : "xray.play")}
              className="inline-flex size-8 shrink-0 cursor-pointer items-center justify-center rounded-control border border-white/30 text-slab-ink hover:bg-white/10 disabled:cursor-not-allowed disabled:opacity-40"
            >
              {playing ? <Pause className="size-4" aria-hidden /> : <Play className="size-4" aria-hidden />}
            </button>
            <p className="m-0 text-ui text-slab-ink-2">
              {t("xray.depth")}: <span className="text-slab-ink">{t("xray.depthValue", { n: block, total: nBlocks, name: index.blocks[block - 1] ?? "" })}</span>
            </p>
          </div>
          <div className="overflow-x-auto">
            <div className="p-[3px]" style={{ minWidth: nBlocks * 46 }}>
              {layer !== "rollout" && (
                <ol className="m-0 grid list-none gap-1 p-0" style={{ gridTemplateColumns: `repeat(${nBlocks}, minmax(0, 1fr))` }}>
                  {index.blocks.map((name, b) => {
                    const m = layerMap(d, layer, b, head - 1, maxima, scale);
                    const stat = frameStat(m.layer, m.map);
                    const on = b + 1 === block;
                    return (
                      <li key={name}>
                        <button
                          type="button"
                          aria-label={t("xray.frame", { n: b + 1 })}
                          aria-pressed={on}
                          onClick={() => { setPlaying(false); set({ block: b + 1 }); }}
                          className="block w-full cursor-pointer p-0 text-center"
                        >
                          <span className={cn("relative block aspect-square w-full bg-white/[0.06]", FRAME, on ? FRAME_ON : FRAME_OFF)}>
                            {info?.thumbnail && <img src={info.thumbnail} alt="" className={GHOST} />}
                            <HeatCanvas map={m.map} min={m.min} max={m.max} stops={SLAB_HEX} label="" alpha={0.96} floor={0.75} className="absolute inset-0 size-full" />
                          </span>
                          <span className={cn("mt-1 block text-xs leading-4", on ? "font-semibold text-slab-ink" : "text-slab-ink-2")}>{b + 1}</span>
                          <span className="tnum block truncate text-[11px] leading-4 text-slab-ink-2">{stat == null ? "-" : fmtPlain(stat)}</span>
                        </button>
                      </li>
                    );
                  })}
                </ol>
              )}
              <input
                type="range"
                min={1}
                max={nBlocks}
                step={1}
                value={block}
                disabled={layer === "rollout" && activeQuery == null}
                aria-label={t("xray.depth")}
                aria-valuetext={t("xray.depthValue", { n: block, total: nBlocks, name: index.blocks[block - 1] ?? "" })}
                onChange={(e) => { setPlaying(false); set({ block: Number(e.target.value) }); }}
                // The ends of the track fall under the middle of the first and last frames.
                style={{ marginInline: `calc(${50 / nBlocks}% - 8px)`, width: `calc(${100 - 100 / nBlocks}% + 16px)` }}
                className="mt-1 block accent-white"
              />
            </div>
          </div>
          <p className="m-0 text-xs text-slab-ink-2">
            {layer === "rollout" && activeQuery == null ? t("xray.rolloutDepth") : layer !== "rollout" ? t(layer === "attn" ? "xray.strip.attn" : "xray.strip.tokens", { layer: t(`xray.layer.${layer}`), head }) : ""}
            {reduced && <> {t("xray.playOff")}</>}
          </p>
        </div>
      </div>
    </section>
  );
}

/** The header of the picture: the true classes and what the model predicted, with the probability of
 * each predicted class. It tells apart "no probabilities stored" from "no class passes the
 * threshold" (multilabel and binary tasks can predict none). */
function predictionHeader(t: TFunction, classes: string[], label: number[], pred: number[], probs: number[]): string {
  const name = (c: number) => classes[c] ?? String(c);
  const trueText = label.length ? label.map(name).join(", ") : "-";
  if (!probs.length) return t("xray.header.noPred", { label: trueText });
  if (!pred.length) {
    const top = probs.indexOf(Math.max(...probs));
    return t("xray.header.none", { label: trueText, top: name(top), prob: fmtShare(probs[top]) });
  }
  return t("xray.header.pred", { label: trueText, pred: pred.map((c) => `${name(c)} (${fmtShare(probs[c])})`).join(", ") });
}

function boxStyle(b: ReturnType<typeof cellBox>) {
  return { left: `${b.left}%`, top: `${b.top}%`, width: `${b.width}%`, height: `${b.height}%` };
}

/** The map of ``layer`` at a block and head, with its scale: 0 to the maximum over every block when
 * it is the common one, the range of the map itself when it is its own. The rollout has no common
 * scale (it does not change with the depth). */
function layerMap(
  d: XraySample, layer: XrayLayer, block: number, head: number,
  max: { token_norm: number; token_change: number; attn: number; rollout: number }, mode: ScaleMode,
): { map: Grid; min: number; max: number; layer: XrayLayer; fixed: boolean } {
  const own = (map: Grid, l: XrayLayer) => ({ map, ...mapRange(map), layer: l, fixed: false });
  const common = (map: Grid, m: number, l: XrayLayer) => ({ map, min: 0, max: m, layer: l, fixed: true });
  if (layer === "attn" && d.attn_cls) {
    const map = d.attn_cls[block]?.[head] ?? [];
    return mode === "own" ? own(map, layer) : common(map, max.attn, layer);
  }
  if (layer === "rollout" && d.rollout) return own(d.rollout, layer);
  const change = layer === "token_change";
  const map = (change ? d.token_change : d.token_norm)[block] ?? [];
  const l = change ? layer : "token_norm";
  return mode === "own" ? own(map, l) : common(map, change ? max.token_change : max.token_norm, l);
}
