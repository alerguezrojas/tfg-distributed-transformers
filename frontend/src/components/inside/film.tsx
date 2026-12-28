import { Pause, Play } from "lucide-react";
import { useCallback, useEffect, useRef, useState, type PointerEvent as ReactPointerEvent, type ReactNode } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { t as tr, useT } from "../../i18n";
import { chosenRow, groupName, groupOf, legend, type CloudColour, type Frame, type Images, type LegendRow } from "../../lib/cloud3d/data";
import { sampleImageUrl } from "../../lib/errorsApi";
import { cn } from "../../lib/utils";
import { Button, Fold, Segmented } from "../ui/primitives";
import type { CloudParam } from "./cloudParams";
import { Notice } from "./common";
import { Curve, Group } from "./slab";

/** What the 3D views of the followed images share: the canvas and the panel beside it, the epochs that play, the
 * legend and the image that is followed. Each view brings its scene and what it has to say. */

const STEP_MS = 1100;                                     // an epoch on screen while it plays

/** With a space that does not break the line. */
export const percent = (v: number): string => `${Math.round(100 * v)}\u00a0%`;
export const epochName = (e: number): string => (e === 0 ? tr("film.start") : tr("cloud.epoch", { e }));

export interface Hit {
  index: number;
  x: number;
  y: number;
  left: boolean;
}

/** What a scene has to know how to do. */
export interface FilmScene {
  setEpoch(i: number): void;
  setSelected(i: number | null): void;
  pick(e: PointerEvent): Hit | null;
  recenter(): void;
  dispose(): void;
}

/** The canvas, for as long as its element is on the page. ``broken``: this browser has no WebGL. */
export function useScene<S extends FilmScene>(Scene: new (host: HTMLElement, label: string) => S, label: string) {
  const [scene, setScene] = useState<S | null>(null);
  const [broken, setBroken] = useState(false);
  const mount = useCallback(
    (el: HTMLDivElement | null) => {
      if (!el) return;
      let s: S;
      try {
        s = new Scene(el, label);
      } catch {
        setBroken(true);
        return;
      }
      setScene(s);
      return () => s.dispose();
    },
    [Scene, label],
  );
  return { mount, scene, broken };
}

/** Which epoch, colour and image are on screen. All of it is in the address. */
export function useFilm<F extends Frame>(c: Images<F>, pos: number[], scene: FilmScene | null) {
  const [params, setParams] = useSearchParams();
  const set = useCallback(
    (updates: Partial<Record<CloudParam | "layer", string | number | null>>) =>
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
  const at = params.has("epoch") ? c.frames.findIndex((f) => f.epoch === Number(params.get("epoch"))) : -1;
  const now = at < 0 ? c.frames.length - 1 : at;             // without an epoch: the latest one
  const frame = c.frames[now]!;
  const asked = params.get("by");
  const by: CloudColour = asked === "outcome" || (asked === "pred" && c.single) ? asked : "true";
  // With several labels per image there is no colour for all of them: one class at a time, the most common first.
  const rows = legend(c, frame, by);
  const only = chosenRow(rows, params.get("only")) ?? (c.single || by === "outcome" ? null : (rows[0]?.key ?? null));
  const chosen = pos.findIndex((p) => String(p) === params.get("pos"));
  const picked = chosen < 0 ? null : chosen;

  const [playing, setPlaying] = useState(false);
  useEffect(() => scene?.setEpoch(now), [scene, c, now]);
  useEffect(() => scene?.setSelected(picked), [scene, c, picked]);
  useEffect(() => {
    if (!playing) return;
    const id = setTimeout(() => {
      if (now >= c.frames.length - 1) setPlaying(false);
      else set({ epoch: c.frames[now + 1]!.epoch });
    }, STEP_MS);
    return () => clearTimeout(id);
  }, [playing, now, c, set]);

  const go = (i: number) => {
    setPlaying(false);
    set({ epoch: c.frames[i]!.epoch });
  };
  const play = () => {
    if (playing) return setPlaying(false);
    if (now >= c.frames.length - 1) set({ epoch: c.frames[0]!.epoch });
    setPlaying(true);
  };
  return { c, pos, set, params, now, frame, by, rows, only, picked, playing, go, play };
}
export type Film<F extends Frame = Frame> = ReturnType<typeof useFilm<F>>;

/** The canvas with the epochs under it, and the panel beside. ``measure``: the figure that sums up each epoch. */
export function FilmView<F extends Frame>({ runId, film, measure, tip, children, ...stage }: Stage & {
  runId: string;
  film: Film<F>;
  measure: { name: string; values: number[] };
  /** One more line about the image under the pointer. */
  tip?: (i: number) => string;
  children: ReactNode;
}) {
  const t = useT();
  const { c, pos, frame, set } = film;
  return (
    <SlabView
      {...stage} imageOf={(i) => sampleImageUrl(runId, pos[i]!, "tissue", null, 96)} onPick={(i) => set({ pos: i === null ? null : pos[i]! })}
      tip={(i) => [trueText(c, i), c.single && t("emb.tipPred", { name: groupName(c, frame.pred[i]!) }), tip?.(i)]}
      below={c.frames.length > 1 && <Timeline film={film} measure={measure} />}
    >
      {children}
    </SlabView>
  );
}

interface Stage {
  mount: (el: HTMLDivElement | null) => void | (() => void);
  scene: Pick<FilmScene, "pick"> | null;
  broken: boolean;
}

/** A canvas of images that can be pointed at and pressed, and the panel beside it. */
export function SlabView({ mount, scene, broken, imageOf, tip: linesOf, onPick, below, children }: Stage & {
  imageOf: (i: number) => string;
  /** What is said of the image under the pointer; the first line is its name. */
  tip: (i: number) => (string | false | undefined)[];
  /** ``null``: the ground was pressed. */
  onPick: (i: number | null) => void;
  below?: ReactNode;
  children: ReactNode;
}) {
  const t = useT();
  const [tip, setTip] = useState<Hit | null>(null);
  const pressed = useRef<{ x: number; y: number } | null>(null);
  const onUp = (e: ReactPointerEvent) => {
    const from = pressed.current;
    pressed.current = null;
    if (!from || Math.hypot(e.clientX - from.x, e.clientY - from.y) > 4) return;    // it was a turn, not a click
    onPick(scene?.pick(e.nativeEvent)?.index ?? null);
  };
  if (broken) return <Notice>{t("net.noWebgl")}</Notice>;
  return (
    <div className="on-slab grid overflow-hidden rounded-slab bg-page lg:h-[max(560px,calc(100vh-var(--bars-h)-8rem))] lg:grid-cols-[minmax(0,1fr)_320px] lg:grid-rows-[minmax(0,1fr)]">
      <div className="flex min-h-0 min-w-0 flex-col">
        <div
          ref={mount}
          className="relative h-[52vh] cursor-grab touch-none overflow-hidden active:cursor-grabbing lg:h-auto lg:min-h-0 lg:flex-1"
          onPointerMove={(e) => setTip(e.buttons ? null : (scene?.pick(e.nativeEvent) ?? null))}
          onPointerLeave={() => setTip(null)}
          onPointerDown={(e) => {
            pressed.current = { x: e.clientX, y: e.clientY };
            setTip(null);
          }}
          onPointerUp={onUp}
        >
          {tip && (
            <span
              className="pointer-events-none absolute z-10 flex items-center gap-2 rounded-control bg-ink p-1.5 pr-2.5 text-xs text-page"
              style={{ left: tip.x, top: tip.y, transform: `translate(${tip.left ? "calc(-100% - 12px)" : "14px"}, 14px)` }}
            >
              <img src={imageOf(tip.index)} alt="" className="size-14 rounded-sm object-cover" />
              <span className="flex max-w-44 flex-col">
                {linesOf(tip.index).filter(Boolean).map((line, i) => <span key={i} className={i ? undefined : "font-medium"}>{line}</span>)}
              </span>
            </span>
          )}
        </div>
        {below}
      </div>
      <aside className="flex min-h-0 flex-col gap-5 overflow-y-auto border-t border-rule p-4 lg:border-t-0 lg:border-l">{children}</aside>
    </div>
  );
}

export const trueText = (c: Images, i: number): string => (c.single ? groupName(c, groupOf(c, i)) : c.labels[i]!.map((g) => c.groups[g]).join(", ") || tr("emb.noLabel"));

function Timeline<F extends Frame>({ film, measure }: { film: Film<F>; measure: { name: string; values: number[] } }) {
  const t = useT();
  const { c, now, playing } = film;
  const where = epochName(c.frames[now]!.epoch);
  return (
    <div className="flex flex-wrap items-end gap-x-5 gap-y-2 border-t border-rule px-4 py-3">
      <Button onClick={film.play} className="min-w-44 justify-center">
        {playing ? <Pause size={15} aria-hidden /> : <Play size={15} aria-hidden />}
        {t(playing ? "net.pause" : "net.play")}
      </Button>
      <div className="flex min-w-64 flex-1 flex-col gap-1">
        <p className="tnum m-0 flex flex-wrap justify-between gap-x-6 text-ui">
          <span>{where}</span>
          <span className="text-ink-2">
            {measure.name}: <span className="text-ink">{percent(measure.values[now]!)}</span>
          </span>
        </p>
        {/* The thumb of the range is 16 px wide: half of it on each side keeps the curve under it. */}
        <Curve values={measure.values} now={now} max={Math.max(...measure.values)} min={Math.min(...measure.values)} className="mx-2 h-8" />
        <input
          type="range" aria-label={t("chart.epoch")} aria-valuetext={where} min={0} max={c.frames.length - 1} value={now}
          onChange={(e) => film.go(Number(e.target.value))}
          className="m-0 h-4 w-full cursor-pointer accent-accent"
        />
      </div>
    </div>
  );
}

/** What the colours mean; a row chosen stands out alone. */
export function Colours<F extends Frame>({ film }: { film: Film<F> }) {
  const t = useT();
  const { c, rows, by, only, set } = film;
  const nameOf = (r: LegendRow) => (by === "outcome" ? t(r.key ? "emb.right" : "emb.wrong") : groupName(c, r.key));
  return (
    <Group title={t("emb.colourBy")}>
      <Segmented
        label={t("emb.colourBy")}
        options={[
          { value: "true" as const, label: t("cloud.byTrue") },
          ...(c.single ? [{ value: "pred" as const, label: t("cloud.byPred") }] : []),
          { value: "outcome" as const, label: t("emb.byOutcome") },
        ]}
        value={by}
        onChange={(v) => set({ by: v === "true" ? null : v, only: null })}
      />
      <Legend rows={rows} only={only} nameOf={nameOf} onOnly={(key) => set({ only: key })} />
      <p className="m-0 text-xs text-ink-2">{t(c.single || by === "outcome" ? "cloud.legendHint" : "cloud.legendHintMulti")}</p>
      {by === "outcome" && !c.single && <p className="m-0 text-xs text-ink-2">{t("cloud.rightMulti")}</p>}
    </Group>
  );
}

export function Legend({ rows, only, nameOf, onOnly }: { rows: LegendRow[]; only: number | null; nameOf: (r: LegendRow) => string; onOnly: (key: number | null) => void }) {
  return (
    <ul className="m-0 flex list-none flex-col p-0 text-ui">
      {rows.map((r) => {
        const name = nameOf(r);
        return (
          <li key={r.key}>
            <button
              type="button" aria-pressed={only === r.key} onClick={() => onOnly(only === r.key ? null : r.key)}
              className={cn("flex w-full cursor-pointer items-center gap-2 py-0.5 text-left hover:text-ink", only === null || only === r.key ? "text-ink" : "text-ink-2")}
            >
              <span aria-hidden className={cn("size-2.5 shrink-0 rounded-full", only !== null && only !== r.key && "opacity-30")} style={{ background: r.colour }} />
              <span className="min-w-0 flex-1 truncate" title={name}>{name}</span>
              <span className="tnum text-ink-2">{r.count}</span>
            </button>
          </li>
        );
      })}
    </ul>
  );
}

/** The image that is followed: its picture, its class and, in ``children``, what the view says of it. */
export function Picked<F extends Frame>({ runId, film, children }: { runId: string; film: Film<F>; children?: ReactNode }) {
  const t = useT();
  const { c, frame, picked } = film;
  if (picked === null) return null;
  const pos = film.pos[picked]!;
  return (
    <Group title={t("cloud.picked")}>
      <div className="flex gap-3">
        <img src={sampleImageUrl(runId, pos, "tissue", null, 192)} alt={trueText(c, picked)} className="size-24 shrink-0 rounded-image object-cover" />
        <dl className="m-0 flex min-w-0 flex-col gap-1 text-ui [&_dd]:m-0 [&_dt]:text-ink-2">
          <div><dt>{t("cloud.byTrue")}</dt><dd>{trueText(c, picked)}</dd></div>
          {c.single && <div><dt>{t("cloud.byPred")}</dt><dd>{groupName(c, frame.pred[picked]!)}</dd></div>}
          {children}
        </dl>
      </div>
      <div className="flex flex-wrap items-center gap-3 text-ui">
        {/* The page of errors has no epoch 0: it opens on its own. */}
        <Link to={`../errors?view=samples${frame.epoch ? `&epoch=${frame.epoch}` : ""}&pos=${pos}`}>{t("cloud.open")}</Link>
        <button type="button" onClick={() => film.set({ pos: null })} className="cursor-pointer text-ink-2 hover:text-ink">{t("cloud.leave")}</button>
      </div>
    </Group>
  );
}

/** A handful of images to follow. */
export function Thumbs<F extends Frame>({ runId, film, list, nameOf }: { runId: string; film: Film<F>; list: number[]; nameOf?: (i: number) => string }) {
  const { c, pos, picked, set } = film;
  return (
    <ThumbGrid
      list={list} picked={picked} imageOf={(i) => sampleImageUrl(runId, pos[i]!, "tissue", null, 96)} numberOf={(i) => pos[i]!}
      nameOf={nameOf ?? ((i) => trueText(c, i))} onPick={(i) => set({ pos: pos[i]! })}
    />
  );
}

export function ThumbGrid({ list, picked, imageOf, nameOf, numberOf, onPick }: {
  list: number[];
  picked: number | null;
  imageOf: (i: number) => string;
  nameOf: (i: number) => string;
  numberOf: (i: number) => number;
  onPick: (i: number) => void;
}) {
  return (
    <div className="grid grid-cols-4 gap-1.5">
      {list.map((i) => (
        <button
          key={i} type="button" aria-pressed={picked === i} aria-label={`#${numberOf(i)}: ${nameOf(i)}`} title={nameOf(i)} onClick={() => onPick(i)}
          className={cn("aspect-square cursor-pointer overflow-hidden border-2 p-0", picked === i ? "border-ink" : "border-transparent hover:border-ink-2")}
        >
          <img src={imageOf(i)} alt="" loading="lazy" className="block size-full object-cover" />
        </button>
      ))}
    </div>
  );
}

/** The end of every panel: back to the first view, how to read it and what the server warns of. */
export function PanelEnd({ scene, notes, onCentre, children }: { scene: FilmScene | null; notes?: string[]; onCentre?: () => void; children: ReactNode }) {
  const t = useT();
  return (
    <div className="flex flex-col gap-3">
      <Button
        className="self-start"
        onClick={() => {
          onCentre?.();
          scene?.recenter();
        }}
      >
        {t("net.recenter")}
      </Button>
      <Fold summary={t("howto.prefix")}>
        <p className="m-0 text-ink-2">{children}</p>
      </Fold>
      {notes?.map((n) => <p key={n} className="m-0 text-ui text-ink-2">{n}</p>)}
    </div>
  );
}
