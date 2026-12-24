import { useQuery } from "@tanstack/react-query";
import { Pause, Play } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { t as tr, useT } from "../../i18n";
import { api, type CloudView } from "../../lib/api";
import { chosenRow, groupOf, legend, paint, readCloud, strangers, type Cloud, type CloudColour, type CloudFrame, type LegendRow } from "../../lib/cloud3d/data";
import { CloudScene } from "../../lib/cloud3d/scene";
import { sampleImageUrl } from "../../lib/errorsApi";
import { useLiveMs } from "../../lib/live";
import { cn } from "../../lib/utils";
import { Button, Fold, Segmented } from "../ui/primitives";
import type { CloudParam } from "./cloudParams";
import { Notice, queryStatus } from "./common";
import { Curve, Group } from "./slab";

const STEP_MS = 1100;                                     // an epoch on screen while it plays
const STRANGERS = 8;

const percent = (v: number): string => `${Math.round(100 * v)} %`;

function groupName(c: Pick<Cloud, "groups" | "binary">, g: number): string {
  const classes = c.groups.length - 2;
  if (c.binary && g > classes) return tr("cloud.not", { name: c.groups[0]! });
  return g < classes ? c.groups[g]! : tr(g === classes ? "emb.multiple" : "emb.noLabel");
}

/** The images the monitor follows as a cloud that moves while the model trains (docs/diseno_nube.md): the
 * more alike two of them are for the model, the closer they are. */
export function Cloud3D({ runId }: { runId: string }) {
  const t = useT();
  const live = useLiveMs(runId);
  const q = useQuery({ queryKey: ["cloud", runId], queryFn: () => api.cloud(runId), refetchInterval: live });
  const status = queryStatus(q, t("cloud.what"));
  if (status) return status;
  if (!q.data!.available || !q.data!.epochs?.length) return <Notice>{q.data!.reason ?? t("emb.empty")}</Notice>;
  return <View runId={runId} data={q.data!} />;
}

/** The canvas, for as long as its element is on the page. ``broken``: this browser has no WebGL. */
function useScene(label: string) {
  const [scene, setScene] = useState<CloudScene | null>(null);
  const [broken, setBroken] = useState(false);
  const mount = useCallback(
    (el: HTMLDivElement | null) => {
      if (!el) return;
      let s: CloudScene;
      try {
        s = new CloudScene(el, label);
      } catch {
        setBroken(true);
        return;
      }
      setScene(s);
      return () => s.dispose();
    },
    [label],
  );
  return { mount, scene, broken };
}

function View({ runId, data }: { runId: string; data: CloudView }) {
  const t = useT();
  const [params, setParams] = useSearchParams();
  const set = useCallback(
    (updates: Partial<Record<CloudParam, string | number | null>>) =>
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
  const c = useMemo(() => readCloud(data), [data]);
  const at = params.has("epoch") ? c.frames.findIndex((f) => f.epoch === Number(params.get("epoch"))) : -1;
  const now = at < 0 ? c.frames.length - 1 : at;             // without an epoch: the latest one
  const frame = c.frames[now]!;
  const asked = params.get("by");
  const by: CloudColour = asked === "outcome" || (asked === "pred" && c.single) ? asked : "true";
  // With several labels per image there is no colour for all of them: one class at a time, the most common first.
  const rows = legend(c, frame, by);
  const only = chosenRow(rows, params.get("only")) ?? (c.single || by === "outcome" ? null : (rows[0]?.key ?? null));
  const chosen = data.pos!.findIndex((p) => String(p) === params.get("pos"));
  const picked = chosen < 0 ? null : chosen;

  const [playing, setPlaying] = useState(false);
  const [tip, setTip] = useState<{ x: number; y: number; left: boolean; index: number } | null>(null);
  const { mount, scene, broken } = useScene(t("cloud.aria"));

  useEffect(() => scene?.setFrames(c.frames.map((f) => f.xyz)), [scene, c]);
  useEffect(() => scene?.setEpoch(now), [scene, c, now]);
  useEffect(() => {
    const { colours, lit } = paint(c, frame, by, only);
    scene?.setLook(colours, lit);
  }, [scene, c, frame, by, only]);
  useEffect(() => scene?.setSelected(picked), [scene, c, picked]);
  useEffect(() => scene?.spin(playing), [scene, playing]);

  useEffect(() => {
    if (!playing) return;
    const id = setTimeout(() => {
      if (now >= c.frames.length - 1) setPlaying(false);
      else set({ epoch: c.frames[now + 1]!.epoch });
    }, STEP_MS);
    return () => clearTimeout(id);
  }, [playing, now, c, set]);

  const pressed = useRef<{ x: number; y: number } | null>(null);
  const onUp = (e: ReactPointerEvent) => {
    const from = pressed.current;
    pressed.current = null;
    if (!from || Math.hypot(e.clientX - from.x, e.clientY - from.y) > 4) return;    // it was a turn, not a click
    const hit = scene?.pick(e.nativeEvent);
    set({ pos: hit ? data.pos![hit.index]! : null });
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
              <img src={sampleImageUrl(runId, data.pos![tip.index]!, "tissue", null, 96)} alt="" className="size-14 rounded-sm object-cover" />
              <span className="flex max-w-44 flex-col">
                <span className="font-medium">{trueText(c, tip.index)}</span>
                {c.single && <span>{t("emb.tipPred", { name: groupName(c, frame.pred[tip.index]!) })}</span>}
              </span>
            </span>
          )}
        </div>
        <Timeline
          c={c} now={now} playing={playing}
          onEpoch={(i) => {
            setPlaying(false);
            set({ epoch: c.frames[i]!.epoch });
          }}
          onPlay={() => {
            if (playing) return setPlaying(false);
            if (now >= c.frames.length - 1) set({ epoch: c.frames[0]!.epoch });
            setPlaying(true);
          }}
        />
      </div>
      <aside className="flex min-h-0 flex-col gap-5 overflow-y-auto border-t border-rule p-4 lg:border-t-0 lg:border-l">
        {picked !== null && <Picked runId={runId} c={c} frame={frame} index={picked} pos={data.pos![picked]!} onClose={() => set({ pos: null })} />}
        <Order c={c} now={now} k={data.k!} chance={data.chance ?? null} />
        <Colours c={c} rows={rows} by={by} only={only} onBy={(v) => set({ by: v === "true" ? null : v, only: null })} onOnly={(v) => set({ only: v })} />
        {frame.mixed.length > 0 && (
          <Group title={t("cloud.mixed")}>
            <ul className="m-0 flex list-none flex-col gap-1.5 p-0 text-ui">
              {frame.mixed.map((m) => (
                <li key={m.group} className="flex justify-between gap-3">
                  <span className="flex min-w-0 flex-col">
                    {t("cloud.mixedRow", { a: groupName(c, m.group), b: groupName(c, m.other) })}
                    <span className="tnum text-ink-2">{t("cloud.mixedChance", { chance: percent(m.chance) })}</span>
                  </span>
                  <span className="tnum whitespace-nowrap">{percent(m.share)}</span>
                </li>
              ))}
            </ul>
            <p className="m-0 text-xs text-ink-2">{t("cloud.mixedNote")}</p>
          </Group>
        )}
        <Strangers runId={runId} c={c} now={now} pos={data.pos!} picked={picked} onPick={(i) => set({ pos: data.pos![i]! })} />
        <div className="flex flex-col gap-3">
          <Button className="self-start" onClick={() => scene?.recenter()}>{t("net.recenter")}</Button>
          <Fold summary={t("howto.prefix")}>
            <p className="m-0 text-ink-2">{t("cloud.how", { kept: percent(frame.kept) })}</p>
          </Fold>
          {data.notes?.map((n) => <p key={n} className="m-0 text-ui text-ink-2">{n}</p>)}
        </div>
      </aside>
    </div>
  );
}

const trueText = (c: Cloud, i: number): string => (c.single ? groupName(c, groupOf(c, i)) : c.labels[i]!.map((g) => c.groups[g]).join(", ") || tr("emb.noLabel"));

function Timeline({ c, now, playing, onEpoch, onPlay }: { c: Cloud; now: number; playing: boolean; onEpoch: (i: number) => void; onPlay: () => void }) {
  const t = useT();
  const where = t("cloud.epoch", { e: c.frames[now]!.epoch });
  return (
    <div className="flex flex-wrap items-end gap-x-5 gap-y-2 border-t border-rule px-4 py-3">
      <Button onClick={onPlay} disabled={c.frames.length < 2} className="min-w-44 justify-center">
        {playing ? <Pause size={15} aria-hidden /> : <Play size={15} aria-hidden />}
        {t(playing ? "net.pause" : "net.play")}
      </Button>
      <div className="flex min-w-64 flex-1 flex-col gap-1">
        <p className="tnum m-0 flex flex-wrap justify-between gap-x-6 text-ui">
          <span>{where}</span>
          <span className="text-ink-2">
            {t(c.single ? "cloud.score" : "cloud.scoreMulti")}: <span className="text-ink">{percent(c.frames[now]!.score)}</span>
          </span>
        </p>
        {/* The thumb of the range is 16 px wide: half of it on each side keeps the curve under it. */}
        <Curve values={c.frames.map((f) => f.score)} now={now} max={Math.max(...c.frames.map((f) => f.score))} min={Math.min(...c.frames.map((f) => f.score))} className="mx-2 h-8" />
        <input
          type="range" aria-label={t("chart.epoch")} aria-valuetext={where} min={0} max={c.frames.length - 1} value={now}
          onChange={(e) => onEpoch(Number(e.target.value))}
          className="m-0 h-4 w-full cursor-pointer accent-accent"
        />
      </div>
    </div>
  );
}

/** How ordered the cloud is: the figure that does not depend on the drawing. */
function Order({ c, now, k, chance }: { c: Cloud; now: number; k: number; chance: number | null }) {
  const t = useT();
  const first = c.frames[0]!;
  return (
    <Group title={t(c.single ? "cloud.score" : "cloud.scoreMulti")}>
      <p className="tnum m-0 text-3xl font-medium">{percent(c.frames[now]!.score)}</p>
      <p className="tnum m-0 text-ui text-ink-2">
        {t("cloud.scoreNote", { first: percent(first.score), e: first.epoch, chance: chance === null ? "-" : percent(chance) })}
      </p>
      <p className="m-0 text-ui text-ink-2">{t(c.single ? "cloud.scoreIs" : "cloud.scoreIsMulti", { k })}</p>
    </Group>
  );
}

function Colours({ c, rows, by, only, onBy, onOnly }: { c: Cloud; rows: LegendRow[]; by: CloudColour; only: number | null; onBy: (v: CloudColour) => void; onOnly: (v: number | null) => void }) {
  const t = useT();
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
        onChange={onBy}
      />
      <ul className="m-0 flex list-none flex-col p-0 text-ui">
        {rows.map((r) => {
          const name = by === "outcome" ? t(r.key ? "emb.right" : "emb.wrong") : groupName(c, r.key);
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
      <p className="m-0 text-xs text-ink-2">{t(c.single || by === "outcome" ? "cloud.legendHint" : "cloud.legendHintMulti")}</p>
      {by === "outcome" && !c.single && <p className="m-0 text-xs text-ink-2">{t("cloud.rightMulti")}</p>}
    </Group>
  );
}

function Picked({ runId, c, frame, index, pos, onClose }: { runId: string; c: Cloud; frame: CloudFrame; index: number; pos: number; onClose: () => void }) {
  const t = useT();
  return (
    <Group title={t("cloud.picked")}>
      <div className="flex gap-3">
        <img src={sampleImageUrl(runId, pos, "tissue", null, 192)} alt={trueText(c, index)} className="size-24 shrink-0 rounded-image object-cover" />
        <dl className="m-0 flex min-w-0 flex-col gap-1 text-ui [&_dd]:m-0 [&_dt]:text-ink-2">
          <div><dt>{t("cloud.byTrue")}</dt><dd>{trueText(c, index)}</dd></div>
          {c.single && <div><dt>{t("cloud.byPred")}</dt><dd>{groupName(c, frame.pred[index]!)}</dd></div>}
          <div><dt>{t(c.single ? "cloud.score" : "cloud.scoreMulti")}</dt><dd className="tnum">{percent(frame.share[index]!)}</dd></div>
        </dl>
      </div>
      <div className="flex flex-wrap items-center gap-3 text-ui">
        <Link to={`../errors?view=samples&epoch=${frame.epoch}&pos=${pos}`}>{t("cloud.open")}</Link>
        <button type="button" onClick={onClose} className="cursor-pointer text-ink-2 hover:text-ink">{t("cloud.leave")}</button>
      </div>
    </Group>
  );
}

function Strangers({ runId, c, now, pos, picked, onPick }: { runId: string; c: Cloud; now: number; pos: number[]; picked: number | null; onPick: (i: number) => void }) {
  const t = useT();
  const list = useMemo(() => strangers(c, now, STRANGERS), [c, now]);
  if (!list.length) return null;
  return (
    <Group title={t("cloud.strangers")}>
      <div className="grid grid-cols-4 gap-1.5">
        {list.map((i) => (
          <button
            key={i} type="button" aria-pressed={picked === i} aria-label={`#${pos[i]}: ${trueText(c, i)}`} title={trueText(c, i)} onClick={() => onPick(i)}
            className={cn("aspect-square cursor-pointer overflow-hidden border-2 p-0", picked === i ? "border-ink" : "border-transparent hover:border-ink-2")}
          >
            <img src={sampleImageUrl(runId, pos[i]!, "tissue", null, 96)} alt="" loading="lazy" className="block size-full object-cover" />
          </button>
        ))}
      </div>
      <p className="m-0 text-xs text-ink-2">{t("cloud.strangersNote")}</p>
    </Group>
  );
}
