import { useCallback, useEffect, useMemo } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { useT } from "../../i18n";
import type { DuelView } from "../../lib/api";
import { groupName } from "../../lib/cloud3d/data";
import { BOTH, FIRST, NEITHER, RARE, SECOND, paintDuel, rarely, readDuel, share, together } from "../../lib/duel";
import { sampleImageUrl } from "../../lib/errorsApi";
import { fmtInt } from "../../lib/format";
import { decode } from "../../lib/net3d/data";
import { DuelScene } from "../../lib/relief3d/scene";
import { cn } from "../../lib/utils";
import { Notice } from "../inside/common";
import { PanelEnd, SlabView, percent, trueText, useScene } from "../inside/film";
import { Group } from "../inside/slab";
import { Segmented } from "../ui/primitives";

const SHOWN = 8;
const GREY = "#8a929c", DARK = "#4d555f";                  // both and neither: they say nothing of which is better

/** The same images answered by two networks: up where the first is nearer the right answer, down where the second. */
export function Duel3D({ data, names, colours }: { data: DuelView; names: string[]; colours: string[] }) {
  const t = useT();
  const duel = useMemo(() => readDuel(data), [data]);
  const { images: c, lead, who, count } = duel;
  const sides = data.sides!;
  const pos = data.pos!;
  const [params, setParams] = useSearchParams();
  const set = useCallback((key: "pos" | "only" | "map", value: number | string | null) => setParams((prev) => {
    const next = new URLSearchParams(prev);
    if (value === null) next.delete(key);
    else next.set(key, String(value));
    return next;
  }, { replace: true }), [setParams]);
  const maps = sides.map((s, i) => ({ i, floor: s.floor })).filter((m) => m.floor);
  const map = maps.find((m) => String(m.i + 1) === params.get("map")) ?? maps[0];
  const only = [BOTH, FIRST, SECOND, NEITHER].find((w) => String(w) === params.get("only")) ?? null;
  const found = pos.findIndex((p) => String(p) === params.get("pos"));
  const picked = found < 0 ? null : found;

  const stage = useScene(DuelScene, t("duel.aria"));
  const { scene } = stage;
  const [up, down] = colours as [string, string];
  const tints = useMemo(() => [GREY, up, down, DARK], [up, down]);
  useEffect(() => scene?.setSides(up, down), [scene, up, down]);
  useEffect(() => {
    if (!map) return;
    scene?.setData({ n: c.n, floor: decode(map.floor!).data, frames: [{ height: lead }] });
    scene?.setEpoch(0);
  }, [scene, c, lead, map?.i]);                            // eslint-disable-line react-hooks/exhaustive-deps -- the map is made on each render
  useEffect(() => {
    const look = paintDuel(who, tints, only);
    scene?.setLook(look.colours, look.lit);
  }, [scene, who, tints, only, map?.i]);
  useEffect(() => scene?.setSelected(picked), [scene, picked, map?.i]);

  const said = (i: number) => sides.map((s, k) => `${names[k]}: ${groupName(c, s.pred[i]!)}`);
  const rows = [
    { key: FIRST, name: t("duel.only", { name: names[0]! }) }, { key: SECOND, name: t("duel.only", { name: names[1]! }) },
    { key: BOTH, name: t("duel.both") }, { key: NEITHER, name: t("duel.neither") },
  ];
  const here = map && !stage.broken ? sides[map.i]! : null;
  const joint = together(data);
  const thumb = (i: number, size: number) => sampleImageUrl(sides[0]!.id, pos[i]!, "tissue", null, size);

  const panel = (
    <>
      {picked !== null && (
        <Group title={t("cloud.picked")}>
          <div className="flex gap-3">
            <img src={thumb(picked, 192)} alt={trueText({ ...c, frames: [] }, picked)} className="size-24 shrink-0 rounded-image object-cover" />
            <dl className="m-0 flex min-w-0 flex-col gap-1 text-ui [&_dd]:m-0 [&_dt]:text-ink-2">
              <div><dt>{t("cloud.byTrue")}</dt><dd>{trueText({ ...c, frames: [] }, picked)}</dd></div>
              {c.single && sides.map((s, k) => <div key={s.id}><dt className="truncate" title={names[k]}>{names[k]}</dt><dd>{groupName(c, s.pred[picked]!)}</dd></div>)}
            </dl>
          </div>
          <p className="m-0 text-ui">
            {Math.round(100 * lead[picked]!) === 0 ? t("duel.leadNone") : t("duel.lead", { name: names[lead[picked]! > 0 ? 0 : 1]!, v: Math.round(100 * Math.abs(lead[picked]!)) })}
          </p>
          <div className="flex flex-wrap items-center gap-3 text-ui">
            {sides.map((s, k) => <Link key={s.id} to={`/runs/${s.id}/errors?view=samples&epoch=${s.epoch}&pos=${pos[picked]}`}>{t("duel.open", { name: names[k]! })}</Link>)}
            <button type="button" onClick={() => set("pos", null)} className="cursor-pointer text-ink-2 hover:text-ink">{t("cloud.leave")}</button>
          </div>
        </Group>
      )}
      <Group title={t("duel.who")}>
        <ul className="m-0 flex list-none flex-col p-0 text-ui">
          {rows.map((r) => (
            <li key={r.key}>
              <button
                type="button" aria-pressed={only === r.key} onClick={() => set("only", only === r.key ? null : r.key)}
                className={cn("flex w-full cursor-pointer items-center gap-2 py-0.5 text-left hover:text-ink", only === null || only === r.key ? "text-ink" : "text-ink-2")}
              >
                <span aria-hidden className={cn("size-2.5 shrink-0 rounded-full", only !== null && only !== r.key && "opacity-30")} style={{ background: tints[r.key] }} />
                <span className="min-w-0 flex-1 truncate" title={r.name}>{r.name}</span>
                <span className="tnum text-ink-2">{percent(count[r.key]! / c.n)}</span>
              </button>
            </li>
          ))}
        </ul>
        <p className="m-0 text-xs text-ink-2">{t(c.single ? "duel.ofImages" : "duel.ofImagesMulti", { n: c.n })}</p>
      </Group>
      <Group title={t("duel.better")}>
        <dl className="tnum m-0 flex flex-col gap-0.5 text-ui [&_dd]:m-0">
          {sides.map((s, k) => (
            <div key={s.id} className="flex justify-between gap-3"><dt className="min-w-0 truncate" title={names[k]}>{names[k]}</dt><dd>{share(s.right)}</dd></div>
          ))}
          <div className="flex justify-between gap-3"><dt>{t("duel.joint")}</dt><dd>{share(data.joint!)}</dd></div>
        </dl>
        <p className="m-0 text-ui">
          {sides[0]!.right === sides[1]!.right ? t("duel.same") : t(data.chance! < RARE ? "duel.real" : "duel.maybeChance", { p: rarely(data.chance!) })}
        </p>
        <p className="m-0 text-ui">{t(joint.say, { v: joint.points, p: rarely(data.joint_chance!) })}</p>
        <p className="m-0 text-xs text-ink-2">{t(data.whole ? "duel.whole" : "duel.followed", { n: fmtInt(data.images!) })}</p>
      </Group>
      {here && (
        <Group title={t("duel.zones")}>
          <p className="m-0 text-ui">{t(`duel.zones.${data.zones!}`)}</p>
          {maps.length > 1 && (
            <Segmented
              label={t("duel.map")} options={maps.map((m) => ({ value: String(m.i + 1), label: t(m.i ? "duel.mapSecond" : "duel.mapFirst") }))}
              value={String(map!.i + 1)} onChange={(v) => set("map", v === "1" ? null : v)}
            />
          )}
        </Group>
      )}
      {[0, 1].map((k) => (
        <Group key={k} title={t("duel.ahead", { name: names[k]! })}>
          {data.ahead![k]!.length === 0 ? <p className="m-0 text-ui text-ink-2">{t("duel.aheadNone")}</p> : (
            <div className="grid grid-cols-4 gap-1.5">
              {data.ahead![k]!.slice(0, SHOWN).map((i) => {
                const name = [trueText({ ...c, frames: [] }, i), ...(c.single ? said(i) : [])].join(". ");
                return (
                  <button
                    key={i} type="button" aria-pressed={picked === i} aria-label={`#${pos[i]}: ${name}`} title={name} onClick={() => set("pos", pos[i]!)}
                    className={cn("aspect-square cursor-pointer overflow-hidden border-2 p-0", picked === i ? "border-ink" : "border-transparent hover:border-ink-2")}
                  >
                    <img src={thumb(i, 96)} alt="" loading="lazy" className="block size-full object-cover" />
                  </button>
                );
              })}
            </div>
          )}
        </Group>
      ))}
      <Classes data={data} names={names} nameOf={(g) => groupName(c, g)} />
      {here && <PanelEnd scene={scene}>{t("duel.how", { k: data.k!, a: sides[0]!.epoch, b: sides[1]!.epoch, e: here.drawn! })}</PanelEnd>}
    </>
  );
  if (!here) {                                             // nothing to draw or nowhere to: only the figures
    return (
      <div className="flex max-w-3xl flex-col gap-5">
        {stage.broken && <Notice>{t("net.noWebgl")}</Notice>}
        {panel}
      </div>
    );
  }
  return (
    <SlabView
      {...stage} imageOf={(i) => thumb(i, 96)} onPick={(i) => set("pos", i === null ? null : pos[i]!)}
      tip={(i) => [trueText({ ...c, frames: [] }, i), ...(c.single ? said(i) : [])]}
    >
      {panel}
    </SlabView>
  );
}

/** In how many images of each class each network says it. */
function Classes({ data, names, nameOf }: { data: DuelView; names: string[]; nameOf: (g: number) => string }) {
  const t = useT();
  return (
    <Group title={t("duel.classes")}>
      <table className="tnum w-full border-collapse text-ui">
        <thead className="text-left text-xs text-ink-2 [&_th]:pb-1 [&_th]:font-normal">
          <tr>
            <th scope="col">{t("duel.class")}</th>
            <th scope="col" className="text-right" title={names[0]}>{t("duel.one")}</th>
            <th scope="col" className="pl-3 text-right" title={names[1]}>{t("duel.two")}</th>
          </tr>
        </thead>
        <tbody>
          {data.classes!.map((k) => (
            <tr key={k.group}>
              <th scope="row" className="py-0.5 pr-2 text-left font-normal">{nameOf(k.group)} <span className="text-ink-2">({k.images})</span></th>
              {k.right.map((v, i) => <td key={i} className={cn("text-right whitespace-nowrap", v > k.right[1 - i]! && "font-semibold")}>{percent(v)}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="m-0 text-xs text-ink-2">{t(data.task === "multilabel" ? "duel.classesNoteMulti" : "duel.classesNote")}</p>
    </Group>
  );
}
