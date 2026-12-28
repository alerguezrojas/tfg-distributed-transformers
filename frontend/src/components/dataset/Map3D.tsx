import { useQuery } from "@tanstack/react-query";
import { useCallback, useEffect, useMemo } from "react";
import { useSearchParams } from "react-router-dom";
import { useT } from "../../i18n";
import { api, type DatasetMap } from "../../lib/api";
import { around, chosenRow, groupName, groupOf, type LegendRow } from "../../lib/cloud3d/data";
import { MAP_COLOURS, mapLegend, nearOf, paintMap, readMap, type MapColour, type SeenDataset } from "../../lib/cloud3d/dataset";
import { CloudScene } from "../../lib/cloud3d/scene";
import { splitLabel } from "../../lib/datasets";
import { fmtInt } from "../../lib/format";
import { queryStatus } from "../inside/common";
import { Legend, PanelEnd, SlabView, ThumbGrid, percent, trueText, useScene } from "../inside/film";
import { Group } from "../inside/slab";
import { Segmented } from "../ui/primitives";

const SHOWN = 12;                       // of the images worth a look
const HARDEST = 4;
const NEAR_NAMES = ["map.none", "map.some", "map.all"] as const;
const NEAR_NAMES_MULTI = ["map.noneMulti", "map.someMulti", "map.allMulti"] as const;

/** A sample of a dataset as points: the more alike two images are for a network that has not been trained with them, the
 * closer they are. */
export function Map3D({ dataset, made }: { dataset: string; made: number }) {
  const t = useT();
  const q = useQuery({ queryKey: ["dataset-map-points", dataset, made], queryFn: () => api.datasetMapPoints(dataset), staleTime: Infinity });
  return queryStatus(q, t("map.what")) ?? <View dataset={dataset} made={made} data={q.data!} />;
}

function View({ dataset, made, data }: { dataset: string; made: number; data: DatasetMap }) {
  const t = useT();
  const d = useMemo(() => readMap(data), [data]);
  const [params, setParams] = useSearchParams();
  const set = useCallback(
    (key: "map" | "only" | "image", value: string | number | null) =>
      setParams((prev) => {
        const next = new URLSearchParams(prev);
        if (key === "map") next.delete("only");
        if (value === null) next.delete(key);
        else next.set(key, String(value));
        return next;
      }, { replace: true, preventScrollReset: true }),
    [setParams],
  );
  const by = MAP_COLOURS.find((c) => c === params.get("map")) ?? "class";
  const rows = useMemo(() => mapLegend(d, by), [d, by]);
  const only = chosenRow(rows, params.get("only")) ?? (by === "class" && !d.single ? (rows[0]?.key ?? null) : null);
  const asked = params.get("image");
  const picked = asked !== null && /^\d+$/.test(asked) && Number(asked) < d.n ? Number(asked) : null;

  const stage = useScene(CloudScene, t("map.aria"));
  const { scene } = stage;
  useEffect(() => {
    scene?.setFrames([d.frames[0]!.xyz]);
    scene?.setEpoch(0);
  }, [scene, d]);
  useEffect(() => {
    const { colours, lit } = paintMap(d, by, only);
    scene?.setLook(colours, lit);
  }, [scene, d, by, only]);
  useEffect(() => {
    scene?.setSelected(picked);
    scene?.setNear(picked === null ? [] : nearOf(d, picked));
  }, [scene, d, picked]);

  const imageOf = (i: number) => api.datasetMapImage(dataset, i, made);
  const around10 = (i: number) => around(d, nearOf(d, i));
  return (
    <SlabView
      {...stage} imageOf={imageOf} onPick={(i) => set("image", i)}
      tip={(i) => [trueText(d, i), splitLabel(d.splits[d.split[i]!]!), d.single && t("map.tipNear", { name: groupName(d, data.guess[i]!) })]}
    >
      <Floor data={data} />
      {picked !== null && (
        <Group title={t("map.picked")}>
          <div className="flex gap-3">
            <img src={imageOf(picked)} alt={trueText(d, picked)} className="size-24 shrink-0 rounded-image object-cover" />
            <dl className="m-0 flex min-w-0 flex-col gap-1 text-ui [&_dd]:m-0 [&_dt]:text-ink-2">
              <div><dt>{t("map.label")}</dt><dd className="[overflow-wrap:anywhere]">{trueText(d, picked)}</dd></div>
              <div><dt>{t("map.where")}</dt><dd className="tnum">{t("map.position", { split: splitLabel(d.splits[d.split[picked]!]!), i: fmtInt(d.index[picked]!) })}</dd></div>
            </dl>
          </div>
          <p className="m-0 text-ui text-ink-2 [overflow-wrap:anywhere]">{t("map.near", { k: d.k })} {around10(picked).map((g) => `${g.name} (${g.count})`).join(", ")}.</p>
          <ThumbGrid list={nearOf(d, picked).slice(0, 8)} picked={null} imageOf={imageOf} nameOf={(i) => trueText(d, i)} numberOf={(i) => d.index[i]!} onPick={(i) => set("image", i)} />
          <button type="button" onClick={() => set("image", null)} className="cursor-pointer self-start text-ui text-ink-2 hover:text-ink">{t("map.leave")}</button>
        </Group>
      )}
      <Group title={t("emb.colourBy")}>
        <Segmented label={t("emb.colourBy")} value={by} onChange={(v: MapColour) => set("map", v === "class" ? null : v)} options={MAP_COLOURS.map((value) => ({ value, label: t(`map.by.${value}`) }))} />
        <Legend rows={rows} only={only} nameOf={nameOf(d, by, t)} onOnly={(key) => set("only", key)} />
        <p className="m-0 text-xs text-ink-2">{t(hintOf(by, d.single))}</p>
      </Group>
      <Hard d={d} data={data} />
      {data.doubtful.length > 0 && (
        <Group title={t("map.doubtful")}>
          <ThumbGrid list={data.doubtful.slice(0, SHOWN)} picked={picked} imageOf={imageOf} nameOf={(i) => t("map.doubtfulName", { label: trueText(d, i), near: groupName(d, data.guess[i]!) })} numberOf={(i) => d.index[i]!} onPick={(i) => set("image", i)} />
          <p className="m-0 text-xs text-ink-2">{t("map.doubtfulNote", { n: fmtInt(data.n_doubtful), total: fmtInt(d.n) })}</p>
        </Group>
      )}
      <Test data={data} />
      <PanelEnd scene={scene}>{t("map.how", { k: d.k, kept: percent(data.kept), n: data.splits.map((s) => `${fmtInt(s.n)} (${splitLabel(s.split)})`).join(", ") })}</PanelEnd>
    </SlabView>
  );
}

const nameOf = (d: SeenDataset, by: MapColour, t: ReturnType<typeof useT>) => (r: LegendRow): string =>
  by === "class" ? groupName(d, r.key) : by === "split" ? splitLabel(d.splits[r.key]!) : t((d.single ? NEAR_NAMES : NEAR_NAMES_MULTI)[r.key]!);

const hintOf = (by: MapColour, single: boolean) =>
  by === "near" ? (single ? "map.nearHint" : "map.nearHintMulti") : by === "class" && !single ? "cloud.legendHintMulti" : "cloud.legendHint";

/** What is had for nothing: a training has to do better than this. */
function Floor({ data }: { data: DatasetMap }) {
  const t = useT();
  if (data.copying == null || data.largest == null)
    return (
      <Group title={t("map.score")}>
        <p className="tnum m-0 text-3xl font-medium">{percent(data.score)}</p>
        <p className="tnum m-0 text-ui text-ink-2">{t("map.scoreNote", { k: data.k, chance: percent(data.chance) })}</p>
      </Group>
    );
  return (
    <Group title={t("map.floor")}>
      <p className="tnum m-0 text-3xl font-medium">{percent(data.copying)}</p>
      <p className="tnum m-0 text-ui text-ink-2">{t("map.floorNote", { largest: percent(data.largest) })}</p>
    </Group>
  );
}

/** The classes whose images are among those of another. */
function Hard({ d, data }: { d: SeenDataset; data: DatasetMap }) {
  const t = useT();
  const list = data.classes.filter((c) => c.other != null).slice(0, HARDEST);
  if (!list.length) return null;
  const labelled = new Set(data.labels.map((_, i) => groupOf(d, i))).size;
  return (
    <Group title={t("map.hard")}>
      <ul className="m-0 flex list-none flex-col gap-1.5 p-0 text-ui">
        {list.map((c) => (
          <li key={c.group} className="flex justify-between gap-3">
            <span className="flex min-w-0 flex-col [overflow-wrap:anywhere]">
              {groupName(d, c.group)}
              <span className="tnum text-ink-2">{t("map.hardRow", { other: groupName(d, c.other!), share: percent(c.other_share) })}</span>
            </span>
            <span className="tnum whitespace-nowrap">{percent(c.share)}</span>
          </li>
        ))}
      </ul>
      <p className="m-0 text-xs text-ink-2">
        {t("map.hardNote", { split: splitLabel(data.hard_in).toLowerCase() })} {data.classes.length < labelled && t("map.hardFew", { least: data.least })}
      </p>
    </Group>
  );
}

function Test({ data }: { data: DatasetMap }) {
  const t = useT();
  const test = data.splits.find((s) => s.beyond != null);
  if (!test) return null;
  return (
    <Group title={t("map.test")}>
      <p className="m-0 text-ui">{t(test.differs ? "map.testDiffers" : "map.testAlike")}</p>
      <p className="tnum m-0 text-ui text-ink-2">{t("map.testNote", { share: percent(test.beyond!), usual: percent(data.usual) })}</p>
    </Group>
  );
}
