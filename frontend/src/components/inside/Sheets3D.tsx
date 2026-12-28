import { useQuery } from "@tanstack/react-query";
import { useEffect, useMemo } from "react";
import { useT } from "../../i18n";
import { api, type SheetsView } from "../../lib/api";
import { paint } from "../../lib/cloud3d/data";
import { useLiveMs } from "../../lib/live";
import { lines, QUIET, quietBlocks, readSheets, type SheetsFrame } from "../../lib/sheets3d/data";
import { SheetsScene } from "../../lib/sheets3d/scene";
import { cn } from "../../lib/utils";
import { Notice, queryStatus } from "./common";
import { Colours, FilmView, PanelEnd, Picked, percent, useFilm, useScene, type Film } from "./film";
import { Group } from "./slab";

/** The network block by block (docs/diseno_laminas.md): how each one arranges the followed images, where the
 * classes come apart and which blocks training changes. */
export function Sheets3D({ runId }: { runId: string }) {
  const t = useT();
  const live = useLiveMs(runId);
  const q = useQuery({ queryKey: ["sheets", runId], queryFn: () => api.sheets(runId), refetchInterval: live });
  const status = queryStatus(q, t("sheets.what"));
  if (status) return status;
  if (!q.data!.available || !q.data!.epochs?.length) return <Notice>{q.data!.reason ?? t("emb.empty")}</Notice>;
  return <View runId={runId} data={q.data!} />;
}

function View({ runId, data }: { runId: string; data: SheetsView }) {
  const t = useT();
  const c = useMemo(() => readSheets(data), [data]);
  const stage = useScene(SheetsScene, t("sheets.aria"));
  const { scene } = stage;
  useEffect(() => scene?.setData(c), [scene, c]);
  const film = useFilm(c, data.pos!, scene);
  const { frame, by, only, params, set } = film;
  const layer = c.blocks.indexOf(Number(params.get("layer")));
  const open = layer < 0 ? null : layer;
  useEffect(() => {
    const { colours, lit } = paint(c, frame, by, only);
    scene?.setLook(colours, lit, lines(c, frame, by, only));
  }, [scene, c, frame, by, only]);
  useEffect(() => scene?.setLayer(open), [scene, c, open]);
  const score = t(c.single ? "cloud.score" : "cloud.scoreMulti");

  return (
    <FilmView runId={runId} film={film} {...stage} measure={{ name: t("sheets.last", { score }), values: c.frames.map((f) => f.score.at(-1)!) }}>
      <Picked runId={runId} film={film} />
      <Blocks film={film} blocks={c.blocks} open={open} score={score} chance={data.chance ?? null} k={data.k!} onOpen={(b) => set({ layer: b })} />
      <Colours film={film} />
      <PanelEnd scene={scene} notes={data.notes} onCentre={() => set({ layer: null })}>
        {t(frame.change ? "sheets.how" : "sheets.howNoChange", { first: percent(frame.kept[0]!), last: percent(frame.kept.at(-1)!) })}
      </PanelEnd>
    </FilmView>
  );
}

function useQuiet(frame: SheetsFrame): string | null {
  const t = useT();
  const n = quietBlocks(frame);
  if (n === null || frame.epoch === 0) return null;
  if (n === 0) return frame.change!.every((v) => v! >= QUIET) ? t("sheets.quietNone") : null;    // the table says which
  if (n === frame.change!.length) return t("sheets.quietAll");
  return n === 1 ? t("sheets.quietOne") : t("sheets.quiet", { n });
}

/** Every block with its two figures; the one that is chosen is seen from the front. */
function Blocks({ film: { frame, c }, blocks, open, score, chance, k, onOpen }: {
  film: Film<SheetsFrame>;
  blocks: number[];
  open: number | null;
  score: string;
  chance: number | null;
  k: number;
  onOpen: (block: number | null) => void;
}) {
  const t = useT();
  const quiet = useQuiet(frame);
  const { change } = frame;
  return (
    <Group title={t("sheets.blocks")}>
      <p className="m-0 text-ui">
        {score}: {t("sheets.head", { first: percent(frame.score[0]!), a: blocks[0]!, last: percent(frame.score.at(-1)!), b: blocks.at(-1)!, chance: chance === null ? "-" : percent(chance) })}
        {quiet && ` ${quiet}`}
      </p>
      <table className="tnum w-full border-collapse text-ui">
        <thead className="text-left text-xs text-ink-2 [&_th]:pb-1 [&_th]:font-normal">
          <tr>
            <th>{t("sheets.block")}</th>
            <th colSpan={2}>{score}</th>
            {change && <th className="text-right">{t("sheets.change")}</th>}
          </tr>
        </thead>
        <tbody>
          {blocks.map((n, b) => (
            <tr
              key={n} onClick={() => onOpen(open === b ? null : n)}
              className={cn("cursor-pointer hover:text-ink", open !== null && open !== b ? "text-ink-2" : "text-ink")}
            >
              <td className="w-14">
                <button
                  type="button" aria-pressed={open === b} aria-label={`${t("sheets.block")} ${n}`} className={cn("w-full cursor-pointer text-left", open === b && "font-semibold")}
                  onClick={(e) => {
                    e.stopPropagation();
                    onOpen(open === b ? null : n);
                  }}
                >
                  {n}
                </button>
              </td>
              <td className="pr-2">
                <span aria-hidden className="relative block h-1.5 rounded-full bg-rule-soft">
                  <span className="block h-full rounded-full bg-accent" style={{ width: `${100 * frame.score[b]!}%` }} />
                  {chance !== null && <span className="absolute inset-y-[-2px] w-px bg-ink-2" style={{ left: `${100 * chance}%` }} />}
                </span>
              </td>
              <td className="w-12 text-right">{percent(frame.score[b]!)}</td>
              {change && <td className="w-16 text-right text-ink-2">{change[b] === null ? "-" : percent(change[b]!)}</td>}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="m-0 text-xs text-ink-2">{t("sheets.pick")} {t(c.single ? "cloud.scoreIs" : "cloud.scoreIsMulti", { k })}</p>
      {open !== null && <button type="button" onClick={() => onOpen(null)} className="cursor-pointer self-start text-ui text-ink-2 hover:text-ink">{t("sheets.all")}</button>}
    </Group>
  );
}
