import { useQuery } from "@tanstack/react-query";
import { useEffect, useMemo } from "react";
import { useT } from "../../i18n";
import { api, type ReliefView } from "../../lib/api";
import { groupName, groupOf, paint } from "../../lib/cloud3d/data";
import { useLiveMs } from "../../lib/live";
import { mistakes, readRelief, type ReliefFrame } from "../../lib/relief3d/data";
import { ReliefScene } from "../../lib/relief3d/scene";
import { Notice, queryStatus } from "./common";
import { Colours, FilmView, PanelEnd, Picked, Thumbs, epochName, percent, trueText, useFilm, useScene, type Film } from "./film";
import { Group } from "./slab";

const SHOWN = 8;

/** Where the network fails (docs/diseno_relieve.md): the followed images on a map that does not change, at the
 * height of their error. */
export function Relief3D({ runId }: { runId: string }) {
  const t = useT();
  const live = useLiveMs(runId);
  const q = useQuery({ queryKey: ["relief", runId], queryFn: () => api.relief(runId), refetchInterval: live });
  const status = queryStatus(q, t("relief.what"));
  if (status) return status;
  if (!q.data!.available || !q.data!.epochs?.length) return <Notice>{q.data!.reason ?? t("emb.empty")}</Notice>;
  return <View runId={runId} data={q.data!} />;
}

function View({ runId, data }: { runId: string; data: ReliefView }) {
  const t = useT();
  const c = useMemo(() => readRelief(data), [data]);
  const stage = useScene(ReliefScene, t("relief.aria"));
  const { scene } = stage;
  useEffect(() => scene?.setData(c), [scene, c]);
  const film = useFilm(c, data.pos!, scene);
  const { frame, by, only, picked, playing } = film;
  useEffect(() => {
    const { colours, lit } = paint(c, frame, by, only);
    scene?.setLook(colours, lit);
  }, [scene, c, frame, by, only]);
  useEffect(() => scene?.spin(playing), [scene, playing]);
  const first = c.frames[0]!;

  return (
    <FilmView
      runId={runId} film={film} {...stage} measure={{ name: t("relief.high"), values: c.frames.map((f) => f.high / c.n) }}
      tip={(i) => t("relief.tip", { v: percent(frame.height[i]!) })}
    >
      <Picked runId={runId} film={film}>
        {picked !== null && (
          <>
            <div><dt>{t("relief.error")}</dt><dd className="tnum">{percent(frame.height[picked]!)}</dd></div>
            <div><dt>{t("relief.around")}</dt><dd className="tnum">{percent(frame.around[picked]!)}</dd></div>
          </>
        )}
      </Picked>
      <Group title={t("relief.high")}>
        <p className="tnum m-0 text-3xl font-medium">{percent(frame.high / c.n)}</p>
        <p className="tnum m-0 text-ui text-ink-2">
          {t("relief.highOf", { n: frame.high, total: c.n })}.{" "}
          {c.frames.length > 1 ? t("relief.highNote", { when: epochName(first.epoch), first: percent(first.high / c.n) }) : t("relief.highNoteOne")}
          {!c.single && ` ${t("relief.highMulti")}`}
        </p>
      </Group>
      <Zones runId={runId} film={film} />
      <Failures runId={runId} film={film} list={frame.alone} title={t("relief.alone")} note={t("relief.aloneNote")} />
      <Colours film={film} />
      <PanelEnd scene={scene} notes={data.notes}>{t("relief.how", { e: data.drawn!, kept: percent(data.kept!) })}</PanelEnd>
    </FilmView>
  );
}

function Failures({ runId, film, list, title, note, children }: {
  runId: string;
  film: Film<ReliefFrame>;
  list: number[];
  title: string;
  note: string;
  children?: React.ReactNode;
}) {
  const t = useT();
  const { c, frame } = film;
  const nameOf = (i: number) => (c.single ? t("relief.mistake", { a: trueText(c, i), b: groupName(c, frame.pred[i]!) }) : trueText(c, i));
  return (
    <Group title={`${title}: ${list.length}`}>
      {list.length === 0 ? <p className="m-0 text-ui text-ink-2">{t("relief.none")}</p> : (
        <>
          {children}
          <Thumbs runId={runId} film={film} list={list.slice(0, SHOWN)} nameOf={nameOf} />
          <p className="m-0 text-xs text-ink-2">{note}</p>
        </>
      )}
    </Group>
  );
}

/** The groups that fail together and what they are taken for. */
function Zones({ runId, film }: { runId: string; film: Film<ReliefFrame> }) {
  const t = useT();
  const { c, frame } = film;
  const taken = mistakes(c, frame, (i) => groupOf(c, i));
  return (
    <Failures runId={runId} film={film} list={frame.together} title={t("relief.together")} note={t("relief.togetherNote")}>
      {taken.length > 0 && (
        <ul className="m-0 flex list-none flex-col gap-1 p-0 text-ui">
          {taken.map((m) => (
            <li key={`${m.group}-${m.answer}`} className="flex justify-between gap-3">
              <span className="min-w-0">{t("relief.mistake", { a: groupName(c, m.group), b: groupName(c, m.answer) })}</span>
              <span className="tnum">{m.count}</span>
            </li>
          ))}
        </ul>
      )}
    </Failures>
  );
}
