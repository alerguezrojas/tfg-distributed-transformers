import { useQuery } from "@tanstack/react-query";
import { useCallback, useEffect, useMemo } from "react";
import { useT } from "../../i18n";
import { api, type CloudView } from "../../lib/api";
import { groupName, paint, readCloud, strangers, type CloudFrame } from "../../lib/cloud3d/data";
import { CloudScene, type Guest } from "../../lib/cloud3d/scene";
import { useLiveMs } from "../../lib/live";
import { Notice, queryStatus } from "./common";
import { Colours, FilmView, PanelEnd, Picked, Thumbs, epochName, percent, useFilm, useScene, type Film } from "./film";
import { OwnImage } from "./OwnImage";
import { Group } from "./slab";

const STRANGERS = 8;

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

function View({ runId, data }: { runId: string; data: CloudView }) {
  const t = useT();
  const c = useMemo(() => readCloud(data), [data]);
  const stage = useScene(CloudScene, t("cloud.aria"));
  const { scene } = stage;
  // Before anything else of the film: the points have to exist when an epoch is asked for.
  useEffect(() => scene?.setFrames(c.frames.map((f) => f.xyz)), [scene, c]);
  const film = useFilm(c, data.pos!, scene);
  const { frame, by, only, picked, playing } = film;
  useEffect(() => {
    const { colours, lit } = paint(c, frame, by, only);
    scene?.setLook(colours, lit);
  }, [scene, c, frame, by, only]);
  useEffect(() => scene?.spin(playing), [scene, playing]);
  const onPlace = useCallback((g: Guest | null) => scene?.setGuest(g), [scene]);
  const score = t(c.single ? "cloud.score" : "cloud.scoreMulti");

  return (
    <FilmView runId={runId} film={film} {...stage} measure={{ name: score, values: c.frames.map((f) => f.score) }}>
      <Picked runId={runId} film={film}>
        {picked !== null && <div><dt>{score}</dt><dd className="tnum">{percent(frame.share[picked]!)}</dd></div>}
      </Picked>
      <Order film={film} k={data.k!} chance={data.chance ?? null} />
      <OwnImage runId={runId} film={film} onPlace={onPlace} />
      <Colours film={film} />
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
      <Strangers runId={runId} film={film} />
      <PanelEnd scene={scene} notes={data.notes}>{t("cloud.how", { kept: percent(frame.kept) })}</PanelEnd>
    </FilmView>
  );
}

/** How ordered the cloud is: the figure that does not depend on the drawing. */
function Order({ film: { c, now }, k, chance }: { film: Film<CloudFrame>; k: number; chance: number | null }) {
  const t = useT();
  const first = c.frames[0]!;
  return (
    <Group title={t(c.single ? "cloud.score" : "cloud.scoreMulti")}>
      <p className="tnum m-0 text-3xl font-medium">{percent(c.frames[now]!.score)}</p>
      <p className="tnum m-0 text-ui text-ink-2">
        {t(c.frames.length > 1 ? "cloud.scoreNote" : "cloud.scoreNoteOne", { first: percent(first.score), when: epochName(first.epoch), chance: chance === null ? "-" : percent(chance) })}
      </p>
      <p className="m-0 text-ui text-ink-2">{t(c.single ? "cloud.scoreIs" : "cloud.scoreIsMulti", { k })}</p>
    </Group>
  );
}

function Strangers({ runId, film }: { runId: string; film: Film<CloudFrame> }) {
  const t = useT();
  const { c, now } = film;
  const list = useMemo(() => strangers(c, now, STRANGERS), [c, now]);
  if (!list.length) return null;
  return (
    <Group title={t("cloud.strangers")}>
      <Thumbs runId={runId} film={film} list={list} />
      <p className="m-0 text-xs text-ink-2">{t("cloud.strangersNote")}</p>
    </Group>
  );
}
