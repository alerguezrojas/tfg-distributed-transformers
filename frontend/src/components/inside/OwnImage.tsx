import { useMutation, useQuery } from "@tanstack/react-query";
import { useEffect, useId, useMemo, useRef, useState } from "react";
import { useT } from "../../i18n";
import { api } from "../../lib/api";
import { around, type CloudFrame } from "../../lib/cloud3d/data";
import type { Guest } from "../../lib/cloud3d/scene";
import { IMAGE_TYPES, imageOf, medicalNote } from "../../lib/imageFile";
import { useCanWrite } from "../explore/DownloadAction";
import { buttonClass } from "../ui/primitives";
import { Thumbs, epochName, percent, type Film } from "./film";
import { Group } from "./slab";

/** An image of the user among the ones the monitor follows: which ones the network finds it alike to, and whether it is
 * like any of them at all (docs/diseno_nube.md, §5). */
export function OwnImage({ runId, film, onPlace }: { runId: string; film: Film<CloudFrame>; onPlace: (g: Guest | null) => void }) {
  const t = useT();
  const inputId = useId();
  const write = useCanWrite();
  const info = useQuery({ queryKey: ["classify", runId], queryFn: () => api.classifyInfo(runId) });
  const [chosen, setChosen] = useState<{ file: File; type: string } | null>(null);
  const [refused, setRefused] = useState("");
  const { c, pos, frame, set, go } = film;
  const run = useMutation({ mutationFn: (f: { file: File; type: string }) => api.classify(runId, f.file, f.type, { place: true }) });
  const place = run.data?.place && !run.data.place.reason ? run.data.place : null;
  // While the run trains, each epoch turns the axes of the cloud: its place on the old ones is no longer its place.
  const stale = !!place && place.axes !== c.frames.at(-1)!.epoch;
  const at = place && !stale ? c.frames.findIndex((f) => f.epoch === place.epoch) : -1;
  const near = useMemo(() => (place ? place.near!.map((p) => pos.indexOf(p)).filter((i) => i >= 0) : []), [place, pos]);
  useEffect(() => onPlace(place && at >= 0 ? { frame: at, xyz: place.xyz!, near } : null), [onPlace, place, at, near]);
  if (!info.data) return null;
  const { data } = info;
  const why = data.reason || (write.why && t(write.why === "readOnly" ? "try.readOnly" : "try.locked"));

  const choose = (file: File | undefined) => {
    run.reset();
    setChosen(null);
    setRefused("");
    if (!file) return;
    const read = imageOf(file, data.max_bytes);
    if ("why" in read) return setRefused(read.why);
    setChosen(read);
    // Its place is only known at the epoch of the weights: the view goes there.
    run.mutate(read, { onSuccess: ({ place: p }) => p && !p.reason && set({ epoch: p.epoch!, pos: null }) });
  };
  const answer = run.data;
  const sure = answer && answer.predicted.length === 1 ? answer.classes.find((k) => k.name === answer.predicted[0])?.probability : undefined;

  return (
    <Group title={t("own.title")}>
      <p className="m-0 text-ui text-ink-2">{why || t("own.what")}</p>
      {!why && (
        <div className="self-start">
          <input
            id={inputId} type="file" accept={IMAGE_TYPES} disabled={!write.can || run.isPending}
            onChange={(e) => {
              choose(e.target.files?.[0]);
              e.target.value = "";                         // the same file can be tried again
            }}
            className="peer sr-only"
          />
          <label
            htmlFor={inputId}
            className={buttonClass({ className: "cursor-pointer peer-focus-visible:outline-2 peer-focus-visible:outline-offset-2 peer-focus-visible:outline-accent peer-disabled:cursor-default peer-disabled:opacity-50" })}
          >
            {t(chosen ? "own.another" : "own.choose")}
          </label>
        </div>
      )}
      {(refused || run.error) && <p role="alert" className="m-0 text-ui text-critical [overflow-wrap:anywhere]">{refused || run.error!.message}</p>}
      <div role="status" className="flex flex-col gap-2 text-ui empty:hidden">
        {run.isPending && <p className="m-0 text-ink-2">{t("try.running")}</p>}
        {answer && chosen && (
          <>
            <div className="flex gap-3">
              <Picture key={`${chosen.file.name}-${chosen.file.lastModified}`} file={chosen.file} />
              <dl className="m-0 flex min-w-0 flex-col gap-1 [&_dd]:m-0 [&_dt]:text-ink-2">
                <div>
                  <dt>{t("cloud.byPred")}</dt>
                  <dd>{answer.predicted.join(", ") || t("try.none")}{sure !== undefined && ` (${percent(sure)})`}</dd>
                </div>
                {place && (
                  <div>
                    <dt>{t("own.near", { k: near.length })}</dt>
                    {around(c, near).map((g) => <dd key={g.name} className="tnum">{g.name}: {g.count}</dd>)}
                  </div>
                )}
              </dl>
            </div>
            {place?.strange && <p className="m-0 font-medium">{t("own.strange")}</p>}
            {place && <p className="m-0 text-ink-2">{place.rarity === 1 ? t("own.strangeAll") : t(place.strange ? "own.strangeWhy" : "own.known", { share: percent(Math.floor(100 * place.rarity!) / 100) })}</p>}
            {answer.place?.reason && <p className="m-0 text-ink-2">{answer.place.reason}</p>}
            {place && <Thumbs runId={runId} film={film} list={near.slice(0, 8)} />}
            {stale && <p className="m-0 text-ink-2">{t("own.stale")}</p>}
            {stale && (
              <button type="button" onClick={() => choose(chosen.file)} className="cursor-pointer self-start text-left text-accent hover:underline">
                {t("own.again")}
              </button>
            )}
            {place && at >= 0 && frame.epoch !== place.epoch && (
              <button type="button" onClick={() => go(at)} className="cursor-pointer self-start text-left text-accent hover:underline">
                {t("own.epoch", { epoch: epochName(place.epoch!) })}
              </button>
            )}
            <button type="button" onClick={() => choose(undefined)} className="cursor-pointer self-start text-ink-2 hover:text-ink">{t("own.leave")}</button>
            <p className="m-0 text-xs text-ink-2">{t("own.caveat")}{medicalNote(data)}</p>
          </>
        )}
      </div>
    </Group>
  );
}

function Picture({ file }: { file: File }) {
  const t = useT();
  const image = useRef<HTMLImageElement>(null);
  const [broken, setBroken] = useState(false);
  useEffect(() => {
    const url = URL.createObjectURL(file);
    if (image.current) image.current.src = url;
    return () => URL.revokeObjectURL(url);
  }, [file]);
  if (broken) return null;                                 // a TIFF: the browser does not show it
  return <img ref={image} alt={t("try.alt")} onError={() => setBroken(true)} className="size-24 shrink-0 rounded-image object-cover" />;
}
