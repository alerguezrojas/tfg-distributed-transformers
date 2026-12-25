import { useQuery } from "@tanstack/react-query";
import { useCallback, useMemo } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { useT } from "../../i18n";
import { api, type DepthEpoch, type DepthView as Depth } from "../../lib/api";
import { themeFor } from "../../lib/charts";
import { groupName } from "../../lib/cloud3d/data";
import { byClass, depthOption, depthRows, imagesAt, perBlock, percent } from "../../lib/depth";
import { sampleImageUrl } from "../../lib/errorsApi";
import { useLiveMs } from "../../lib/live";
import { useTheme } from "../../lib/theme";
import { cn } from "../../lib/utils";
import { ChartCard } from "../ChartCard";
import { HowToRead, Notice, Slider, queryStatus } from "./common";

const IMAGES = 24;

/** In which block each answer is settled (docs/diseno_bloques.md): what the network would already answer if it
 * ended at each one, and how ordered the images are there. */
export function DepthView({ runId }: { runId: string }) {
  const t = useT();
  const live = useLiveMs(runId);
  const q = useQuery({ queryKey: ["depth", runId], queryFn: () => api.depth(runId), refetchInterval: live });
  const status = queryStatus(q, t("depth.what"));
  if (status || !q.data) return status;
  if (!q.data.available || !q.data.epochs?.length) return <Notice>{q.data.reason ?? t("emb.empty")}</Notice>;
  return <Loaded runId={runId} view={q.data} />;
}

function Loaded({ runId, view }: { runId: string; view: Depth }) {
  const t = useT();
  const theme = themeFor(useTheme().dark);
  const [params, setParams] = useSearchParams();
  const set = useCallback(
    (key: "epoch" | "layer", value: number) =>
      setParams(
        (prev) => {
          const next = new URLSearchParams(prev);
          next.set(key, String(value));
          return next;
        },
        { replace: true },
      ),
    [setParams],
  );
  const epochs = view.epochs!;
  const asked = params.has("epoch") ? epochs.findIndex((e) => e.epoch === Number(params.get("epoch"))) : -1;
  const now = asked < 0 ? epochs.length - 1 : asked;         // without an epoch: the latest one
  const e = epochs[now]!;
  const option = useMemo(() => depthOption(view, e, theme), [view, e, theme]);
  const total = view.blocks!.length;
  const single = view.task !== "multilabel";
  const how = e.settled ? "depth.how" : single ? "depth.howNear" : "depth.howNearMulti";

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-wrap items-end justify-between gap-x-10 gap-y-3">
        <Headline e={e} total={total} single={single} />
        {epochs.length > 1 && (
          <div className="flex w-full max-w-sm">
            <Slider label={t("chart.epoch")} max={epochs.length - 1} value={now} text={(i) => String(epochs[i]!.epoch)} onCommit={(i) => set("epoch", epochs[i]!.epoch)} />
          </div>
        )}
      </div>
      {e.block && <Blocks runId={runId} view={view} e={e} asked={Number(params.get("layer"))} onPick={(b) => set("layer", b)} />}
      <ChartCard title={t("depth.chart")} option={option} label={t("depth.chartLabel")} table={depthRows(view, e)} height={320} />
      <HowToRead>{t(how, { k: view.k! })}</HowToRead>
      {e.block && single && <Classes view={view} e={e} />}
      {view.notes?.map((n) => <p key={n} className="m-0 text-ui text-ink-2">{n}</p>)}
    </div>
  );
}

function Headline({ e, total, single }: { e: DepthEpoch; total: number; single: boolean }) {
  const t = useT();
  if (!e.settled || e.half == null) {
    return (
      <div className="flex max-w-prose flex-col gap-1">
        <h2 className="m-0 display text-2xl">{t(single ? "depth.nearHead" : "depth.nearHeadMulti", { near: percent(e.near![total - 1]!), first: percent(e.near![0]!) })}</h2>
        <p className="m-0 text-base text-ink-2">{t("depth.nearOnly")}</p>
      </div>
    );
  }
  const last = 1 - (e.settled[total - 2] ?? 0);
  return (
    <div className="flex max-w-prose flex-col gap-1">
      <h2 className="m-0 display text-2xl">{t("depth.head", { block: e.half, total })}</h2>
      <p className="m-0 text-base text-ink-2">{t("depth.last", { share: percent(last) })}</p>
    </div>
  );
}

const nameOf = (view: Depth, g: number): string => groupName({ groups: view.groups!, binary: view.task === "binary" }, g);

/** How many images are settled at each block, and the ones of the block that is chosen. */
function Blocks({ runId, view, e, asked, onPick }: { runId: string; view: Depth; e: DepthEpoch; asked: number; onPick: (b: number) => void }) {
  const t = useT();
  const counts = perBlock(e, view.blocks!.length);
  const top = Math.max(1, ...counts);
  const at = asked >= 1 && asked <= counts.length ? asked : e.half!;
  const images = imagesAt(e, at);
  const wrong = images.filter((i) => !e.correct![i]).length;
  return (
    <section className="flex flex-col gap-4" aria-label={t("depth.blocks")}>
      <h3 className="m-0 text-base font-semibold">{t("depth.blocks")}</h3>
      <div className="overflow-x-auto">
        <div role="group" aria-label={t("depth.blocks")} className="flex h-36 items-stretch gap-1.5" style={{ minWidth: counts.length * 30 }}>
          {counts.map((n, i) => (
            <button
              key={i} type="button" aria-pressed={at === i + 1} aria-label={t("depth.blockLabel", { b: i + 1, n })} onClick={() => onPick(i + 1)}
              className="group flex min-w-0 flex-1 cursor-pointer flex-col items-center gap-1 text-xs"
            >
              {/* The number rides on its bar: the room for the bars is what is left without it (1.25rem). */}
              <span className="flex min-h-0 w-full flex-1 flex-col items-center justify-end">
                <span className="tnum h-5 shrink-0 text-ink-2">{n || ""}</span>
                <span
                  aria-hidden style={{ height: `calc((100% - 1.25rem) * ${n / top})` }}
                  className={cn("min-h-0.5 w-full max-w-16 shrink-0 rounded-t-[3px]", at === i + 1 ? "bg-accent" : "bg-rule group-hover:bg-ink-2")}
                />
              </span>
              <span className={cn("tnum", at === i + 1 ? "font-semibold text-ink" : "text-ink-2")}>{i + 1}</span>
            </button>
          ))}
        </div>
      </div>
      <div className="flex flex-col gap-2">
        <p className="m-0 text-ui text-ink-2">
          {images.length === 0 ? t("depth.noImages", { b: at }) : t("depth.images", { b: at, n: images.length, wrong })}
          {images.length > IMAGES && ` ${t("dyn.listShowing", { shown: IMAGES })}`}
        </p>
        <ul className="m-0 grid list-none grid-cols-6 gap-2 p-0 sm:grid-cols-8 lg:grid-cols-12">
          {images.slice(0, IMAGES).map((i) => {
            const name = `${nameOf(view, view.group![i]!)}, ${t(e.correct![i] ? "emb.right" : "emb.wrong").toLowerCase()}`;
            return (
              <li key={i}>
                <Link to={`../errors?view=samples&epoch=${e.epoch}&pos=${i}`} aria-label={`#${i}: ${name}`} title={name} className="block">
                  <img
                    src={sampleImageUrl(runId, i, "tissue", null, 96)} alt="" loading="lazy"
                    className={cn("aspect-square w-full rounded-image object-cover", !e.correct![i] && "outline-2 outline-offset-1 outline-critical")}
                  />
                </Link>
              </li>
            );
          })}
        </ul>
      </div>
    </section>
  );
}

function Classes({ view, e }: { view: Depth; e: DepthEpoch }) {
  const t = useT();
  const total = view.blocks!.length;
  const rows = byClass(view, e);
  if (rows.length < 2) return null;
  return (
    <section className="flex flex-col gap-3">
      <h3 className="m-0 text-base font-semibold">{t("depth.classes")}</h3>
      <ul aria-label={t("depth.classes")} className="m-0 grid max-w-3xl list-none grid-cols-[minmax(0,14rem)_minmax(0,1fr)_auto] gap-x-4 gap-y-2 p-0 text-ui">
        {rows.map((r) => (
          <li key={r.group} className="col-span-3 grid grid-cols-subgrid items-center">
            <span className="truncate" title={nameOf(view, r.group)}>{nameOf(view, r.group)}</span>
            <span aria-hidden className="h-1.5 rounded-full bg-rule-soft">
              <span className="block h-full rounded-full bg-accent" style={{ width: `${(100 * r.half) / total}%` }} />
            </span>
            <span className="tnum text-right text-ink-2">{t("depth.classRow", { b: r.half, n: r.count })}</span>
          </li>
        ))}
      </ul>
      <p className="m-0 text-xs text-ink-2">{t("depth.classesNote")}</p>
    </section>
  );
}
