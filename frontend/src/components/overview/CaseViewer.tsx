import { useQuery } from "@tanstack/react-query";
import { useLiveMs } from "../../lib/live";
import { useState } from "react";
import { useT } from "../../i18n";
import { api, caseImageUrl, type Case, type CaseSet } from "../../lib/api";
import {
  barWidth,
  caseName,
  caseVerdict,
  countLine,
  fmtProb,
  initialCase,
  isMisclassified,
  misclassifiedCount,
  thumbTag,
} from "../../lib/cases";
import { cn } from "../../lib/utils";
import { Section, Segmented } from "../ui/primitives";
import { CamStrip } from "./CamStrip";

type Layer = "tissue" | "cam";

const LAYERS = [
  { value: "tissue", label: "case.layerImage" },
  { value: "cam", label: "case.layerCam" },
] as const;

const SOFT_ACCENT = "color-mix(in srgb, var(--accent) 40%, var(--surface))";

/** "Case by case": the samples the monitor follows with Grad-CAM, one at a time in a large view
 * with the label, the model's answer and its probabilities, and a grid with all of them. It
 * renders nothing while loading, on error, or when the run has no cases (no monitor, or a task
 * the view does not cover). */
export function CaseViewer({ runId }: { runId: string }) {
  const live = useLiveMs(runId);
  const q = useQuery({ queryKey: ["cases", runId], queryFn: () => api.cases(runId), refetchInterval: live });
  const set = q.data;
  if (!set?.available || set.cases.length === 0) return null;
  return <Viewer key={runId} runId={runId} set={set} />;
}

function Viewer({ runId, set }: { runId: string; set: CaseSet }) {
  const t = useT();
  const { cases, classes, ordinal, epoch } = set;
  const [sel, setSel] = useState(() => initialCase(cases));
  const [layer, setLayer] = useState<Layer>("cam");
  const cur = cases[sel] ?? cases[0];
  if (!cur) return null;
  const shown: Layer = layer === "cam" && cur.has_cam ? "cam" : "tissue";
  const wrong = isMisclassified(cur);
  const name = (i: number) => classes[i] ?? String(i);
  const hint = cases.some((c) => c.has_cam) ? ` ${t("case.hint")}` : "";
  const description = t(ordinal ? "case.descOrd" : "case.desc", { n: cases.length, epoch }) + hint;

  return (
    <Section
      id="case"
      title={t("case.title")}
      description={description}
      actions={
        cur.has_cam ? (
          <Segmented
            label={t("case.layerLabel")}
            options={LAYERS.map((l) => ({ value: l.value, label: t(l.label) }))}
            value={shown}
            onChange={setLayer}
          />
        ) : undefined
      }
    >
        <figure className="m-0">
          <div className="grid gap-x-8 gap-y-5 md:grid-cols-[minmax(0,25rem)_minmax(0,1fr)]">
            <div className="min-w-0">
              <CaseImage
                key={`${sel}-${shown}`}
                src={caseImageUrl(runId, cur.index, shown, shown === "cam" ? epoch ?? null : null)}
                alt={t("case.alt", { n: sel + 1, label: name(cur.label) }) + (shown === "cam" ? t("case.altCam") : "")}
              />
              <p className="mt-2.5 text-[13px] leading-5 text-ink-2">
                {shown === "cam"
                  ? `${t("case.capCam", { epoch })} ${t("cam.caveat")}`
                  : set.image_source === "dataset"
                    ? t("case.capDataset")
                    : t("case.capMonitor")}
                {set.image_source === "thumbnail" && (
                  <>
                    {" "}
                    {t("case.thumbnail")}
                  </>
                )}
              </p>
            </div>
            <div className="flex min-w-0 flex-col gap-5">
              <p className="m-0 text-ui text-ink-2">
                <span className="font-medium text-ink">{t("case.caseN", { n: sel + 1 })}</span>
                {cur.sample_id ? t("case.sample", { id: cur.sample_id.slice(0, 8) }) : null}{" "}
                {cur.provider ? t("case.provider", { provider: cur.provider }) : t("case.split")}
              </p>
              <div className="grid grid-cols-2 gap-3">
                <div className="min-w-0">
                  <div className="text-[13px] text-ink-2">{t("case.label")}</div>
                  <div className="text-xl leading-7 font-semibold [overflow-wrap:anywhere]">{name(cur.label)}</div>
                  {cur.detail && <div className="text-[13px] text-ink-2">{cur.detail}</div>}
                </div>
                <div className="min-w-0">
                  <div className="text-[13px] text-ink-2">{t("case.model", { epoch })}</div>
                  <div className={cn("text-xl leading-7 font-semibold [overflow-wrap:anywhere]", wrong ? "text-critical" : "text-good")}>
                    {name(cur.pred)}
                  </div>
                  <div className="text-[13px] text-ink-2">{caseVerdict(cur, ordinal)}</div>
                </div>
              </div>
              <Bars c={cur} name={name} wrong={wrong} />
              <div className="mt-auto">
                <div className="mb-2 flex justify-between gap-3 text-[13px] text-ink-2">
                  <span>{t("case.choose")}</span>
                  <span>{countLine(misclassifiedCount(cases), cases.length, ordinal)}</span>
                </div>
                <div role="group" aria-label={t("case.chooseLabel")} className="grid grid-cols-4 gap-x-2 gap-y-2.5 sm:grid-cols-8">
                  {cases.map((c, i) => (
                    <Thumb key={c.index} runId={runId} c={c} position={i} on={i === sel} classes={classes} onPick={() => setSel(i)} />
                  ))}
                </div>
              </div>
            </div>
          </div>
        </figure>
        {cur.has_cam && <CamStrip runId={runId} k={cur.index} />}
    </Section>
  );
}

/** The large image; when it cannot be loaded it says so instead of leaving a broken icon. */
function CaseImage({ src, alt }: { src: string; alt: string }) {
  const t = useT();
  const [broken, setBroken] = useState(false);
  return broken ? (
    <div className="flex aspect-square w-full items-center justify-center rounded-image bg-surface-2 p-6 text-center text-ui text-ink-2">
      {t("case.noImage")}
    </div>
  ) : (
    <img
      src={src}
      alt={alt}
      decoding="async"
      onError={() => setBroken(true)}
      className="block aspect-square w-full rounded-image bg-surface-2 object-cover"
    />
  );
}

function Bars({ c, name, wrong }: { c: Case; name: (i: number) => string; wrong: boolean }) {
  const t = useT();
  return (
    <div>
      <div className="text-ui font-semibold">{t("case.probs")}</div>
      <ul className="m-0 mt-2.5 flex list-none flex-col gap-2 p-0">
        {c.probs.map((p, i) => {
          const isPred = i === c.pred;
          const isLabel = wrong && i === c.label;
          return (
            <li key={i} className="grid grid-cols-[minmax(3.5rem,8.5rem)_minmax(0,1fr)_3rem] items-center gap-2.5 text-ui">
              <span className={cn("leading-4 [overflow-wrap:anywhere]", isLabel ? "font-semibold text-serious" : "text-ink-2")}>{name(i)}</span>
              <div className="h-2 bg-surface-2">
                <div
                  className={cn("h-2", isLabel && "bg-serious")}
                  style={{ width: `${barWidth(p)}%`, background: isLabel ? undefined : isPred ? "var(--accent)" : SOFT_ACCENT }}
                />
              </div>
              <span className={cn("text-right", (isPred || isLabel) && "font-semibold")}>{fmtProb(p)}</span>
            </li>
          );
        })}
      </ul>
      <p className="mt-2.5 text-[13px] leading-5 text-ink-2">
        {t("case.solid")}
        {wrong ? ` ${t("case.orange")}` : ""}
      </p>
    </div>
  );
}

function Thumb({
  runId,
  c,
  position,
  on,
  classes,
  onPick,
}: {
  runId: string;
  c: Case;
  position: number;
  on: boolean;
  classes: string[];
  onPick: () => void;
}) {
  const wrong = isMisclassified(c);
  return (
    <button
      type="button"
      onClick={onPick}
      aria-pressed={on}
      aria-label={caseName(c, position, classes)}
      className={cn(
        "flex min-w-0 cursor-pointer flex-col gap-1 p-0 text-left text-xs",
        on ? "text-ink" : "text-ink-2 hover:text-ink",
      )}
    >
      <img
        src={caseImageUrl(runId, c.index, "tissue", null)}
        alt=""
        loading="lazy"
        decoding="async"
        onError={(e) => {
          e.currentTarget.style.visibility = "hidden";
        }}
        className={cn("block aspect-square w-full rounded-[6px] bg-surface-2 object-cover", on && "outline-2 outline-offset-2 outline-ink")}
      />
      <span
        className={cn(
          "whitespace-nowrap",
          wrong && "font-medium text-serious",
        )}
      >
        {thumbTag(c, classes)}
      </span>
    </button>
  );
}
