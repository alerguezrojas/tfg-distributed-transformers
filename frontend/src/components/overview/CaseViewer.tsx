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
    >
      <div className="relative">
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-x-5 -bottom-5 top-16 rounded-[48px] opacity-90 blur-[28px] sm:left-[120px]"
          style={{
            background:
              "radial-gradient(60% 60% at 65% 45%, color-mix(in srgb, var(--accent) 20%, transparent), color-mix(in srgb, var(--val-loss) 10%, transparent) 55%, transparent 80%)",
          }}
        />
        <figure className="relative m-0 overflow-hidden rounded-surface bg-surface shadow-[0_1px_2px_rgb(29_29_31/0.05),0_24px_60px_rgb(29_29_31/0.08)]">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-2 border-b border-rule-soft px-5 py-3.5">
            <span className="text-sm font-semibold">
              {t("case.caseN", { n: sel + 1 })}
              {cur.sample_id ? <span className="font-normal text-ink-2">{t("case.sample", { id: cur.sample_id.slice(0, 8) })}</span> : null}
            </span>
            <span className="text-ui text-ink-2">{cur.provider ? t("case.provider", { provider: cur.provider }) : t("case.split")}</span>
            {cur.has_cam && (
              <Segmented
                label={t("case.layerLabel")}
                options={LAYERS.map((l) => ({ value: l.value, label: t(l.label) }))}
                value={shown}
                onChange={setLayer}
                className="ml-auto"
              />
            )}
          </div>
          <div className="flex flex-wrap">
            <div className="min-w-0 flex-[1_1_420px] p-5">
              <CaseImage
                key={`${sel}-${shown}`}
                src={caseImageUrl(runId, cur.index, shown, shown === "cam" ? epoch ?? null : null)}
                alt={t("case.alt", { n: sel + 1, label: name(cur.label) }) + (shown === "cam" ? t("case.altCam") : "")}
              />
              <p className="mt-2.5 text-[13px] leading-5 text-ink-2">
                {shown === "cam"
                  ? t("case.capCam", { epoch })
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
            <div className="flex min-w-0 flex-[1_1_300px] flex-col gap-5 px-5 pt-0 pb-5 sm:pt-5 sm:pr-6 sm:pl-1">
              <div className="grid grid-cols-2 gap-3">
                <div className="min-w-0 rounded-[16px] bg-page px-4 py-3.5">
                  <div className="text-[13px] text-ink-2">{t("case.label")}</div>
                  <div className="text-2xl leading-8 font-semibold tracking-[-0.01em] [overflow-wrap:anywhere]">{name(cur.label)}</div>
                  {cur.detail && <div className="text-[13px] text-ink-2">{cur.detail}</div>}
                </div>
                <div className={cn("min-w-0 rounded-[16px] px-4 py-3.5", wrong ? "bg-critical-soft" : "bg-good-soft")}>
                  <div className="text-[13px] text-ink-2">{t("case.model", { epoch })}</div>
                  <div className={cn("text-2xl leading-8 font-semibold tracking-[-0.01em] [overflow-wrap:anywhere]", wrong ? "text-critical" : "text-good")}>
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
                <div role="group" aria-label={t("case.chooseLabel")} className="grid grid-cols-8 gap-1.5">
                  {cases.map((c, i) => (
                    <Thumb key={c.index} runId={runId} c={c} position={i} on={i === sel} classes={classes} onPick={() => setSel(i)} />
                  ))}
                </div>
              </div>
            </div>
          </div>
        </figure>
      </div>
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
              <div className="h-2.5 rounded-[5px] bg-surface-2">
                <div
                  className={cn("h-2.5 rounded-[5px]", isLabel && "bg-serious")}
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
        "relative aspect-square min-w-0 cursor-pointer overflow-hidden rounded-[10px] border-2 bg-surface-2 p-0",
        on ? "border-accent" : "border-transparent",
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
        className="block size-full object-cover"
      />
      <span
        className={cn(
          "absolute bottom-[3px] left-[3px] rounded-[5px] px-1 py-[3px] text-[10px] leading-none font-semibold",
          wrong ? "bg-serious text-on-accent" : "bg-white/90 text-[#1d1d1f]",
        )}
      >
        {thumbTag(c, classes)}
      </span>
    </button>
  );
}
