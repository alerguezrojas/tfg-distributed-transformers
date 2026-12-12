import { useQuery } from "@tanstack/react-query";
import { useLiveMs } from "../../lib/live";
import { useT } from "../../i18n";
import { api, caseImageUrl, type CaseSet, type ClassReport } from "../../lib/api";
import { classTag, exampleOf } from "../../lib/cases";
import {
  cellTitle,
  fmtRecall,
  isDeepCell,
  nearbySentence,
  recallSentence,
  rowLabel,
  rowShare,
  shadePercent,
} from "../../lib/classes";
import { fmtInt } from "../../lib/format";
import { cn } from "../../lib/utils";
import { Section } from "../ui/primitives";

/** "Grade by grade" (ordered classes) or "Class by class": a card per class with an example, its
 * recall and its support, and the confusion matrix of the full validation set. It renders
 * nothing while loading, on error, or when the run has no full-validation report (no monitor, or
 * a task the view does not cover). The example images come from the case panel; a class the
 * panel does not have gets its card without an image. */
export function ClassSection({ runId }: { runId: string }) {
  const live = useLiveMs(runId);
  const report = useQuery({ queryKey: ["classes", runId], queryFn: () => api.classes(runId), refetchInterval: live });
  const panel = useQuery({ queryKey: ["cases", runId], queryFn: () => api.cases(runId), refetchInterval: live });
  const r = report.data;
  if (!r?.available || r.classes.length === 0 || r.epoch == null) return null;
  return <Classes runId={runId} r={r} epoch={r.epoch} panel={panel.data?.available ? panel.data : null} />;
}

function Classes({ runId, r, epoch, panel }: { runId: string; r: ClassReport; epoch: number; panel: CaseSet | null }) {
  const t = useT();
  const total = r.support.reduce((s, n) => s + n, 0);
    const sentences = [nearbySentence(r), recallSentence(r)].filter(Boolean).join(" ");
  return (
    <Section
      id="classes"
      title={t(r.ordinal ? "classes.titleGrade" : "classes.titleClass")}
      description={t("classes.desc", { unit: t(r.ordinal ? "classes.unitGrade" : "classes.unitClass"), total: fmtInt(total), epoch, sentences }).trim()}
    >
      <div className="flex flex-col gap-4">
        <ul className="m-0 grid list-none grid-cols-[repeat(auto-fit,minmax(min(100%,160px),1fr))] gap-4 p-0">
          {r.classes.map((name, i) => (
            <ClassCard key={name} runId={runId} r={r} i={i} panel={panel} />
          ))}
        </ul>
        <Matrix r={r} epoch={epoch} total={total} />
      </div>
    </Section>
  );
}

function ClassCard({ runId, r, i, panel }: { runId: string; r: ClassReport; i: number; panel: CaseSet | null }) {
  const t = useT();
  const name = r.classes[i];
  const at = panel ? exampleOf(panel.cases, i) : -1;
  const example = panel && at >= 0 ? panel.cases[at] : null;
  const recall = r.recall[i];
  const caption = [example?.detail, t("classes.inValidation", { n: fmtInt(r.support[i] ?? 0) })].filter(Boolean).join(", ");
  return (
    <li className="m-0 flex flex-col rounded-[22px] bg-surface p-2.5 pb-4">
      {example && (
        <img
          src={caseImageUrl(runId, example.index, "tissue", null)}
          alt={t("classes.example", { name: name ?? "" }) + (example.detail ? `, ${example.detail}` : "")}
          loading="lazy"
          decoding="async"
          className="block aspect-square w-full rounded-[14px] bg-surface-2 object-cover"
        />
      )}
      <div className={cn("px-1.5", example ? "pt-3.5" : "pt-2")}>
        <div className="flex items-baseline justify-between gap-2">
          <span className="text-[17px] leading-6 font-semibold [overflow-wrap:anywhere]">{name}</span>
          <span className="text-[17px] font-semibold text-accent">{fmtRecall(recall)}</span>
        </div>
        <div className="mt-2 h-1.5 rounded-[3px] bg-rule-soft" role="img" aria-label={t("classes.recall", { value: fmtRecall(recall) })}>
          <div className="h-1.5 rounded-[3px] bg-accent" style={{ width: `${recall != null ? (recall * 100).toFixed(1) : 0}%` }} />
        </div>
        <div className="mt-2 text-[13px] leading-5 text-ink-2">{caption}</div>
      </div>
    </li>
  );
}

/** Rows are the label, columns the model's answer; the shade is the share of the row. */
function Matrix({ r, epoch, total }: { r: ClassReport; epoch: number; total: number }) {
  const t = useT();
  return (
    <figure className="m-0 rounded-surface bg-surface p-5 sm:p-7">
      <figcaption className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
        <span className="text-[17px] font-semibold">{t("classes.matrix", { epoch })}</span>
        <span className="text-ui text-ink-2">
          {t("classes.matrixNote", { total: fmtInt(total) })}
        </span>
      </figcaption>
      <div className="mt-5 overflow-x-auto">
        <table className="w-full border-separate border-spacing-1 text-ui" style={{ minWidth: 120 + r.classes.length * 44 }}>
          <caption className="sr-only">{t("classes.matrixCaption")}</caption>
          <thead>
            <tr>
              <th scope="col" className="w-[88px] pb-1 text-left align-bottom text-[13px] font-normal text-ink-2">
                {t("case.label")}
              </th>
              {r.classes.map((name, j) => (
                <th key={name} scope="col" title={name} className="pb-1 text-center font-normal text-ink-2">
                  {classTag(r.classes, j)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {r.confusion.map((row, i) => (
              <tr key={r.classes[i]}>
                <th scope="row" className="pr-2 text-left font-normal text-ink-2 [overflow-wrap:anywhere]">
                  {rowLabel(r.classes, i)}
                </th>
                {row.map((n, j) => {
                  const share = rowShare(row, n);
                  return (
                    <td
                      key={r.classes[j]}
                      title={cellTitle(r.classes, i, j, n, row.reduce((s, x) => s + x, 0))}
                      className={cn("h-[46px] rounded-[10px] text-center", i === j && "font-semibold", isDeepCell(share) ? "text-on-accent" : "text-ink")}
                      style={{ background: `color-mix(in srgb, var(--accent) ${shadePercent(share)}%, var(--surface-2))` }}
                    >
                      {n}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
        <p className="mt-2.5 text-[13px] text-ink-2">{t("classes.matrixFoot")}</p>
      </div>
    </figure>
  );
}
