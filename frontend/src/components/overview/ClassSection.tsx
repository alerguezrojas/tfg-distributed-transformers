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
  rowShare,
  shadePercent,
} from "../../lib/classes";
import { fmtInt } from "../../lib/format";
import { cn } from "../../lib/utils";
import { Section } from "../ui/primitives";

/** "Grade by grade" (ordered classes) or "Class by class": the confusion matrix of the full
 * validation set, each row with an example of the class, its support and its recall. It renders
 * nothing while loading, on error, or when the run has no full-validation report (no monitor, or
 * a task the view does not cover). The example images come from the case panel; a class the
 * panel does not have gets its row without an image. */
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
      <ClassFigure runId={runId} r={r} epoch={epoch} total={total} panel={panel} />
    </Section>
  );
}

/** The confusion matrix as a figure: each row opens with an example of the class, its name and
 * its support, then the model's answers (the shade is the share of the row) and the recall. */
function ClassFigure({ runId, r, epoch, total, panel }: { runId: string; r: ClassReport; epoch: number; total: number; panel: CaseSet | null }) {
  const t = useT();
  const withImages = panel != null && r.classes.some((_, i) => exampleOf(panel.cases, i) >= 0);
  return (
    <figure className="m-0">
      <div className="overflow-x-auto">
        <table className="w-full table-fixed border-separate border-spacing-[3px] text-ui" style={{ minWidth: 420 + r.classes.length * 48 }}>
          <caption className="sr-only">{t("classes.matrixCaption")}</caption>
          <colgroup>
            {withImages && <col className="w-15" />}
            <col className="w-44" />
            {r.classes.map((name) => <col key={name} />)}
            <col className="w-40" />
          </colgroup>
          <thead>
            <tr className="text-xs text-ink-2">
              <th scope="col" colSpan={withImages ? 2 : 1} className="pb-1.5 text-left align-bottom font-normal">
                {t("case.label")}
              </th>
              {r.classes.map((name, j) => (
                <th key={name} scope="col" title={name} className="pb-1.5 text-center align-bottom font-normal">
                  {classTag(r.classes, j)}
                </th>
              ))}
              <th scope="col" className="pb-1.5 pl-6 text-left align-bottom font-normal">
                {t("classes.colRecall")}
              </th>
            </tr>
          </thead>
          <tbody>
            {r.confusion.map((row, i) => (
              <ClassRow key={r.classes[i]} runId={runId} r={r} i={i} row={row} panel={panel} withImages={withImages} />
            ))}
          </tbody>
        </table>
      </div>
      <figcaption className="mt-3 max-w-prose text-ui text-ink-2">
        {t("classes.matrix", { epoch })}. {t("classes.matrixNote", { total: fmtInt(total) })}. {t("classes.matrixFoot")}
      </figcaption>
    </figure>
  );
}

function ClassRow({ runId, r, i, row, panel, withImages }: { runId: string; r: ClassReport; i: number; row: number[]; panel: CaseSet | null; withImages: boolean }) {
  const t = useT();
  const name = r.classes[i] ?? "";
  const at = panel ? exampleOf(panel.cases, i) : -1;
  const example = panel && at >= 0 ? panel.cases[at] : null;
  const recall = r.recall[i];
  const support = row.reduce((s, x) => s + x, 0);
  return (
    <tr>
      {withImages && (
        <td className="py-px pr-3">
          {example && (
            <img
              src={caseImageUrl(runId, example.index, "tissue", null)}
              alt={t("classes.example", { name }) + (example.detail ? `, ${example.detail}` : "")}
              loading="lazy"
              decoding="async"
              className="block size-12 rounded-image bg-surface-2 object-cover"
            />
          )}
        </td>
      )}
      <th scope="row" className="pr-4 text-left leading-[18px] font-normal">
        <span className="block font-semibold [overflow-wrap:anywhere]">{name}</span>
        {example?.detail && <span className="block truncate text-xs text-ink-2">{example.detail}</span>}
        <span className="block truncate text-xs text-ink-2">{t("classes.inValidation", { n: fmtInt(r.support[i] ?? 0) })}</span>
      </th>
      {row.map((n, j) => {
        const share = rowShare(row, n);
        return (
          <td
            key={r.classes[j]}
            title={cellTitle(r.classes, i, j, n, support)}
            className={cn("tnum h-[50px] rounded-[8px] text-center", i === j && "font-semibold", isDeepCell(share) ? "text-on-accent" : "text-ink")}
            style={{ background: `color-mix(in srgb, var(--accent) ${shadePercent(share)}%, var(--surface-2))` }}
          >
            {n}
          </td>
        );
      })}
      <td className="pl-6">
        <div className="flex items-center gap-2.5" role="img" aria-label={t("classes.recall", { value: fmtRecall(recall) })}>
          <span className="tnum w-9 text-right font-semibold">{fmtRecall(recall)}</span>
          <span className="relative h-1.5 min-w-0 flex-1 overflow-hidden rounded-full bg-surface-2">
            <span className="absolute inset-y-0 left-0 rounded-full bg-ink" style={{ width: `${recall != null ? (recall * 100).toFixed(1) : 0}%` }} />
          </span>
        </div>
      </td>
    </tr>
  );
}
