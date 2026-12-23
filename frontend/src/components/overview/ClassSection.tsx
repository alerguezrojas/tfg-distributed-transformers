import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { useLiveMs } from "../../lib/live";
import { useT } from "../../i18n";
import { api, caseImageUrl, type CaseSet, type ClassReport } from "../../lib/api";
import { exampleOf } from "../../lib/cases";
import { fmtRecall, nearbySentence, recallSentence, topMistake } from "../../lib/classes";
import { fmtInt } from "../../lib/format";
import { cn } from "../../lib/utils";
import { Section, TD, TH } from "../ui/primitives";

/** "Grade by grade" (ordered classes) or "Class by class": on the full validation set, how often the
 * model gets each class right and its most common mistake. It renders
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
      actions={
        <Link to="errors?view=confusion" className="text-ui">
          {t("classes.toMatrix")}
        </Link>
      }
    >
      <ClassTable runId={runId} r={r} panel={panel} />
    </Section>
  );
}

/** Each class with an example, how often the model gets it right and what it takes it for when it
 * does not. The whole matrix is in Errors. */
function ClassTable({ runId, r, panel }: { runId: string; r: ClassReport; panel: CaseSet | null }) {
  const t = useT();
  const withImages = panel != null && r.classes.some((_, i) => exampleOf(panel.cases, i) >= 0);
  return (
    <div className="overflow-x-auto">
      <table className="w-full border-separate border-spacing-0 text-ui">
        <caption className="sr-only">{t("classes.caption")}</caption>
        <thead>
          <tr>
            <th scope="col" colSpan={withImages ? 2 : 1} className={TH}>
              {t("case.label")}
            </th>
            <th scope="col" className={cn(TH, "text-right max-sm:hidden")}>
              {t("classes.colSamples")}
            </th>
            <th scope="col" className={cn(TH, "w-[22%] min-w-32")}>
              {t("classes.colRecall")}
            </th>
            <th scope="col" className={TH}>
              {t("classes.colMistake")}
            </th>
          </tr>
        </thead>
        <tbody>
          {r.classes.map((name, i) => (
            <ClassRow key={name} runId={runId} r={r} i={i} panel={panel} withImages={withImages} />
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ClassRow({ runId, r, i, panel, withImages }: { runId: string; r: ClassReport; i: number; panel: CaseSet | null; withImages: boolean }) {
  const t = useT();
  const name = r.classes[i] ?? "";
  const at = panel ? exampleOf(panel.cases, i) : -1;
  const example = panel && at >= 0 ? panel.cases[at] : null;
  const recall = r.recall[i];
  const mistake = topMistake(r.confusion[i] ?? [], i);
  return (
    <tr className="group">
      {withImages && (
        <td className={cn(TD, "w-15")}>
          {example && (
            <img
              src={caseImageUrl(runId, example.index, "tissue", null)}
              alt={t("classes.example", { name }) + (example.detail ? `, ${example.detail}` : "")}
              loading="lazy"
              decoding="async"
              className="block size-10 rounded-[6px] bg-surface-2 object-cover"
            />
          )}
        </td>
      )}
      <th scope="row" className={cn(TD, "text-left align-middle font-normal")}>
        <span className="block font-medium [overflow-wrap:anywhere]">{name}</span>
        {example?.detail && <span className="block text-xs text-ink-2">{example.detail}</span>}
      </th>
      <td className={cn(TD, "tnum text-right align-middle max-sm:hidden")}>{fmtInt(r.support[i] ?? 0)}</td>
      <td className={cn(TD, "align-middle")}>
        <div className="flex items-center gap-2.5" role="img" aria-label={t("classes.recall", { value: fmtRecall(recall) })}>
          <span className="tnum w-9 text-right font-semibold">{fmtRecall(recall)}</span>
          <span className="relative h-1.5 min-w-0 flex-1 bg-surface-2">
            <span className="absolute inset-y-0 left-0 bg-accent" style={{ width: `${recall != null ? (recall * 100).toFixed(1) : 0}%` }} />
          </span>
        </div>
      </td>
      <td className={cn(TD, "align-middle")}>
        {mistake ? (
          <>
            {r.classes[mistake.to]} <span className="tnum text-ink-2">{t("classes.mistakeN", { n: fmtInt(mistake.n), total: fmtInt(mistake.errors) })}</span>
          </>
        ) : (
          <span className="text-ink-2">{t("classes.noMistake")}</span>
        )}
      </td>
    </tr>
  );
}
