import { useState } from "react";
import { cellSentence, cellText, cellTitle, confusionTable, countsTable, f2, fmtCount, kindWord, rowTotals, shareText, type MatrixMode } from "../../lib/errors";
import { classTag } from "../../lib/cases";
import { isDeepCell, rowLabel, shadePercent } from "../../lib/classes";
import { useT } from "../../i18n";
import type { MessageKey } from "../../i18n/en";
import { errorsApi, type ConfusionResult, type DataChoice } from "../../lib/errorsApi";
import { cn } from "../../lib/utils";
import { HowToRead, Notice } from "../inside/common";
import { Section, Segmented } from "../ui/primitives";
import { TableDetails } from "./TableDetails";
import { DataSwitch, Result, ScopeNote, ThresholdSlider, useErrorQuery } from "./common";
import { useErrors } from "./context";
import { SamplePager } from "./SamplePager";

const MODES = [
  { value: "counts", label: "err.conf.counts" },
  { value: "share", label: "err.conf.share" },
] as const satisfies readonly { value: string; label: MessageKey }[];

/** Confusion: which class the model takes for which. Click a cell to see its samples. */
export function ConfusionView() {
  const { id, scope, ov } = useErrors();
  const t = useT();
  const [mode, setMode] = useState<MatrixMode>("counts");
  const [cell, setCell] = useState<[number, number] | null>(null);
  const data: DataChoice = scope.data ?? "subset";
  const sc = { ...scope, data };
  const q = useErrorQuery(["confusion", sc.source, sc.epoch, data, sc.threshold ?? null], () => errorsApi.confusion(id, sc));
  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
        {q.data?.origin !== "csv" && <Segmented label={t("err.conf.showAs")} options={MODES.map((m) => ({ value: m.value, label: t(m.label) }))} value={mode} onChange={setMode} />}
        {scope.source === "val" && <DataSwitch value={data} />}
        {ov.task !== "multiclass" && q.data?.threshold != null && <ThresholdSlider value={q.data.threshold} />}
      </div>
      <Result q={q} what={t("err.what.confusion")}>
        {(r) => (
          <>
            <ScopeNote>{r.origin === "csv" ? r.origin_note : r.note}</ScopeNote>
            <Section title={t("err.conf.matrix")}>
              {r.reading && (
                <p className="m-0 text-ink-2">
                  <span className="font-medium text-ink">{r.reading}</span> {r.reading_detail}
                </p>
              )}
              <Matrix r={r} mode={mode} cell={cell} onCell={setCell} />
            </Section>
            {r.origin === "csv" ? null : cell ? <CellSamples r={r} cell={cell} /> : <CellHint r={r} />}
            {r.kind === "multilabel" && <TopConfusions r={r} />}
            <HowToRead>
              {r.kind === "multilabel"
                ? t("err.conf.howMulti")
                : `${t("err.conf.how")}${r.origin === "csv" ? "" : ` ${t("err.conf.howShare")}`}`}
            </HowToRead>
            <TableDetails title={t("err.conf.table")} data={confusionTable(r)} />
            {r.per_class.length > 0 && <TableDetails title={r.threshold != null ? t("err.mis.countsThr", { t: f2(r.threshold) }) : t("err.mis.countsArgmax")} data={countsTable(r)} />}
          </>
        )}
      </Result>
    </div>
  );
}

function CellHint({ r }: { r: ConfusionResult }) {
  const { scope } = useErrors();
  const t = useT();
  if (r.clickable) return <p className="m-0 text-ui text-ink-2">{t("err.conf.hint")}</p>;
  return (
    <p className="m-0 text-ui text-ink-2">
      {scope.source === "test"
        ? t("err.conf.hintTest")
        : t("err.conf.hintSubset")}
    </p>
  );
}

function Matrix({ r, mode, cell, onCell }: { r: ConfusionResult; mode: MatrixMode; cell: [number, number] | null; onCell: (c: [number, number] | null) => void }) {
  const t = useT();
  const totals = rowTotals(r);
  const many = r.classes.length > 8;
  const csv = r.origin === "csv";
  return (
    <figure className="m-0">
      <div className="overflow-x-auto p-0.5">
        <table className="w-full table-fixed border-separate border-spacing-0 text-ui" style={{ minWidth: 240 + r.classes.length * (many ? 44 : 60) }}>
          <caption className="sr-only">{t("err.conf.caption", { rows: t(r.kind === "multilabel" ? "err.conf.labelledClass" : "err.conf.trueClassLower") })}</caption>
          <colgroup>
            <col className="w-44" />
            {r.classes.map((name) => <col key={name} />)}
            {!csv && <col className="w-20" />}
          </colgroup>
          <thead>
            <tr className="text-xs text-ink-2">
              <th scope="col" className="pb-1.5 text-left align-bottom font-normal">
                {kindWord(r.kind)}
              </th>
              {r.classes.map((name, j) => (
                <th key={name} scope="col" title={name} className="pb-1.5 text-center align-bottom font-normal">
                  {classTag(r.classes, j)}
                </th>
              ))}
              {!csv && <th scope="col" className="pb-1.5 text-right align-bottom font-normal">{t("err.conf.total")}</th>}
            </tr>
          </thead>
          <tbody>
            {r.matrix.map((row, i) => (
              <tr key={r.classes[i]}>
                <th scope="row" className="pr-3 text-left leading-[18px] font-semibold [overflow-wrap:anywhere]">
                  {rowLabel(r.classes, i)}
                </th>
                {row.map((n, j) => {
                  const total = totals[i] ?? 0;
                  // The CSV already holds the share of the true class; counts are turned into it.
                  const share = csv ? n : total > 0 ? n / total : 0;
                  const text = csv ? shareText(n) : cellText(mode, n, total);
                  const title = csv
                    ? t("err.conf.csvCell", { kind: kindWord(r.kind), a: r.classes[i] ?? "", b: r.classes[j] ?? "", pct: (100 * n).toFixed(1) })
                    : cellTitle(r, i, j, n, total);
                  const on = cell?.[0] === i && cell[1] === j;
                  const style = { background: `color-mix(in srgb, var(--accent) ${shadePercent(share)}%, var(--surface-2))` };
                  const cls = cn(
                    "relative flex w-full items-center justify-center",
                    many ? "h-9" : "h-[50px]",
                    i === j && "font-semibold",
                    isDeepCell(share) ? "text-on-accent" : "text-ink",
                    on && "z-[1] outline-2 outline-ink",
                  );
                  return (
                    <td key={r.classes[j]} className="border border-surface p-0">
                      {r.clickable ? (
                        <button type="button" className={cn(cls, "cursor-pointer hover:outline hover:outline-ink")} style={style} aria-pressed={on} title={title} onClick={() => onCell(on ? null : [i, j])}>
                          {text}
                        </button>
                      ) : (
                        <div className={cls} style={style} title={title}>
                          {text}
                        </div>
                      )}
                    </td>
                  );
                })}
                {!csv && <td className="text-right text-ink-2">{fmtCount(totals[i] ?? 0)}</td>}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <figcaption className="mt-3 max-w-prose text-ui text-ink-2">{t("err.conf.foot")}</figcaption>
    </figure>
  );
}

/** The samples of the clicked cell, with their images and probabilities. */
function CellSamples({ r, cell }: { r: ConfusionResult; cell: [number, number] }) {
  const t = useT();
  const [i, j] = cell;
  const total = (r.matrix[i]?.[j] ?? 0) as number;
  return (
    <section aria-label={t("err.conf.cellAria")} className="flex flex-col gap-3">
      <h3 className="m-0 text-base font-semibold">{cellSentence(r, i, j, total, Math.min(total, 24))}</h3>
      {r.kind === "multilabel" && <p className="m-0 text-ui text-ink-2">{t("err.conf.multiNote")}</p>}
      {total === 0 ? (
        <Notice>{t("err.conf.emptyCell")}</Notice>
      ) : (
        <SamplePager key={`${i}-${j}`} fixed={{ trueClass: i, predClass: j }} pageSize={24} />
      )}
    </section>
  );
}

function TopConfusions({ r }: { r: ConfusionResult }) {
  const tr = useT();
  if (r.top_confusions.length === 0) return <Notice>{tr("err.conf.noPairs")}</Notice>;
  const max = Math.max(...r.top_confusions.map((t) => t.lift), 1);
  return (
    <section className="flex flex-col gap-3">
      <div>
        <h3 className="m-0 text-base font-semibold">{tr("err.conf.pairs")}</h3>
        <p className="m-0 max-w-3xl text-ui text-ink-2">
          {tr("err.conf.pairsNote")}
        </p>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full border-separate border-spacing-0 text-ui">
          <caption className="sr-only">{tr("err.conf.pairsCaption")}</caption>
          <thead>
            <tr>
              {(["err.conf.colPresent", "err.conf.colAlso", "err.conf.colShare", "err.conf.colLift"] as const).map((h, k) => (
                <th key={h} scope="col" className={cn("h-8 border-b border-rule-soft px-3 text-xs font-medium text-ink-2", k < 2 ? "text-left" : "text-right")}>
                  {tr(h)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {r.top_confusions.map((t) => (
              <tr key={`${t.true}-${t.pred}`}>
                <td className="h-9 border-b border-rule-soft px-3 [overflow-wrap:anywhere]">{t.true}</td>
                <td className="h-9 border-b border-rule-soft px-3 [overflow-wrap:anywhere]">{t.pred}</td>
                <td className="h-9 border-b border-rule-soft px-3 text-right">{`${Math.round(t.value * 100)}%`}</td>
                <td className="h-9 border-b border-rule-soft px-3 text-right">
                  <span className="inline-flex items-center justify-end gap-2">
                    <span aria-hidden className="inline-block h-1.5 rounded-[1px] bg-accent" style={{ width: `${Math.max(4, (t.lift / max) * 80)}px` }} />
                    {f2(t.lift)}
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
