import { useState } from "react";
import { cellSentence, cellText, cellTitle, confusionTable, countsTable, f2, rowTotals, shareText, type MatrixMode } from "../../lib/errors";
import { classTag } from "../../lib/cases";
import { isDeepCell, rowLabel, shadePercent } from "../../lib/classes";
import { errorsApi, type ConfusionResult, type DataChoice } from "../../lib/errorsApi";
import { cn } from "../../lib/utils";
import { HowToRead, Notice } from "../inside/common";
import { Panel, Segmented } from "../ui/primitives";
import { TableDetails } from "./TableDetails";
import { DataSwitch, Result, ScopeNote, ThresholdSlider, useErrorQuery } from "./common";
import { useErrors } from "./context";
import { SamplePager } from "./SamplePager";

const MODES = [
  { value: "counts", label: "Counts" },
  { value: "share", label: "Share of the true class" },
] as const;

/** Confusion: which class the model takes for which. Click a cell to see its samples. */
export function ConfusionView() {
  const { id, scope, ov } = useErrors();
  const [mode, setMode] = useState<MatrixMode>("counts");
  const [cell, setCell] = useState<[number, number] | null>(null);
  const data: DataChoice = scope.data ?? "subset";
  const sc = { ...scope, data };
  const q = useErrorQuery(["confusion", sc.source, sc.epoch, data, sc.threshold ?? null], () => errorsApi.confusion(id, sc));
  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
        {q.data?.origin !== "csv" && <Segmented label="Show the matrix as" options={MODES} value={mode} onChange={setMode} />}
        {scope.source === "val" && <DataSwitch value={data} />}
        {ov.task !== "multiclass" && q.data?.threshold != null && <ThresholdSlider value={q.data.threshold} />}
      </div>
      <Result q={q} what="the confusion matrix">
        {(r) => (
          <>
            <ScopeNote>{r.origin === "csv" ? r.origin_note : r.note}</ScopeNote>
            {r.reading && (
              <div>
                <p className="m-0 text-[19px] leading-7 font-semibold">{r.reading}</p>
                {r.reading_detail && <p className="m-0 text-ink-2">{r.reading_detail}</p>}
              </div>
            )}
            <Matrix r={r} mode={mode} cell={cell} onCell={setCell} />
            {r.origin === "csv" ? null : cell ? <CellSamples r={r} cell={cell} /> : <CellHint r={r} />}
            {r.kind === "multilabel" && <TopConfusions r={r} />}
            <HowToRead>
              {r.kind === "multilabel"
                ? "Each row is a class that is really present; each column, a class the model also predicts. A sample with several labels counts in several cells, and the diagonal is the recall of the class."
                : `Each row is the true class and each column what the model said. The diagonal is right answers; every other cell is a mistake, darker the more frequent.${r.origin === "csv" ? "" : " Switch to the share to compare classes of different size."}`}
            </HowToRead>
            <TableDetails title="Matrix as a table" data={confusionTable(r)} />
            {r.per_class.length > 0 && <TableDetails title={`Counts of each class ${r.threshold != null ? `at threshold ${f2(r.threshold)}` : "at the argmax"}`} data={countsTable(r)} />}
          </>
        )}
      </Result>
    </div>
  );
}

function CellHint({ r }: { r: ConfusionResult }) {
  const { scope } = useErrors();
  if (r.clickable) return <p className="m-0 text-ui text-ink-2">Click a cell to see the samples in it.</p>;
  return (
    <p className="m-0 text-ui text-ink-2">
      {scope.source === "test"
        ? "The test predictions keep no images, so a cell cannot list its samples. Choose the validation source."
        : "Choose the monitored subset to open the samples of a cell: only those have their image stored."}
    </p>
  );
}

function Matrix({ r, mode, cell, onCell }: { r: ConfusionResult; mode: MatrixMode; cell: [number, number] | null; onCell: (c: [number, number] | null) => void }) {
  const totals = rowTotals(r);
  const many = r.classes.length > 8;
  return (
    <Panel className="p-4 sm:p-6">
      <div className="overflow-x-auto">
        <table className="border-separate border-spacing-1 text-ui" style={{ minWidth: 120 + r.classes.length * (many ? 48 : 64) }}>
          <caption className="sr-only">Rows: {r.kind === "multilabel" ? "labelled class" : "true class"}. Columns: class predicted by the model.</caption>
          <thead>
            <tr>
              <th scope="col" className="w-[96px] pb-1 text-left align-bottom text-[13px] font-normal text-ink-2">
                {r.kind === "multilabel" ? "Labelled" : "True"}
              </th>
              {r.classes.map((name, j) => (
                <th key={name} scope="col" title={name} className="pb-1 text-center font-normal text-ink-2">
                  {classTag(r.classes, j)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {r.matrix.map((row, i) => (
              <tr key={r.classes[i]}>
                <th scope="row" className="pr-2 text-left font-normal text-ink-2 [overflow-wrap:anywhere]">
                  {rowLabel(r.classes, i)}
                </th>
                {row.map((n, j) => {
                  const csv = r.origin === "csv";
                  const total = totals[i] ?? 0;
                  // The CSV already holds the share of the true class; counts are turned into it.
                  const share = csv ? n : total > 0 ? n / total : 0;
                  const text = csv ? shareText(n) : cellText(mode, n, total);
                  const title = csv
                    ? `${r.kind === "multilabel" ? "Labelled" : "True"} ${r.classes[i]}, predicted ${r.classes[j]}: ${(100 * n).toFixed(1)}% of the class`
                    : cellTitle(r, i, j, n, total);
                  const on = cell?.[0] === i && cell[1] === j;
                  const style = { background: `color-mix(in srgb, var(--accent) ${shadePercent(share)}%, var(--surface-2))` };
                  const cls = cn(
                    "h-[46px] w-full rounded-[10px] text-center",
                    i === j && "font-semibold",
                    isDeepCell(share) ? "text-on-accent" : "text-ink",
                    on && "outline-2 outline-ink",
                  );
                  return (
                    <td key={r.classes[j]} className="p-0">
                      {r.clickable ? (
                        <button type="button" className={cn(cls, "cursor-pointer")} style={style} aria-pressed={on} title={title} onClick={() => onCell(on ? null : [i, j])}>
                          {text}
                        </button>
                      ) : (
                        <div className={cn(cls, "flex items-center justify-center")} style={style} title={title}>
                          {text}
                        </div>
                      )}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
        <p className="mt-2.5 text-[13px] text-ink-2">Columns: class predicted by the model. Shade is the share of the row.</p>
      </div>
    </Panel>
  );
}

/** The samples of the clicked cell, with their images and probabilities. */
function CellSamples({ r, cell }: { r: ConfusionResult; cell: [number, number] }) {
  const [i, j] = cell;
  const total = (r.matrix[i]?.[j] ?? 0) as number;
  return (
    <section aria-label="Samples of the selected cell" className="flex flex-col gap-3">
      <h3 className="m-0 text-base font-semibold">{cellSentence(r, i, j, total, Math.min(total, 24))}</h3>
      {r.kind === "multilabel" && <p className="m-0 text-ui text-ink-2">A sample counts in several cells: here it is listed once for each pair of labelled and predicted classes.</p>}
      {total === 0 ? (
        <Notice>No sample is in this cell.</Notice>
      ) : (
        <SamplePager key={`${i}-${j}`} fixed={{ trueClass: i, predClass: j }} pageSize={24} />
      )}
    </section>
  );
}

function TopConfusions({ r }: { r: ConfusionResult }) {
  if (r.top_confusions.length === 0) return <Notice>No class pair is strongly confused at this threshold.</Notice>;
  const max = Math.max(...r.top_confusions.map((t) => t.lift), 1);
  return (
    <section className="flex flex-col gap-3">
      <div>
        <h3 className="m-0 text-base font-semibold">Pairs the model mixes up most</h3>
        <p className="m-0 max-w-3xl text-ui text-ink-2">
          When the first class is present, how often the model also predicts the second, and how much more often than it predicts it in general (the lift). A lift above 1 means the first class
          really pulls the second one in; near 1 the second class is just predicted a lot.
        </p>
      </div>
      <Panel className="p-2">
        <table className="w-full border-separate border-spacing-0 text-ui">
          <caption className="sr-only">Pairs of classes ranked by lift</caption>
          <thead>
            <tr>
              {["Present", "Also predicted", "Share", "Lift"].map((h, k) => (
                <th key={h} scope="col" className={cn("h-8 border-b border-rule-soft px-3 text-xs font-medium text-ink-2", k < 2 ? "text-left" : "text-right")}>
                  {h}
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
                    <span aria-hidden className="inline-block h-1.5 rounded-[3px] bg-accent" style={{ width: `${Math.max(4, (t.lift / max) * 80)}px` }} />
                    {f2(t.lift)}
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </Panel>
    </section>
  );
}
