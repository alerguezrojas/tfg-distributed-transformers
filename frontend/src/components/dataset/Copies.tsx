import { useT } from "../../i18n";
import type { DatasetCopies } from "../../lib/api";
import { splitLabel } from "../../lib/datasets";
import { fmtInt } from "../../lib/format";
import { cn } from "../../lib/utils";
import { Block } from "../predictor/common";
import { TD, TH } from "../ui/primitives";

/** Samples that are in the dataset twice, and above all the ones of test that are also in train. */
export function Copies({ copies }: { copies: DatasetCopies }) {
  const t = useT();
  return (
    <Block id="copies" title={t("ds.copies.title")} note={t("ds.copies.how")}>
      <div className="flex flex-col gap-3">
        <p className="m-0 max-w-3xl text-base">{copies.reading}</p>
        <div className="overflow-x-auto">
          <table className="w-full max-w-xl border-separate border-spacing-0 text-ui">
            <caption className="sr-only">{t("ds.copies.title")}</caption>
            <thead>
              <tr>
                <th scope="col" className={cn(TH, "pl-0")}>{t("ds.dist.split")}</th>
                <th scope="col" className={cn(TH, "text-right")}>{t("ds.dist.samples")}</th>
                <th scope="col" className={cn(TH, "text-right")}>{t("ds.copies.withCopy")}</th>
                <th scope="col" className={cn(TH, "pr-0 text-right")}>{t("ds.copies.inTrain")}</th>
              </tr>
            </thead>
            <tbody>
              {copies.splits.map((s) => (
                <tr key={s.split}>
                  <th scope="row" className={cn(TD, "pl-0 text-left font-normal")}>{splitLabel(s.split)}</th>
                  <td className={cn(TD, "text-right tabular-nums")}>{fmtInt(s.n)}</td>
                  <td className={cn(TD, "text-right tabular-nums")}>{fmtInt(s.copies)}</td>
                  <td className={cn(TD, "pr-0 text-right tabular-nums")}>{s.in_train == null ? "–" : fmtInt(s.in_train)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {copies.different_label > 0 && (
          <p className="m-0 max-w-3xl text-ui text-ink-2">
            {t("ds.copies.labels", { k: fmtInt(copies.different_label), n: fmtInt(copies.groups) })}
          </p>
        )}
      </div>
    </Block>
  );
}
