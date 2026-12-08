import { useState } from "react";
import { useT } from "../../i18n";
import type { CompareView } from "../../lib/api";
import { diffRows, hasDiff, sameCount, settingLabel, settingValue, type Group } from "../../lib/compareDiff";
import { cn } from "../../lib/utils";
import { Check, Panel, Section, TD, TH } from "../ui/primitives";

function DiffTable({ view, names, group, showSame }: { view: CompareView; names: string[]; group: Group; showSame: boolean }) {
  const t = useT();
  const rows = diffRows(view.diff, group, showSame);
  const title = t(group === "config" ? "cmp.diff.config" : "cmp.diff.environment");
  return (
    <div className="flex flex-col gap-3">
      <h3 className="m-0 text-lg font-semibold tracking-[-0.01em]">{title}</h3>
      {rows.length === 0 ? (
        <p className="m-0 text-ui text-ink-2">{t("cmp.diff.nothing")}</p>
      ) : (
        <Panel className="overflow-auto">
          <table className="w-full border-separate border-spacing-0 text-ui">
            <caption className="sr-only">{title}</caption>
            <thead>
              <tr>
                <th scope="col" className={cn(TH, "left-0 z-20 pl-6")}>
                  {t("cmp.diff.setting")}
                </th>
                {names.map((n, i) => (
                  <th key={view.runs[i]?.id ?? n} scope="col" className={cn(TH, "max-w-60 truncate")} title={n}>
                    {n}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.key} className="group hover:bg-surface-2">
                  <th scope="row" className={cn(TD, "sticky left-0 z-10 bg-surface pl-6 text-left font-medium group-hover:bg-surface-2")}>
                    {settingLabel(group, row.key)}
                  </th>
                  {row.values.map((v, i) => (
                    <td key={view.runs[i]?.id ?? i} className={cn(TD, "[overflow-wrap:anywhere]", v === null && "text-ink-3")}>
                      {settingValue(group, row.key, v)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </Panel>
      )}
    </div>
  );
}

/** "What changed": only the configuration and environment settings that differ between the runs, with
 * a count of the ones that do not and an option to see them. */
export function DiffSection({ view, names }: { view: CompareView; names: string[] }) {
  const t = useT();
  const [showSame, setShowSame] = useState(false);
  if (!hasDiff(view.diff)) return null;
  const same = sameCount(view.diff);
  return (
    <Section
      title={t("cmp.diff.title")}
      description={t("cmp.diff.desc")}
      actions={same > 0 ? <Check label={t(same === 1 ? "cmp.diff.showOne" : "cmp.diff.showMany", { n: same })} checked={showSame} onChange={(e) => setShowSame(e.target.checked)} /> : undefined}
    >
      <div className="flex flex-col gap-8">
        <DiffTable view={view} names={names} group="config" showSame={showSame} />
        <DiffTable view={view} names={names} group="environment" showSame={showSame} />
      </div>
    </Section>
  );
}
