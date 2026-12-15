import { useState } from "react";
import { useT } from "../../i18n";
import type { RunDetail } from "../../lib/api";
import { filterSettings } from "../../lib/details";
import { isFolded, visibleRows } from "../../lib/rows";
import { Input, Panel, ShowAllButton, TD, TH } from "../ui/primitives";

const FOLD_AT = 14;

/** Every setting the run recorded (identity and the whole training configuration), with a filter,
 * and the command that launched it. The Overview shows only a summary of these. */
export function SettingsTable({ detail }: { detail: RunDetail }) {
  const t = useT();
  const [term, setTerm] = useState("");
  const [all, setAll] = useState(false);
  const found = filterSettings([{ name: t("details.run"), value: detail.run.id }, ...detail.settings], term);
  const rows = visibleRows(found, all, FOLD_AT);
  return (
    <div className="flex flex-col gap-4">
      {detail.command && (
        <pre className="m-0 overflow-x-auto rounded-[2px] bg-surface-2 px-5 py-4 text-[13px] leading-6 break-words whitespace-pre-wrap">
          {detail.command}
        </pre>
      )}
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <Input
          type="search"
          value={term}
          onChange={(e) => setTerm(e.target.value)}
          placeholder={t("settings.filter")}
          aria-label={t("settings.filter")}
          className="w-full sm:w-72"
        />
        <p className="m-0 text-ui text-ink-2" aria-live="polite">
          {term.trim() ? t("settings.countOf", { n: found.length, total: detail.settings.length + 1 }) : t("settings.count", { n: detail.settings.length + 1 })}
        </p>
      </div>
      <Panel className="overflow-clip">
        <table className="w-full border-separate border-spacing-0 text-ui">
          <caption className="sr-only">{t("settings.caption")}</caption>
          <thead>
            <tr>
              <th scope="col" className={`${TH} w-1/3`}>{t("settings.setting")}</th>
              <th scope="col" className={TH}>{t("settings.value")}</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.name} className="group">
                <th scope="row" className={`${TD} text-left font-normal text-ink-2 [overflow-wrap:anywhere]`}>{r.name}</th>
                <td className={`${TD} [overflow-wrap:anywhere]`}>{r.value}</td>
              </tr>
            ))}
            {found.length === 0 && (
              <tr>
                <td colSpan={2} className={`${TD} text-ink-2`}>{t("settings.noMatch")}</td>
              </tr>
            )}
          </tbody>
        </table>
        {isFolded(found.length, FOLD_AT) && <ShowAllButton expanded={all} total={found.length} onToggle={() => setAll(!all)} />}
      </Panel>
    </div>
  );
}
