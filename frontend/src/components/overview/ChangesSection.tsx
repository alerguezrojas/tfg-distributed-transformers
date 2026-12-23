import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { useT } from "../../i18n";
import { api, type RunChanges } from "../../lib/api";
import { compareHref } from "../../lib/compare";
import { settingLabel, settingValue, type Group } from "../../lib/compareDiff";
import { cn } from "../../lib/utils";
import { Section, TD, TH } from "../ui/primitives";

/** What was set differently from the run before, setting by setting: the question when two runs of the
 * same model give different results. */
export function ChangesSection({ runId }: { runId: string }) {
  const t = useT();
  const { data } = useQuery({ queryKey: ["changes", runId], queryFn: () => api.changes(runId) });
  if (!data?.base_id) return null; // the first run of its dataset, or nothing to say
  const none = data.settings.length + data.environment.length === 0;
  return (
    <Section id="changes" title={t("changes.title")} description={t("changes.help")}>
      <p className="m-0 max-w-[80ch]">
        {t(data.same_model === null ? "changes.unknownModel" : data.same_model ? "changes.sameModel" : "changes.sameDataset")}{" "}
        <Link to={`/runs/${data.base_id}`}>{data.base_title}</Link>
        {none && <>. {t(data.compared ? "changes.none" : "changes.notRecorded")}</>}
      </p>
      {!none && <Table data={data} />}
      <Link to={compareHref([data.base_id, runId])} className="w-fit text-ui">
        {t("changes.compare")}
      </Link>
    </Section>
  );
}

function Table({ data }: { data: RunChanges }) {
  const t = useT();
  const rows = [
    ...data.settings.map((s) => ["config", s] as const),
    ...data.environment.map((s) => ["environment", s] as const),
  ] satisfies (readonly [Group, unknown])[];
  return (
    <div className="max-w-[760px] overflow-x-auto">
      <table className="w-full border-separate border-spacing-0 text-ui">
        <caption className="sr-only">{t("changes.title")}</caption>
        <thead>
          <tr>
            <th scope="col" className={cn(TH, "pl-0")}>{t("cmp.diff.setting")}</th>
            <th scope="col" className={TH}>{t("changes.before")}</th>
            <th scope="col" className={TH}>{t("changes.now")}</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([group, s]) => (
            <tr key={`${group}.${s.key}`} className="group hover:bg-surface-2">
              <th scope="row" className={cn(TD, "pl-0 text-left font-normal")}>{settingLabel(group, s.key)}</th>
              {s.values.map((v, i) => (
                <td key={i} className={cn(TD, "[overflow-wrap:anywhere]", i === 1 && "font-medium", v === null && "text-ink-2")}>
                  {settingValue(group, s.key, v, s.unset[i] ?? false)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
