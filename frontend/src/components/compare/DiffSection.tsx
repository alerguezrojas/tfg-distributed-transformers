import { useState, type ReactNode } from "react";
import { useT } from "../../i18n";
import type { CompareView } from "../../lib/api";
import { diffRows, hasDiff, sameCount, settingLabel, settingValue, singleRows, type Group, type Row } from "../../lib/compareDiff";
import { cn } from "../../lib/utils";
import { Check, Panel, Section, TD, TH } from "../ui/primitives";

function DiffTable({ view, names, rows, caption }: { view: CompareView; names: string[]; rows: Row[]; caption: string }) {
  const t = useT();
  return (
    <Panel className="overflow-auto">
      <table className="w-full border-separate border-spacing-0 text-ui">
        <caption className="sr-only">{caption}</caption>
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
          {rows.map(({ group, setting }) => (
            <tr key={`${group}.${setting.key}`} className="group hover:bg-surface-2">
              <th scope="row" className={cn(TD, "sticky left-0 z-10 bg-surface pl-6 text-left font-medium group-hover:bg-surface-2")}>
                {settingLabel(group, setting.key)}
              </th>
              {setting.values.map((v, i) => (
                <td key={view.runs[i]?.id ?? i} className={cn(TD, "[overflow-wrap:anywhere]", v === null && "text-ink-3")}>
                  {settingValue(group, setting.key, v, setting.unset[i] ?? false)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </Panel>
  );
}

function Group_({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="flex flex-col gap-3">
      <h3 className="m-0 text-lg font-semibold tracking-[-0.01em]">{title}</h3>
      {children}
    </div>
  );
}

/** A block folded by default: what is not a difference (only one run recorded it) or depends on the
 * machine (paths). */
function Folded({ title, children }: { title: string; children: ReactNode }) {
  return (
    <details className="group rounded-surface bg-surface">
      <summary className="flex min-h-[52px] cursor-pointer items-center px-6 py-3 text-ui font-medium text-ink hover:text-accent">{title}</summary>
      <div className="px-2 pb-4 sm:px-3">{children}</div>
    </details>
  );
}

/** "What changed": only the configuration and environment settings that differ between the runs, with
 * a count of the ones that do not and an option to see them. What only one run recorded, and the
 * paths (which depend on the machine), are folded below. */
export function DiffSection({ view, names }: { view: CompareView; names: string[] }) {
  const t = useT();
  const [showSame, setShowSame] = useState(false);
  const { diff } = view;
  if (!hasDiff(diff)) return null;
  const same = sameCount(diff);
  const single = singleRows(diff);
  const rowsOf = (group: Group): Row[] => diffRows(diff, group, showSame).map((setting) => ({ group, setting }));
  const paths: Row[] = diff.paths.map((setting) => ({ group: "config", setting }));
  return (
    <Section
      title={t("cmp.diff.title")}
      description={t("cmp.diff.desc")}
      actions={same > 0 ? <Check label={t(same === 1 ? "cmp.diff.showOne" : "cmp.diff.showMany", { n: same })} checked={showSame} onChange={(e) => setShowSame(e.target.checked)} /> : undefined}
    >
      <div className="flex flex-col gap-8">
        {(["config", "environment"] as const).map((group) => {
          const title = t(group === "config" ? "cmp.diff.config" : "cmp.diff.environment");
          const rows = rowsOf(group);
          return (
            <Group_ key={group} title={title}>
              {rows.length === 0 ? <p className="m-0 text-ui text-ink-2">{t("cmp.diff.nothing")}</p> : <DiffTable view={view} names={names} rows={rows} caption={title} />}
            </Group_>
          );
        })}
        {single.length > 0 && (
          <Folded title={t("cmp.diff.single", { n: single.length })}>
            <p className="m-0 px-4 pb-3 text-ui text-ink-2">{t("cmp.diff.singleDesc")}</p>
            <DiffTable view={view} names={names} rows={single} caption={t("cmp.diff.single", { n: single.length })} />
          </Folded>
        )}
        {paths.length > 0 && (
          <Folded title={t("cmp.diff.paths")}>
            <p className="m-0 px-4 pb-3 text-ui text-ink-2">{t("cmp.diff.pathsDesc")}</p>
            <DiffTable view={view} names={names} rows={paths} caption={t("cmp.diff.paths")} />
          </Folded>
        )}
      </div>
    </Section>
  );
}
