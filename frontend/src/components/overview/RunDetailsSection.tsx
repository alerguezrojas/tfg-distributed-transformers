import { useT } from "../../i18n";
import type { RunDetail } from "../../lib/api";
import { detailRows } from "../../lib/details";
import { Section } from "../ui/primitives";

function Row({ name, value }: { name: string; value: string }) {
  return (
    <div className="grid grid-cols-1 gap-x-4 gap-y-0.5 border-b border-rule-soft py-2 text-ui sm:grid-cols-[minmax(0,140px)_minmax(0,1fr)]">
      <dt className="text-ink-2 [overflow-wrap:anywhere]">{name}</dt>
      <dd className="m-0 [overflow-wrap:anywhere]">{value}</dd>
    </div>
  );
}

const LIST = "m-0 grid grid-cols-[repeat(auto-fit,minmax(min(100%,400px),1fr))] gap-x-10";

/** "Run details": a readable summary in two columns (what was trained, on what, how, where and
 * for how long) and, folded below it, every setting the run recorded and the command. */
export function RunDetailsSection({ detail }: { detail: RunDetail }) {
  const t = useT();
  const rows = detailRows(detail);
  return (
    <Section id="details" title={t("details.title")}>
      <div className="flex flex-col gap-4">
        {rows.length > 0 && (
          <dl className={LIST}>
            {rows.map(([name, value]) => (
              <Row key={name} name={name} value={value} />
            ))}
          </dl>
        )}
        <details className="group">
          <summary className="w-fit cursor-pointer py-1 text-ui font-medium text-ink hover:underline">
            {t("details.all")}
          </summary>
          <div className="flex flex-col gap-4 pt-3">
            {detail.command && (
              <pre className="m-0 rounded-control bg-surface-2 px-4 py-3 text-xs leading-5 break-words whitespace-pre-wrap">
                {detail.command}
              </pre>
            )}
            <dl className={LIST}>
              <Row name={t("details.run")} value={detail.run.id} />
              {detail.settings.map((s) => (
                <Row key={s.name} name={s.name} value={s.value} />
              ))}
            </dl>
          </div>
        </details>
      </div>
    </Section>
  );
}
