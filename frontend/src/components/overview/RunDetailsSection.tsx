import { useT } from "../../i18n";
import type { RunDetail } from "../../lib/api";
import { detailRows } from "../../lib/details";
import { Section } from "../ui/primitives";

function Row({ name, value }: { name: string; value: string }) {
  return (
    <div className="grid grid-cols-1 gap-x-4 gap-y-0.5 border-b border-rule-soft py-3.5 text-[15px] sm:grid-cols-[minmax(0,160px)_minmax(0,1fr)]">
      <dt className="text-ink-2 [overflow-wrap:anywhere]">{name}</dt>
      <dd className="m-0 [overflow-wrap:anywhere]">{value}</dd>
    </div>
  );
}

const LIST = "m-0 grid grid-cols-[repeat(auto-fit,minmax(min(100%,420px),1fr))] gap-x-14 rounded-surface bg-surface px-6 py-2 sm:px-7";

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
        <details className="group rounded-surface bg-surface">
          <summary className="flex min-h-[52px] cursor-pointer items-center px-6 py-3 text-ui font-medium text-ink hover:text-accent sm:px-7">
            {t("details.all")}
          </summary>
          <div className="flex flex-col gap-4 px-2 pb-4 sm:px-3">
            {detail.command && (
              <pre className="m-0 rounded-[16px] bg-surface-2 px-5 py-4 text-[13px] leading-6 break-words whitespace-pre-wrap">
                {detail.command}
              </pre>
            )}
            <dl className={`${LIST} bg-transparent`}>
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
