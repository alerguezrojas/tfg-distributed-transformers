import { Link } from "react-router-dom";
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
 * for how long). Every setting and the command are in the Log. */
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
        <Link to="log" className="w-fit text-ui">
          {t("details.all")}
        </Link>
      </div>
    </Section>
  );
}
