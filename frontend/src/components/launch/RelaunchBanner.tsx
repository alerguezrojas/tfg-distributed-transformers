import { Link } from "react-router-dom";
import type { MessageKey } from "../../i18n/en";
import { useT } from "../../i18n";
import type { PrefillResult } from "../../lib/api";
import type { Changed } from "../../lib/launch";
import { Panel } from "../ui/primitives";

/** The top of Launch when the form came from an earlier run or job: where it comes from, what
 * could not be carried over and what the person has changed since (``Changed: epochs 10 → 20``). */
export function RelaunchBanner({ prefill, changes }: { prefill: PrefillResult; changes: Changed[] }) {
  const t = useT();
  const { source, notes } = prefill;
  const href = source.kind === "run" ? `/runs/${encodeURIComponent(source.id)}` : `/launch/jobs/${encodeURIComponent(source.id)}`;
  return (
    <Panel className="flex flex-col gap-3 px-6 py-4">
      <p className="m-0 text-base font-medium">
        <Link to={href} className="[overflow-wrap:anywhere]">
          {source.kind === "run" ? t("launch.from.run", { label: source.label }) : t("launch.from.job", { id: source.id })}
        </Link>
      </p>
      {notes.length > 0 && (
        <div className="flex flex-col gap-1">
          <h2 className="m-0 text-ui font-medium">{t("launch.from.notes")}</h2>
          <ul className="m-0 flex list-disc flex-col gap-1 pl-5 text-ui text-ink-2">
            {notes.map((n) => (
              <li key={n} className="[overflow-wrap:anywhere]">
                {n}
              </li>
            ))}
          </ul>
        </div>
      )}
      <p role="status" className="m-0 text-ui text-ink-2">
        {changes.length === 0 ? (
          t("launch.from.none")
        ) : (
          <>
            <span className="font-medium text-ink">{t("launch.from.changed")}</span>{" "}
            {changes.map((c, i) => (
              <span key={c.key}>
                {i > 0 && ", "}
                <span className="whitespace-nowrap">
                  {t(`launch.diff.${c.key}` as MessageKey)} <span className="text-ink-2">{c.from}</span> → <span className="font-medium text-ink">{c.to}</span>
                </span>
              </span>
            ))}
          </>
        )}
      </p>
    </Panel>
  );
}
