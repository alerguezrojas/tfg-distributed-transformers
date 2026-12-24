import { Link } from "react-router-dom";
import { useT } from "../../i18n";
import type { DatasetOrigin } from "../../lib/api";
import { trainDatasetHref } from "../../lib/explore";
import { Block } from "../predictor/common";
import { buttonClass } from "../ui/primitives";

/** A dataset brought from Hugging Face: where it comes from and what to know before believing its metrics. */
export function Origin({ origin }: { origin: DatasetOrigin }) {
  const t = useT();
  return (
    <Block id="origin" title={t("ds.origin.title")} note={t("ds.origin.how")}>
      <div className="flex max-w-3xl flex-col gap-4">
        <p className="m-0 [overflow-wrap:anywhere]">
          <a href={origin.url} target="_blank" rel="noreferrer">
            {origin.id}
            <span className="sr-only"> {t("nav.newTab")}</span>
          </a>
          {". "}
          {t("ds.origin.what", { column: origin.column, date: origin.downloaded, revision: origin.revision.slice(0, 7) })}
        </p>
        {origin.notes.length > 0 && (
          <ul aria-label={t("ds.origin.notes")} className="m-0 flex list-disc flex-col gap-1.5 pl-5">
            {origin.notes.map((x) => (
              <li key={x}>{x}</li>
            ))}
          </ul>
        )}
        <Link to={trainDatasetHref(origin.config)} className={buttonClass({ className: "self-start" })}>
          {t("ex.train")}
        </Link>
      </div>
    </Block>
  );
}
