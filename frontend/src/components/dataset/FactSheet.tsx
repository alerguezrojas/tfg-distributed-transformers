import { ExternalLink } from "lucide-react";
import { useT } from "../../i18n";
import type { DatasetView } from "../../lib/api";
import { Block } from "../predictor/common";
import { Panel } from "../ui/primitives";

/** The card of the dataset: task, metric, loss, hospitals, input, licence and whether it is here. */
export function FactSheet({ view }: { view: DatasetView }) {
  const t = useT();
  return (
    <Block id="facts" title={t("ds.facts.title")}>
      <Panel className="flex flex-col gap-5 p-5 sm:px-7 sm:py-6">
        <dl className="m-0 grid grid-cols-1 gap-x-8 gap-y-3 text-ui sm:grid-cols-[minmax(0,max-content)_minmax(0,1fr)]">
          {view.facts.map((f) => (
            <div key={f.key} className="contents">
              <dt className="text-ink-2">{f.label}</dt>
              <dd className="m-0 min-w-0 [overflow-wrap:anywhere] max-sm:-mt-2 max-sm:pb-1">{f.value}</dd>
            </div>
          ))}
          {view.data.path && (
            <div className="contents">
              <dt className="text-ink-2">{t("ds.facts.path")}</dt>
              <dd className="m-0 min-w-0 text-xs [overflow-wrap:anywhere] max-sm:-mt-2 max-sm:pb-1">{view.data.path}</dd>
            </div>
          )}
        </dl>
        {view.links.length > 0 && (
          <ul className="m-0 flex list-none flex-wrap gap-x-5 gap-y-1 p-0 text-ui">
            {view.links.map((l) => (
              <li key={l.url}>
                <a href={l.url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1.5">
                  {l.label}
                  <ExternalLink aria-hidden size={13} strokeWidth={1.6} />
                  <span className="sr-only"> {t("nav.newTab")}</span>
                </a>
              </li>
            ))}
          </ul>
        )}
      </Panel>
    </Block>
  );
}
