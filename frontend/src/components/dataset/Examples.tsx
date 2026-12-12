import { useState } from "react";
import { useT } from "../../i18n";
import type { DatasetExample, DatasetView } from "../../lib/api";
import { exampleUrl, fmtShare, pickSplit, share } from "../../lib/datasets";
import { fmtInt } from "../../lib/format";
import { Block } from "../predictor/common";
import { EmptyState, Panel } from "../ui/primitives";

/** One picture per class when the dataset is on this machine; when it is not, the sentence that
 * says what is needed and in which machine profile (the server words it). */
export function Examples({ view }: { view: DatasetView }) {
  const t = useT();
  const ex = view.examples;
  const train = pickSplit(view.distribution, "train");
  const counted = view.distribution.source === "metadata" ? train : undefined;
  return (
    <Block id="examples" title={t("ds.ex.title")} note={ex.available ? ex.hint : undefined}>
      {!ex.available ? (
        <EmptyState>{ex.hint}</EmptyState>
      ) : (
        <ul className="m-0 grid list-none grid-cols-2 gap-3 p-0 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6">
          {ex.items.map((item) => (
            <li key={item.index}>
              <Figure name={view.name} item={item} count={counted?.counts[item.index]} n={counted?.n} />
            </li>
          ))}
        </ul>
      )}
    </Block>
  );
}

function Figure({ name, item, count, n }: { name: string; item: DatasetExample; count: number | undefined; n: number | null | undefined }) {
  const t = useT();
  const [failed, setFailed] = useState(false);
  const p = count == null ? null : share(count, n);
  const labels = item.labels ?? [];
  const extra = Math.max(labels.length - 1, 0);
  return (
    <Panel className="flex h-full flex-col gap-2 p-2.5">
      <div className="flex aspect-square w-full items-center justify-center overflow-hidden rounded-[14px] bg-surface-2">
        {failed ? (
          <span className="px-2 text-center text-xs text-ink-2">{t("ds.ex.noImage")}</span>
        ) : (
          <img
            src={exampleUrl(name, item.index)}
            alt={t("ds.ex.alt", { class: item.label })}
            loading="lazy"
            onError={() => setFailed(true)}
            className="size-full object-cover"
          />
        )}
      </div>
      <div className="flex min-w-0 flex-col gap-0.5 px-1 pb-1" title={labels.length ? t("ds.ex.labels", { labels: labels.join(", ") }) : undefined}>
        <p className="m-0 text-ui leading-tight font-medium [overflow-wrap:anywhere]">
          {item.label}
          {extra > 0 && (
            <span className="ml-1 font-normal text-ink-2">
              <span aria-hidden>{t("ds.ex.extra", { n: extra })}</span>
              <span className="sr-only">{t("ds.ex.labels", { labels: labels.join(", ") })}</span>
            </span>
          )}
        </p>
        {item.note && <p className="m-0 text-xs text-ink-2">{item.note}</p>}
        {count != null && (
          <p className="tnum m-0 text-xs text-ink-2">{p == null ? fmtInt(count) : t("ds.ex.share", { n: fmtInt(count), share: fmtShare(p) })}</p>
        )}
      </div>
    </Panel>
  );
}
