import { useState } from "react";
import { useT } from "../../i18n";
import { pageCount } from "../../lib/errors";
import { errorsApi, type SampleQuery } from "../../lib/errorsApi";
import { fmtInt } from "../../lib/format";
import { Button } from "../ui/primitives";
import { Result, SampleGrid, useErrorQuery } from "./common";
import { useErrors } from "./context";

/** A page of monitored samples with the filters ``fixed`` and Previous / Next buttons. Used by the
 * confusion cell, the worst errors, the TP / FP / FN lists and the Samples view. */
export function SamplePager({
  fixed,
  pageSize,
  selected,
  onSelect,
  empty,
}: {
  fixed: Omit<SampleQuery, "epoch" | "threshold" | "offset" | "limit">;
  pageSize: number;
  selected?: number | null;
  onSelect?: (pos: number) => void;
  empty?: string;
}) {
  const { id, scope } = useErrors();
  const t = useT();
  const [page, setPage] = useState(0);
  const query: SampleQuery = { ...fixed, epoch: scope.epoch, threshold: scope.threshold, offset: page * pageSize, limit: pageSize };
  const q = useErrorQuery(["samples", JSON.stringify(query)], () => errorsApi.samples(id, query));
  return (
    <Result q={q} what={t("err.what.samples")}>
      {(d) => {
        const pages = pageCount(d.total, pageSize);
        return (
          <>
            {d.total === 0 ? (
              <p className="m-0 text-ink-2">{empty ?? t("err.noSample")}</p>
            ) : (
              <SampleGrid rows={d.rows} hasThumbs={d.has_thumbs} selected={selected} onSelect={onSelect} />
            )}
            {pages > 1 && (
              <nav aria-label={t("err.pages")} className="flex items-center gap-3 text-ui text-ink-2">
                <Button type="button" disabled={page === 0} onClick={() => setPage(page - 1)}>
                  {t("err.prev")}
                </Button>
                <span>
                  {t("err.pageOf", { page: Math.min(page + 1, pages), pages, total: fmtInt(d.total) })}
                </span>
                <Button type="button" disabled={page + 1 >= pages} onClick={() => setPage(page + 1)}>
                  {t("err.next")}
                </Button>
              </nav>
            )}
          </>
        );
      }}
    </Result>
  );
}
