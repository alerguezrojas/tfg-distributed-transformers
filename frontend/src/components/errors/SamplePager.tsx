import { useState } from "react";
import { pageCount } from "../../lib/errors";
import { errorsApi, type SampleQuery } from "../../lib/errorsApi";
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
  empty = "No sample matches.",
}: {
  fixed: Omit<SampleQuery, "epoch" | "threshold" | "offset" | "limit">;
  pageSize: number;
  selected?: number | null;
  onSelect?: (pos: number) => void;
  empty?: string;
}) {
  const { id, scope } = useErrors();
  const [page, setPage] = useState(0);
  const query: SampleQuery = { ...fixed, epoch: scope.epoch, threshold: scope.threshold, offset: page * pageSize, limit: pageSize };
  const q = useErrorQuery(["samples", JSON.stringify(query)], () => errorsApi.samples(id, query));
  return (
    <Result q={q} what="the samples">
      {(d) => {
        const pages = pageCount(d.total, pageSize);
        return (
          <>
            {d.total === 0 ? (
              <p className="m-0 text-ink-2">{empty}</p>
            ) : (
              <SampleGrid rows={d.rows} hasThumbs={d.has_thumbs} selected={selected} onSelect={onSelect} />
            )}
            {pages > 1 && (
              <nav aria-label="Pages of samples" className="flex items-center gap-3 text-ui text-ink-2">
                <Button type="button" disabled={page === 0} onClick={() => setPage(page - 1)}>
                  Previous
                </Button>
                <span>
                  Page {Math.min(page + 1, pages)} of {pages}, {d.total.toLocaleString("en-US")} samples
                </span>
                <Button type="button" disabled={page + 1 >= pages} onClick={() => setPage(page + 1)}>
                  Next
                </Button>
              </nav>
            )}
          </>
        );
      }}
    </Result>
  );
}
