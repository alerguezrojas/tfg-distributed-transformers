import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef } from "react";
import { useT } from "../../i18n";
import { api } from "../../lib/api";
import { percent } from "../../lib/depth";
import { useCanWrite } from "../explore/DownloadAction";
import { Button } from "../ui/primitives";

const OFFER = { everything: "weights.offerAll", blocks: "weights.offerBlocks", start: "weights.offerStart" } as const;

/** What a finished run did not save and the weights it kept can still tell (``paravit inspect``): offers it, follows it
 * and, once added, says which epoch it is of. Nothing at all when there is nothing to add. ``blocks``: the page shows
 * the blocks, so the note about them belongs here. */
export function FromWeights({ runId, blocks = true }: { runId: string; blocks?: boolean }) {
  const t = useT();
  const client = useQueryClient();
  const write = useCanWrite();
  const key = ["inspection", runId];
  const q = useQuery({
    queryKey: key,
    queryFn: () => api.inspection(runId),
    refetchInterval: (s) => (s.state.data?.state === "running" ? 1000 : false),
  });
  const start = useMutation({ mutationFn: () => api.inspect(runId), onSuccess: (data) => client.setQueryData(key, data) });
  const data = q.data;
  const running = data?.state === "running";
  const was = useRef(false);
  useEffect(() => {
    // It ended: the run page has tabs and views that it did not have.
    if (was.current && data?.missing === "nothing") void client.invalidateQueries({ predicate: (o) => o.queryKey[0] !== "inspection" });
    was.current = running;
  }, [running, data?.missing, client]);
  if (!data) return null;
  const { added, missing } = data;
  const told = added && (added.everything || blocks) && t(added.everything ? "weights.added" : "weights.addedBlocks", { e: added.epoch });
  const note = told && !(missing === "blocks" && blocks) && <p className="m-0 max-w-3xl text-ui text-ink-2">{told}</p>;
  if (missing === "nothing" || (missing !== "everything" && !blocks)) return note || null;
  if (!data.possible) return null;
  return (
    <div className="flex max-w-3xl flex-col items-start gap-2 text-ui">
      {note}
      <p className="m-0 text-ink-2">{t(OFFER[missing])}</p>
      {running || start.isPending ? (
        <p role="status" className="tnum m-0">
          {data.share == null ? t("weights.running") : t("weights.reading", { share: percent(data.share) })}
        </p>
      ) : (
        <Button disabled={!write.can} onClick={() => start.mutate()}>{t("weights.do")}</Button>
      )}
      {write.why && <p className="m-0 text-ink-2">{t(write.why === "readOnly" ? "weights.readOnly" : "weights.locked")}</p>}
      {data.state === "failed" && !start.isPending && <p role="alert" className="m-0 text-critical [overflow-wrap:anywhere]">{t("weights.failed", { error: data.error })}</p>}
      {start.error && <p role="alert" className="m-0 text-critical">{start.error.message}</p>}
    </div>
  );
}
