import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { useT } from "../../i18n";
import { api, type DownloadKind, type DownloadState } from "../../lib/api";
import { fmtBytes, progressOf } from "../../lib/explore";
import { Notice } from "../inside/common";
import { Button, buttonClass } from "../ui/primitives";

/** Whether this browser may write (download, launch), and why not. */
export function useCanWrite(): { can: boolean; why: "readOnly" | "locked" | null } {
  const { data } = useQuery({ queryKey: ["launch-options"], queryFn: api.launchOptions, staleTime: 10_000 });
  if (!data) return { can: false, why: null };
  if (data.read_only) return { can: false, why: "readOnly" };
  return data.write_locked ? { can: false, why: "locked" } : { can: true, why: null };
}

/** Said once at the top of an Explore view, not on every card. */
export function WriteNotice({ why }: { why: "readOnly" | "locked" | null }) {
  const t = useT();
  return why && <Notice>{t(why === "readOnly" ? "ex.readOnly" : "ex.locked")}</Notice>;
}

interface Props {
  kind: DownloadKind;
  name: string;
  /** How the card calls it, for the accessible names of the buttons. */
  title: string;
  state: DownloadState;
  /** Launch, with the form already on it. */
  trainHref: string;
  canWrite: boolean;
}

/** The foot of a card: download it, how it goes, or train with it once it is here. */
export function DownloadAction({ kind, name, title, state, trainHref, canWrite }: Props) {
  const t = useT();
  const client = useQueryClient();
  const refresh = () => void client.invalidateQueries({ queryKey: ["explore"] });
  const start = useMutation({ mutationFn: () => api.download({ kind, name }), onSettled: refresh });
  const stop = useMutation({ mutationFn: () => api.stopDownload(state.job_id ?? ""), onSettled: refresh });

  // What was on its way is here: the project's own lists now have one more.
  const before = useRef(state.state);
  useEffect(() => {
    if (before.current === "running" && state.state === "here") {
      void client.invalidateQueries({ queryKey: ["datasets"] });
      void client.invalidateQueries({ queryKey: ["launch-options"] });
    }
    before.current = state.state;
  }, [state.state, client]);

  if (state.state === "here") {
    return (
      <Foot note={t("ex.here")}>
        <Link to={trainHref} aria-label={t("ex.trainWith", { name: title })} className={buttonClass()}>
          {t("ex.train")}
        </Link>
      </Foot>
    );
  }
  if (state.state === "running") {
    const done = progressOf(state);
    return (
      <div className="flex flex-col gap-2">
        <div role="progressbar" aria-label={t("ex.progress", { name: title })} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(done * 100)} className="h-1.5 bg-surface-2">
          <div className="h-full bg-accent" style={{ width: `${done * 100}%` }} />
        </div>
        <Foot note={t("ex.doneOf", { done: fmtBytes(state.done), total: fmtBytes(state.total) })}>
          {canWrite && (
            <Button disabled={stop.isPending} onClick={() => stop.mutate()} aria-label={t("ex.stopOf", { name: title })}>
              {t("ex.stop")}
            </Button>
          )}
        </Foot>
      </div>
    );
  }
  const failed = state.state === "failed" ? state.error : "";
  const error = start.error?.message ?? failed;
  return (
    <div className="flex flex-col gap-2">
      <Foot note={fmtBytes(state.total)}>
        {canWrite && (
          <Button primary disabled={start.isPending} onClick={() => start.mutate()} aria-label={t("ex.downloadOf", { name: title })}>
            {t(failed ? "ex.retry" : "ex.download")}
          </Button>
        )}
      </Foot>
      {error && (
        <p role="alert" className="m-0 text-ui text-critical [overflow-wrap:anywhere]">
          {error}
        </p>
      )}
    </div>
  );
}

function Foot({ note, children }: { note: string; children: ReactNode }) {
  return (
    <div className="flex min-h-8 items-center justify-between gap-3">
      {children}
      <span className="tnum text-ui text-ink-2">{note}</span>
    </div>
  );
}
