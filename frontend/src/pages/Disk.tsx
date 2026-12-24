import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { useCanWrite } from "../components/explore/DownloadAction";
import { Page } from "../components/Layout";
import { Dialog } from "../components/ui/Dialog";
import { Button, PageHead, Section, ShowAllButton, TD, TH } from "../components/ui/primitives";
import { useT } from "../i18n";
import { api, type DiskRun, type DiskView } from "../lib/api";
import { fmtBytes } from "../lib/explore";
import { fmtInt } from "../lib/format";
import { datasetName } from "../lib/names";
import { cn } from "../lib/utils";

type SortKey = "logs_bytes" | "checkpoints_bytes" | "total_bytes";
const SIZES = [
  { key: "logs_bytes", label: "disk.col.logs" },
  { key: "checkpoints_bytes", label: "disk.col.checkpoints" },
  { key: "total_bytes", label: "disk.col.total" },
] as const;
const FIRST_RUNS = 50;
const FIRST_FOLDERS = 10;

// A run with no more than its log takes a few KB, which in MB would read as zero.
const size = (bytes: number) => (!bytes ? "-" : bytes < 1e5 ? `${fmtInt(Math.max(1, bytes / 1e3))} KB` : fmtBytes(bytes));

/** What each run takes on disk, and the deletion of the checkpoints of those that are over. */
export function DiskPage() {
  const t = useT();
  const client = useQueryClient();
  const q = useQuery({ queryKey: ["disk"], queryFn: api.disk });
  const compact = useQuery({ queryKey: ["disk-compact"], queryFn: api.diskCompact });
  const write = useCanWrite();
  // The run as it was when the dialog opened: what is sent is what the user saw.
  const [asked, setAsked] = useState<DiskRun | null>(null);
  // Set by the click itself: ``isPending`` takes a render to say it, and an Escape in between would
  // close the dialog with the deletion under way.
  const deleting = useRef(false);
  const remove = useMutation({
    mutationFn: (run: DiskRun) => api.deleteCheckpoints(run.id, run.files),
    onSuccess: () => setAsked(null),
    // Also after a refusal: the list shown may be old.
    onSettled: () => {
      deleting.current = false;
      return client.invalidateQueries({ queryKey: ["disk"] });
    },
  });
  // While it deletes, nothing closes the dialog. Escape is stopped at the key: a browser closes a
  // dialog on a second Escape even if the first ``cancel`` was prevented.
  useEffect(() => {
    const hold = (e: KeyboardEvent) => e.key === "Escape" && deleting.current && e.preventDefault();
    window.addEventListener("keydown", hold, true);
    return () => window.removeEventListener("keydown", hold, true);
  }, []);
  const ask = (run: DiskRun | null) => {
    if (deleting.current) return;
    remove.reset();
    setAsked(run);
  };
  const confirm = (run: DiskRun) => {
    if (deleting.current) return;
    deleting.current = true;
    remove.mutate(run);
  };
  const busy = remove.isPending;

  return (
    <Page className="flex flex-col gap-4">
      <PageHead title={t("disk.title")} help={t("disk.help")} />
      {q.isPending && <p className="m-0 text-ink-2">{t("disk.loading")}</p>}
      {q.error && <p className="m-0">{t("disk.loadError", { message: q.error.message })}</p>}
      {q.data && (
        <>
          <Totals view={q.data} compact={compact.data?.freed_bytes} />
          {write.why && (
            <p id="disk-why" className="m-0 text-ui text-ink-2">
              {t(write.why === "readOnly" ? "disk.readOnly" : "disk.locked")}
            </p>
          )}
          {remove.data && remove.variables && (
            <p role="status" className="m-0 text-ui">
              {t("disk.deleted", { name: remove.variables.title, size: fmtBytes(remove.data.freed_bytes) })}
            </p>
          )}
          <Runs runs={q.data.runs} canWrite={write.can} why={write.why ? "disk-why" : undefined} onDelete={ask} />
          {q.data.unassigned.length > 0 && <Unassigned folders={q.data.unassigned} />}
        </>
      )}
      {asked && (
        <Dialog
          title={t("disk.confirm.title", { name: asked.title })}
          onCancel={() => ask(null)}
          actions={
            <>
              <Button type="button" autoFocus disabled={busy} onClick={() => ask(null)}>
                {t("disk.confirm.cancel")}
              </Button>
              <Button type="button" disabled={busy || remove.isError} onClick={() => confirm(asked)} className="text-critical">
                {t("disk.confirm.delete")}
              </Button>
            </>
          }
        >
          <p className="m-0">{t("disk.confirm.lost")}</p>
          <Unfinished run={asked} />
          <p className="tnum m-0 mt-2 text-ink">{t("disk.confirm.frees", { n: asked.files.length, size: fmtBytes(asked.freeable_bytes) })}</p>
          <ul className="tnum mt-2 mb-0 list-none p-0">
            {asked.files.map((f) => (
              <li key={f.name} className="flex justify-between gap-4 [overflow-wrap:anywhere]">
                <span>{f.name}</span>
                <span className="whitespace-nowrap">{fmtBytes(f.size)}</span>
              </li>
            ))}
          </ul>
          <Leftovers run={asked} />
          {remove.error && (
            <p role="alert" className="m-0 mt-2 text-critical">
              {remove.error.message}
            </p>
          )}
        </Dialog>
      )}
    </Page>
  );
}

/** Whether the run got to the end it planned. One stopped by ``max_hours`` says completed, so the
 * epochs are compared too. */
const short = (r: DiskRun) => r.planned_epochs !== null && r.epochs_done < r.planned_epochs;

function Unfinished({ run }: { run: DiskRun }) {
  const t = useT();
  const bad = run.state !== "completed" && run.state !== "early_stopped";
  if (!short(run) && !bad) return null;
  return (
    <p className="m-0 mt-2 font-medium text-ink">
      {short(run) ? t("disk.confirm.short", { done: run.epochs_done, planned: run.planned_epochs }) : t("disk.confirm.bad", { state: run.state_label })}
    </p>
  );
}

function Leftovers({ run }: { run: DiskRun }) {
  const t = useT();
  if (!run.leftovers.length) return null;
  const files = run.leftovers.map((f) => `${f.name} (${size(f.size)})`).join(", ");
  return <p className="m-0 mt-2 text-xs text-ink-2 [overflow-wrap:anywhere]">{t("disk.leftover", { files })}</p>;
}

function Totals({ view, compact }: { view: DiskView; compact: number | undefined }) {
  const t = useT();
  const unassigned = view.unassigned.reduce((sum, u) => sum + u.bytes, 0);
  return (
    <div className="tnum flex flex-col gap-1">
      <p className="m-0">
        {t("disk.totals", { total: fmtBytes(view.total_bytes), logs: fmtBytes(view.logs_bytes), checkpoints: fmtBytes(view.checkpoints_bytes), unassigned: fmtBytes(unassigned) })}
      </p>
      {view.filesystems.map((f) => (
        <p key={f.paths.join()} className="m-0 text-ui text-ink-2">
          {t("disk.free", { free: fmtBytes(f.free_bytes), total: fmtBytes(f.total_bytes), paths: f.paths.join(", ") })}
        </p>
      ))}
      {compact !== undefined && <p className="m-0 text-ui text-ink-2">{compact > 0 ? t("disk.compact", { size: fmtBytes(compact) }) : t("disk.compacted")}</p>}
    </div>
  );
}

function Runs({ runs, canWrite, why, onDelete }: { runs: DiskRun[]; canWrite: boolean; why: string | undefined; onDelete: (run: DiskRun) => void }) {
  const t = useT();
  const [sort, setSort] = useState<{ key: SortKey; asc: boolean }>({ key: "total_bytes", asc: false });
  const [all, setAll] = useState(false);
  const sorted = [...runs].sort((a, b) => (sort.asc ? 1 : -1) * (a[sort.key] - b[sort.key]));
  return (
    <Section title={t("disk.runs")} flush>
      <table className="tnum w-full border-separate border-spacing-0 text-ui">
        <thead>
          <tr>
            <th scope="col" className={TH}>{t("disk.col.run")}</th>
            <th scope="col" className={cn(TH, "max-md:hidden")}>{t("disk.col.dataset")}</th>
            {SIZES.map((c) => (
              <th key={c.key} scope="col" className={cn(TH, "text-right", c.key !== "total_bytes" && "max-sm:hidden")} aria-sort={sort.key === c.key ? (sort.asc ? "ascending" : "descending") : undefined}>
                <button
                  type="button"
                  onClick={() => setSort((s) => ({ key: c.key, asc: s.key === c.key && !s.asc }))}
                  className={cn("min-h-6 cursor-pointer hover:text-ink", sort.key === c.key && "text-ink underline underline-offset-4")}
                >
                  {t(c.label)}
                </button>
              </th>
            ))}
            <th scope="col" className={cn(TH, "text-right")}>
              <span className="sr-only">{t("disk.col.actions")}</span>
            </th>
          </tr>
        </thead>
        <tbody>
          {(all ? sorted : sorted.slice(0, FIRST_RUNS)).map((r) => (
            <tr key={r.id} className="group">
              <td className={cn(TD, "[overflow-wrap:anywhere]")}>
                <Link to={`/runs/${encodeURIComponent(r.id)}`}>{r.title}</Link>
                <span className="block text-xs text-ink-2">
                  {r.env}, {r.state_label}
                  {short(r) && `, ${t("disk.epochs", { done: r.epochs_done, planned: r.planned_epochs })}`}
                </span>
                <Leftovers run={r} />
              </td>
              <td className={cn(TD, "max-md:hidden")}>{datasetName(r.dataset)}</td>
              <td className={cn(TD, "text-right whitespace-nowrap max-sm:hidden")}>{size(r.logs_bytes)}</td>
              <td className={cn(TD, "text-right whitespace-nowrap max-sm:hidden")}>{size(r.checkpoints_bytes)}</td>
              <td className={cn(TD, "text-right whitespace-nowrap")}>
                {size(r.total_bytes)}
                {r.shared_bytes > 0 && <span className="block text-xs text-ink-2">{t("disk.shared", { size: fmtBytes(r.shared_bytes) })}</span>}
              </td>
              <td className={cn(TD, "text-right")}>
                {r.files.length > 0 && (
                  <>
                    <Button
                      type="button"
                      disabled={!canWrite || r.blocked !== null}
                      aria-label={t("disk.deleteOf", { name: r.title })}
                      aria-describedby={why}
                      className="h-auto min-h-8 py-1"
                      onClick={() => onDelete(r)}
                    >
                      {t("disk.delete")}
                    </Button>
                    {r.blocked && <span className="block text-xs text-ink-2">{t(`disk.blocked.${r.blocked}`)}</span>}
                  </>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      {sorted.length > FIRST_RUNS && <ShowAllButton expanded={all} total={sorted.length} onToggle={() => setAll((v) => !v)} />}
    </Section>
  );
}

function Unassigned({ folders }: { folders: DiskView["unassigned"] }) {
  const t = useT();
  const [all, setAll] = useState(false);
  return (
    <Section title={t("disk.unassigned")} description={t("disk.unassigned.help")} flush>
      <table className="tnum w-full border-separate border-spacing-0 text-ui">
        <thead>
          <tr>
            <th scope="col" className={TH}>{t("disk.col.folder")}</th>
            <th scope="col" className={cn(TH, "text-right")}>{t("disk.col.files")}</th>
            <th scope="col" className={cn(TH, "text-right")}>{t("disk.col.size")}</th>
          </tr>
        </thead>
        <tbody>
          {(all ? folders : folders.slice(0, FIRST_FOLDERS)).map((u) => (
            <tr key={u.folder} className="group">
              <td className={cn(TD, "[overflow-wrap:anywhere]")}>{u.folder}</td>
              <td className={cn(TD, "text-right")}>{u.files}</td>
              <td className={cn(TD, "text-right whitespace-nowrap")}>{fmtBytes(u.bytes)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {folders.length > FIRST_FOLDERS && <ShowAllButton expanded={all} total={folders.length} onToggle={() => setAll((v) => !v)} />}
    </Section>
  );
}
