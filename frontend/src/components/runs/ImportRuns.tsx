import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { useT } from "../../i18n";
import { api, type ImportResult } from "../../lib/api";
import { fmtBytes } from "../../lib/explore";
import { useCanWrite } from "../explore/DownloadAction";
import { Button } from "../ui/primitives";
import { Dialog } from "../ui/Dialog";

/** Bring here the runs trained on another machine: a zip, what was copied and what was not. */
export function ImportRuns() {
  const t = useT();
  const [open, setOpen] = useState(false);
  return (
    <>
      <Button type="button" onClick={() => setOpen(true)}>
        {t("import.open")}
      </Button>
      {open && <ImportDialog onClose={() => setOpen(false)} />}
    </>
  );
}

function ImportDialog({ onClose }: { onClose: () => void }) {
  const t = useT();
  const client = useQueryClient();
  const write = useCanWrite();
  const [file, setFile] = useState<File | null>(null);
  const send = useMutation({
    mutationFn: (zip: File) => api.importRuns(zip),
    // The list, the cards, the datasets, the predictor's checks: all of them count runs.
    onSettled: () => void client.invalidateQueries(),
  });
  return (
    <Dialog
      title={t("import.title")}
      // The upload would go on without anyone to tell how it ended.
      onCancel={() => !send.isPending && onClose()}
      actions={
        send.data ? (
          <Button primary type="button" onClick={onClose}>
            {t("import.close")}
          </Button>
        ) : (
          <>
            <Button primary type="button" disabled={!file || !write.can || send.isPending} onClick={() => file && send.mutate(file)}>
              {t("import.run")}
            </Button>
            <Button type="button" disabled={send.isPending} onClick={onClose}>
              {t("import.cancel")}
            </Button>
          </>
        )
      }
    >
      {send.data ? (
        <Result r={send.data} />
      ) : (
        <div className="flex flex-col gap-3">
          <p className="m-0">{t("import.lead")}</p>
          <label className="flex flex-col gap-1">
            <span>{t("import.file")}</span>
            <input
              type="file"
              accept=".zip,application/zip"
              disabled={!write.can || send.isPending}
              onChange={(e) => {
                setFile(e.target.files?.[0] ?? null);
                send.reset();
              }}
              className="max-w-full text-ink file:mr-3 file:h-8 file:cursor-pointer file:rounded-button file:border file:border-rule file:bg-page file:px-3.5 file:text-ui file:text-ink disabled:opacity-50"
            />
          </label>
          {write.why && <p className="m-0">{t(write.why === "readOnly" ? "import.readOnly" : "import.locked")}</p>}
          {send.isPending && file && <p role="status" className="m-0">{t("import.working", { name: file.name, size: fmtBytes(file.size) })}</p>}
          {send.error && <p role="alert" className="m-0 text-critical [overflow-wrap:anywhere]">{send.error.message}</p>}
        </div>
      )}
    </Dialog>
  );
}

function Result({ r }: { r: ImportResult }) {
  const t = useT();
  const nothing = r.files + r.repeated + r.n_different + r.n_unplaced === 0;
  const lines = [
    r.files > 0 || r.repeated > 0 ? t("import.runs", { n: r.runs }) : null,
    r.benchmarks > 0 ? t("import.benchmarks", { n: r.benchmarks }) : null,
    r.files > 0 ? t("import.files", { n: r.files, size: fmtBytes(r.bytes) }) : null,
    r.runs_present > 0 ? t("import.present", { n: r.runs_present }) : null,
  ].filter(Boolean);
  return (
    <div role="status" className="flex flex-col gap-3">
      <p className="m-0 text-ink">{nothing ? t("import.nothing") : lines.join(" ")}</p>
      <Left title={t("import.different", { n: r.n_different })} paths={r.different} total={r.n_different} />
      <Left title={t("import.unplaced", { n: r.n_unplaced })} paths={r.unplaced} total={r.n_unplaced} />
    </div>
  );
}

function Left({ title, paths, total }: { title: string; paths: string[]; total: number }) {
  const t = useT();
  if (!paths.length) return null;
  const shown = paths.slice(0, 5);
  return (
    <div>
      <p className="m-0">{title}</p>
      <ul className="m-0 list-none p-0 text-xs [overflow-wrap:anywhere]">
        {shown.map((p) => (
          <li key={p}>{p}</li>
        ))}
        {total > shown.length && <li>{t("import.more", { n: total - shown.length })}</li>}
      </ul>
    </div>
  );
}
