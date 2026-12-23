import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { useT } from "../../i18n";
import { ApiError, api, type SavedComparison } from "../../lib/api";
import { compareSearch, parseCompare } from "../../lib/compare";
import { cn, fmtDate } from "../../lib/utils";
import { useCanWrite } from "../explore/DownloadAction";
import { Dialog } from "../ui/Dialog";
import { Button, Fold, Input } from "../ui/primitives";

const KEY = ["comparisons"];

/** Keep the current selection under a name, and go back to the ones kept. ``current`` is the query
 * string of what is on screen, or null when there is nothing to save. Without permission to write the
 * buttons stay, disabled, with the reason. */
export function SavedComparisons({ current }: { current: string | null }) {
  const t = useT();
  const client = useQueryClient();
  const write = useCanWrite();
  const { data, error } = useQuery({ queryKey: KEY, queryFn: api.comparisons });
  const [saving, setSaving] = useState(false);
  const blocked = !write.can || !!data?.problem;
  const items = data?.items ?? [];

  return (
    <div className="flex flex-col gap-2">
      {saving && current ? (
        <NameForm
          label={t("cmp.saved.save")}
          initial=""
          submit={(name) => api.saveComparison({ name, search: current })}
          onDone={() => setSaving(false)}
        />
      ) : (
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
          <Button type="button" disabled={blocked || !current} onClick={() => setSaving(true)}>
            {t("cmp.saved.save")}
          </Button>
          {write.why && <span className="text-ui text-ink-2">{t(write.why === "readOnly" ? "note.readOnly" : "note.locked")}</span>}
        </div>
      )}
      {data?.problem && <p className="m-0 text-ui text-ink-2">{data.detail}</p>}
      {error && <p className="m-0 text-ui text-ink-2">{t("cmp.saved.loadError", { message: error.message })}</p>}
      {items.length > 0 && (
        <Fold summary={t("cmp.saved.list", { n: items.length })}>
          <ul className="m-0 max-w-[80ch] list-none p-0" aria-label={t("cmp.saved.title")}>
            {items.map((item) => (
              <Saved
                key={item.id}
                item={item}
                current={current}
                blocked={blocked}
                onRemoved={(left) => client.setQueryData(KEY, left)}
              />
            ))}
          </ul>
        </Fold>
      )}
    </div>
  );
}

function Saved({ item, current, blocked, onRemoved }: {
  item: SavedComparison;
  current: string | null;
  blocked: boolean;
  onRemoved: (left: Awaited<ReturnType<typeof api.deleteComparison>>) => void;
}) {
  const t = useT();
  const client = useQueryClient();
  const [search] = useSearchParams();
  const [mode, setMode] = useState<"show" | "rename" | "delete">("show");
  // The name that was on screen when the deletion was asked for: if another tab changed it, the server
  // says so, and confirming again deletes the one now shown.
  const [seen, setSeen] = useState(item.name);
  const remove = useMutation({
    mutationFn: () => api.deleteComparison(item.id, seen),
    onSuccess: onRemoved,
    onError: async (error) => {
      await client.invalidateQueries({ queryKey: KEY });
      if (!(error instanceof ApiError) || error.status !== 412) return;
      const now = client.getQueryData<Awaited<ReturnType<typeof api.comparisons>>>(KEY)?.items.find((c) => c.id === item.id);
      if (now) setSeen(now.name);
    },
  });
  const state = parseCompare(new URLSearchParams(item.search));
  const open = current !== null && compareSearch(state) === current;

  return (
    <li className="m-0 flex flex-col gap-1 border-b border-rule-soft py-1.5 last:border-b-0">
      {mode === "rename" ? (
        <NameForm
          label={t("cmp.saved.renameOf", { name: item.name })}
          initial={item.name}
          currentName={item.name}
          submit={(name, seen) => api.renameComparison(item.id, { name, seen })}
          onDone={() => setMode("show")}
        />
      ) : (
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
          <Link
            to={{ search: compareSearch(state, search) }}
            aria-current={open ? "page" : undefined}
            // On a narrow screen the name keeps a readable width and the rest goes under it.
            className={cn("min-w-0 flex-[1_1_14rem] [overflow-wrap:anywhere]", open && "font-medium")}
          >
            {item.name}
          </Link>
          <span className="tnum text-ink-2">{fmtDate(item.created)}</span>
          <span className="flex gap-2">
            <Button type="button" disabled={blocked} aria-label={t("cmp.saved.renameOf", { name: item.name })} onClick={() => setMode("rename")}>
              {t("cmp.saved.rename")}
            </Button>
            <Button type="button" disabled={blocked} aria-label={t("cmp.saved.deleteOf", { name: item.name })} onClick={() => {
              setSeen(item.name);
              remove.reset();
              setMode("delete");
            }}>
              {t("cmp.saved.delete")}
            </Button>
          </span>
        </div>
      )}
      {mode === "delete" && (
        // Cancel goes first: it is what the dialog focuses.
        <Dialog
          title={t("cmp.saved.confirm", { name: item.name })}
          onCancel={() => setMode("show")}
          actions={
            <>
              <Button type="button" onClick={() => setMode("show")}>{t("common.cancel")}</Button>
              <Button type="button" primary disabled={remove.isPending} onClick={() => remove.mutate()}>{t("cmp.saved.delete")}</Button>
            </>
          }
        >
          {remove.error && <p role="alert" className="m-0 text-critical">{remove.error.message}</p>}
        </Dialog>
      )}
    </li>
  );
}

/** One field: the name, to save the selection or to rename a saved one. */
function NameForm({ label, initial, currentName, submit, onDone }: {
  label: string;
  initial: string;
  /** The name it has now, when renaming. */
  currentName?: string;
  submit: (name: string, seen?: string) => Promise<unknown>;
  onDone: () => void;
}) {
  const t = useT();
  const client = useQueryClient();
  const [name, setName] = useState(initial);
  // The name this change is made on: if another tab gave it a different one, the server says so.
  const [seen, setSeen] = useState(currentName);
  // After a 412 the refreshed name is shown, and saving again replaces that one.
  const [conflict, setConflict] = useState(false);
  if (conflict && seen !== currentName) setSeen(currentName);
  const save = useMutation({
    mutationFn: () => submit(name, seen),
    onSuccess: async () => {
      await client.invalidateQueries({ queryKey: KEY });
      onDone();
    },
    onError: async (error) => {
      await client.invalidateQueries({ queryKey: KEY });
      if (error instanceof ApiError && error.status === 412) setConflict(true);
    },
  });
  return (
    <form
      aria-label={label}
      className="flex flex-col gap-2"
      onSubmit={(e) => {
        e.preventDefault();
        if (name.trim()) save.mutate();
      }}
    >
      <div className="flex flex-wrap items-center gap-2">
        <Input autoFocus aria-label={t("cmp.saved.name")} placeholder={t("cmp.saved.name")} maxLength={80} value={name} onChange={(e) => setName(e.target.value)} className="min-w-52 flex-1 sm:max-w-80" />
        <Button type="submit" primary disabled={save.isPending || !name.trim()}>{t("cmp.saved.submit")}</Button>
        <Button type="button" onClick={onDone}>{t("common.cancel")}</Button>
      </div>
      {save.error && <p role="alert" className="m-0 text-ui text-critical">{save.error.message}</p>}
      {conflict && <p className="m-0 text-ui text-ink-2">{t("cmp.saved.nowNamed", { name: currentName ?? "" })}</p>}
    </form>
  );
}
