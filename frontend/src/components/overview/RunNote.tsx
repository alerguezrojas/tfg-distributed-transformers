import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useId, useState } from "react";
import { useT } from "../../i18n";
import { ApiError, api, type RunNoteView, type RunRow } from "../../lib/api";
import { parseTags } from "../../lib/runs";
import { useUnsaved } from "../../lib/unsaved";
import { useCanWrite } from "../explore/DownloadAction";
import { Dialog } from "../ui/Dialog";
import { Button, Input } from "../ui/primitives";
import { useNotesProblem } from "../runs/NotesNotice";
import { TagList } from "../runs/TagList";

const noteOf = (run: RunRow): RunNoteView => ({ text: run.user_note ?? "", tags: run.tags ?? [] });

/** What the user wrote about the run and its tags, and the form to change them. Without permission to
 * write the button stays, disabled, with the reason. */
export function RunNote({ run }: { run: RunRow }) {
  const t = useT();
  const [editing, setEditing] = useState(false);
  const write = useCanWrite();
  const problem = useNotesProblem();
  const tags = run.tags ?? [];
  const empty = !run.user_note && tags.length === 0;
  if (editing) return <NoteForm run={run} onDone={() => setEditing(false)} />;
  return (
    <section aria-label={t("note.title")} className="flex max-w-[80ch] flex-col gap-2">
      {run.user_note && <p className="m-0 whitespace-pre-wrap [overflow-wrap:anywhere]">{run.user_note}</p>}
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <TagList tags={tags} />
        <Button type="button" disabled={!write.can || problem !== null} onClick={() => setEditing(true)}>
          {t(empty ? "note.add" : "note.edit")}
        </Button>
        {problem && <span className="text-ui text-ink-2">{problem}</span>}
        {write.why && <span className="text-ui text-ink-2">{t(write.why === "readOnly" ? "note.readOnly" : "note.locked")}</span>}
      </div>
    </section>
  );
}

function NoteForm({ run, onDone }: { run: RunRow; onDone: () => void }) {
  const t = useT();
  const client = useQueryClient();
  const id = useId();
  // The note this change is made on: if another tab saved a different one, the server says so.
  const [seen, setSeen] = useState(() => noteOf(run));
  const [other, setOther] = useState<RunNoteView | null>(null);
  const [text, setText] = useState(run.user_note ?? "");
  const [tags, setTags] = useState((run.tags ?? []).join(", "));
  // The tags already in use, so that the same thing is not called two ways.
  const known = [...new Set((client.getQueryData<RunRow[]>(["runs"]) ?? []).flatMap((r) => r.tags ?? []))].sort();
  const dirty = text !== (run.user_note ?? "") || parseTags(tags).join() !== (run.tags ?? []).join();
  const leaving = useUnsaved(dirty);
  const save = useMutation({
    mutationFn: () => api.writeNote(run.id, { text, tags: parseTags(tags), seen }),
    onSuccess: async () => {
      await Promise.all([client.invalidateQueries({ queryKey: ["run", run.id] }), client.invalidateQueries({ queryKey: ["runs"] })]);
      if (leaving.state === "blocked") leaving.proceed();
      else onDone();
    },
    onError: async (error) => {
      leaving.reset?.(); // stay, with what was typed and the reason in sight
      if (!(error instanceof ApiError) || error.status !== 412) return;
      // Into the cache too, so that cancelling shows the note there is and not the old one.
      const now = noteOf((await client.fetchQuery({ queryKey: ["run", run.id], queryFn: () => api.run(run.id), staleTime: 0 })).run);
      void client.invalidateQueries({ queryKey: ["runs"] });
      setSeen(now);
      setOther(now);
    },
  });
  return (
    <form
      aria-label={t("note.title")}
      className="flex max-w-[80ch] flex-col gap-3"
      onSubmit={(e) => {
        e.preventDefault();
        save.mutate();
      }}
    >
      <label className="flex flex-col gap-1 text-ui">
        <span className="text-ink-2">{t("note.text")}</span>
        <textarea
          autoFocus
          rows={3}
          maxLength={2000}
          value={text}
          onChange={(e) => setText(e.target.value)}
          className="rounded-control border border-rule bg-page px-2.5 py-1.5 text-sm text-ink"
        />
      </label>
      <label className="flex flex-col gap-1 text-ui">
        <span className="text-ink-2">{t("note.tags")}</span>
        <Input value={tags} onChange={(e) => setTags(e.target.value)} aria-describedby={known.length ? id : undefined} />
      </label>
      {known.length > 0 && <p id={id} className="m-0 text-ui text-ink-2">{t("note.known", { tags: known.join(", ") })}</p>}
      {save.error && <p role="alert" className="m-0 text-ui text-critical">{save.error.message}</p>}
      {other && (
        <p className="m-0 text-ui text-ink-2 [overflow-wrap:anywhere]">
          {t("note.other", { note: [other.text, ...other.tags.map((x) => `#${x}`)].filter(Boolean).join(" ") || t("note.empty") })}
        </p>
      )}
      <div className="flex gap-2">
        <Button type="submit" primary disabled={save.isPending}>{t("note.save")}</Button>
        <Button type="button" onClick={onDone}>{t("note.cancel")}</Button>
      </div>
      {leaving.state === "blocked" && (
        <Dialog
          title={t("note.unsaved")}
          onCancel={leaving.reset}
          actions={
            <>
              <Button type="button" primary disabled={save.isPending} onClick={() => save.mutate()}>{t("note.saveLeave")}</Button>
              <Button type="button" onClick={leaving.proceed}>{t("note.leave")}</Button>
              <Button type="button" onClick={leaving.reset}>{t("note.stay")}</Button>
            </>
          }
        >
          {t("note.unsavedHelp")}
        </Dialog>
      )}
    </form>
  );
}
