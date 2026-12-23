import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useId, useState } from "react";
import { useT } from "../../i18n";
import { api, type RunRow } from "../../lib/api";
import { parseTags } from "../../lib/runs";
import { useCanWrite } from "../explore/DownloadAction";
import { Button, Input } from "../ui/primitives";
import { TagList } from "../runs/TagList";

/** What the user wrote about the run and its tags, and the form to change them. Without permission to
 * write the button stays, disabled, with the reason. */
export function RunNote({ run }: { run: RunRow }) {
  const t = useT();
  const [editing, setEditing] = useState(false);
  const write = useCanWrite();
  const tags = run.tags ?? [];
  const empty = !run.user_note && tags.length === 0;
  if (editing) return <NoteForm run={run} onDone={() => setEditing(false)} />;
  return (
    <section aria-label={t("note.title")} className="flex max-w-[80ch] flex-col gap-2">
      {run.user_note && <p className="m-0 whitespace-pre-wrap [overflow-wrap:anywhere]">{run.user_note}</p>}
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <TagList tags={tags} />
        <Button type="button" disabled={!write.can} onClick={() => setEditing(true)}>
          {t(empty ? "note.add" : "note.edit")}
        </Button>
        {write.why && <span className="text-ui text-ink-2">{t(write.why === "readOnly" ? "note.readOnly" : "note.locked")}</span>}
      </div>
    </section>
  );
}

function NoteForm({ run, onDone }: { run: RunRow; onDone: () => void }) {
  const t = useT();
  const client = useQueryClient();
  const id = useId();
  const [text, setText] = useState(run.user_note ?? "");
  const [tags, setTags] = useState((run.tags ?? []).join(", "));
  // The tags already in use, so that the same thing is not called two ways.
  const known = [...new Set((client.getQueryData<RunRow[]>(["runs"]) ?? []).flatMap((r) => r.tags ?? []))].sort();
  const save = useMutation({
    mutationFn: () => api.writeNote(run.id, { text, tags: parseTags(tags) }),
    onSuccess: async () => {
      await Promise.all([client.invalidateQueries({ queryKey: ["run", run.id] }), client.invalidateQueries({ queryKey: ["runs"] })]);
      onDone();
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
      <div className="flex gap-2">
        <Button type="submit" primary disabled={save.isPending}>{t("note.save")}</Button>
        <Button type="button" onClick={onDone}>{t("note.cancel")}</Button>
      </div>
    </form>
  );
}
