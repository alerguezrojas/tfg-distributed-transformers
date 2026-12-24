import { useQuery } from "@tanstack/react-query";
import { api } from "../../lib/api";
import { Notice } from "../inside/common";

/** Why the notes cannot be read, or null. Without it a damaged file would look like having no notes. */
export function useNotesProblem(): string | null {
  const { data } = useQuery({ queryKey: ["notes"], queryFn: api.notesStatus });
  return data?.problem ? data.detail : null;
}

export function NotesNotice() {
  const problem = useNotesProblem();
  return problem && <Notice>{problem}</Notice>;
}
