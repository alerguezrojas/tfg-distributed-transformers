import { useT } from "../../i18n";
import { cn } from "../../lib/utils";

/** The user's tags of a run, in words: nothing when it has none. */
export function TagList({ tags, className }: { tags: string[]; className?: string }) {
  const t = useT();
  if (!tags.length) return null;
  return (
    <ul aria-label={t("note.tagsOf")} className={cn("m-0 inline-flex list-none flex-wrap gap-x-2 p-0 text-ui text-accent", className)}>
      {tags.map((tag) => (
        <li key={tag}>#{tag}</li>
      ))}
    </ul>
  );
}
