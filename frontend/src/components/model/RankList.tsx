import { Link } from "react-router-dom";
import type { ModelView } from "../../lib/api";
import { modelHref, valueAxis } from "../../lib/models";
import { modelName } from "../../lib/names";
import { cn } from "../../lib/utils";

type Point = ModelView["speeds"][number]["points"][number];

/** Networks on one axis, best first, with the one of the page in ink: each name is the link to its
 * sheet. The axis starts near the lowest value, so it is a dot and not a bar. */
export function RankList({ points, own, format, label }: { points: Point[]; own: string; format: (v: number) => string; label: string }) {
  const { lo, hi } = valueAxis(points.map((p) => p.value));
  return (
    <ol aria-label={label} className="m-0 flex list-none flex-col p-0 text-ui">
      {points.map((p) => {
        const me = p.id === own;
        const at = `${(((p.value - lo) / (hi - lo)) * 100).toFixed(1)}%`;
        return (
          <li key={p.id} aria-current={me || undefined} className="grid grid-cols-[8.75rem_minmax(0,1fr)_3.75rem] items-center gap-3 border-b border-rule-soft py-[3px]">
            {me ? (
              <span className="truncate font-semibold">{modelName(p.id)}</span>
            ) : (
              <Link to={modelHref(p.id)} className="truncate text-ink-2 hover:text-ink hover:underline">
                {modelName(p.id)}
              </Link>
            )}
            <span aria-hidden className="relative h-4">
              <span className="absolute inset-y-1/2 left-0 h-px w-full bg-rule-soft" />
              <span
                className={cn("absolute top-1/2 -translate-x-1/2 -translate-y-1/2 rounded-full", me ? "size-2.5 bg-accent" : "size-2 bg-rule-strong")}
                style={{ left: at }}
              />
            </span>
            <span className={cn("text-right tabular-nums", me ? "font-semibold" : "text-ink-2")}>{format(p.value)}</span>
          </li>
        );
      })}
    </ol>
  );
}
