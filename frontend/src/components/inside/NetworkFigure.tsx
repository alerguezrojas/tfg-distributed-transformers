import type { ReactNode } from "react";
import { useT } from "../../i18n";
import { fmtValue } from "../../lib/charts";
import { blockNumber, plainOperator, variesALot, type Stage } from "../../lib/insideTour";
import { cn } from "../../lib/utils";

/** What lights up in the figure: stage keys, plus "blocks" for the repeated blocks, "input" and
 * "output". An empty set lights everything. */
export type Lit = ReadonlySet<string>;

export interface BlockPaint {
  /** Colour per block (``null``: no value at this epoch). */
  colors: (string | null)[];
  /** Value per block, shown at the end of its row. */
  values: (number | null)[];
  log: boolean;
}

export interface OutputBars {
  classes: string[];
  probs: number[];
  label: number;
  pred: number;
}

interface Props {
  stages: Stage[];
  /** Block names in depth order (layer names, e.g. ``blocks.0``). */
  blockNames: string[];
  lit?: Lit;
  paint?: BlockPaint | null;
  /** Each block's values over the run, drawn as a small line with its own scale. */
  sparks?: (number | null)[][] | null;
  selected?: number | null;
  onBlock?: (i: number) => void;
  input?: ReactNode;
  output?: OutputBars | null;
  compact?: boolean;
}

const dim = (lit: Lit | undefined, key: string) => (lit && lit.size > 0 && !lit.has(key) ? "opacity-35" : "opacity-100");

/** The network of the run as a column on the dark slab: input, the stages of its architecture
 * table (the repeated blocks one row each, coloured by a metric) and the output. The same figure
 * serves the tour (``lit`` follows the step) and the workbench (``onBlock`` picks a block). */
export function NetworkFigure(p: Props) {
  const t = useT();
  const to = t("tour.to");
  // Blocks are drawn under the first stage that repeats; with no table, as a stage of their own.
  const stages: Stage[] = p.stages.length
    ? p.stages
    : [{ key: "blocks", name: t("tour.blocks"), operator: "", shape: "", params: "", blocks: p.blockNames.length }];
  // The first stage that repeats holds the block rows (none when there are no block names).
  const blockStage = p.blockNames.length ? stages.findIndex((s) => s.blocks > 0) : -1;
  // In the steps that do not look at the blocks they fold into one row, so the figure fits.
  const folded = !p.onBlock && (!p.paint || (!!p.lit && p.lit.size > 0 && !p.lit.has("blocks")));
  return (
    <figure className="m-0 flex flex-col gap-2 text-slab-ink" aria-label={t("tour.figureAria", { n: p.blockNames.length })}>
      {p.input && (
        <Row lit={dim(p.lit, "input")} title={t("tour.input")}>
          {p.input}
        </Row>
      )}
      {stages.map((s, i) => {
        const repeated = i === blockStage;
        return (
          <Row
            key={s.key}
            lit={dim(p.lit, repeated ? "blocks" : s.key)}
            title={s.name}
            note={s.params}
            sub={s.operator ? plainOperator(s.operator, to) : undefined}
          >
            {repeated && (folded ? <Folded n={p.blockNames.length} /> : <Blocks {...p} />)}
          </Row>
        );
      })}
      {blockStage < 0 && p.blockNames.length > 0 && (
        <Row lit={dim(p.lit, "blocks")} title={t("tour.blocks")}>
          <Blocks {...p} />
        </Row>
      )}
      {p.output && (
        <Row lit={dim(p.lit, "output")} title={t("tour.output")}>
          <Output out={p.output} />
        </Row>
      )}
    </figure>
  );
}

function Row({ lit, title, note, sub, children }: { lit: string; title: string; note?: string; sub?: string; children?: ReactNode }) {
  return (
    <div className={cn("rounded-2xl border border-white/10 bg-white/[0.03] px-4 py-2.5 motion-safe:transition-opacity motion-safe:duration-500", lit)}>
      <div className="flex items-baseline justify-between gap-3">
        <span className="text-ui font-semibold">{title}</span>
        {note && <span className="text-xs whitespace-nowrap text-slab-ink-2 tabular-nums">{note}</span>}
      </div>
      {sub && <p className="m-0 mt-0.5 text-xs leading-5 text-slab-ink-2">{sub}</p>}
      {children && <div className="mt-2">{children}</div>}
    </div>
  );
}

function Folded({ n }: { n: number }) {
  return (
    <div aria-hidden className="flex gap-[3px]">
      {Array.from({ length: n }, (_, i) => (
        <span key={i} className="h-3 min-w-0 flex-1 rounded-[3px] bg-white/[0.08]" />
      ))}
    </div>
  );
}

function Blocks(p: Props) {
  const t = useT();
  const pick = p.onBlock;
  return (
    <ol className="m-0 flex list-none flex-col gap-px p-0">
      {p.blockNames.map((name, i) => {
        const color = p.paint?.colors[i] ?? null;
        const value = p.paint?.values[i] ?? null;
        const spark = p.sparks?.[i];
        const label = t("tour.block", { n: blockNumber(i) });
        const body = (
          <>
            <span className="w-16 shrink-0 text-[11px] leading-4 text-slab-ink-2">{label}</span>
            <span
              aria-hidden
              className="h-3 min-w-0 flex-1 rounded-[4px] motion-safe:transition-colors motion-safe:duration-500"
              style={{ background: color ?? "rgba(255,255,255,0.06)" }}
            />
            {spark && <Spark row={spark} />}
            <span className="w-14 shrink-0 text-right text-[11px] leading-4 text-slab-ink tabular-nums">
              {value == null ? "-" : fmtValue(value, 3)}
            </span>
          </>
        );
        const ring = p.selected === i ? "ring-2 ring-white/80" : "";
        return (
          <li key={name}>
            {pick ? (
              <button
                type="button"
                onClick={() => pick(i)}
                aria-pressed={p.selected === i}
                aria-label={t("bench.pickBlock", { n: blockNumber(i), name })}
                className={cn("flex w-full items-center gap-2 rounded-md px-1 py-px text-left hover:bg-white/[0.06] focus-visible:outline-2 focus-visible:outline-white", ring)}
              >
                {body}
              </button>
            ) : (
              <div className="flex items-center gap-2 px-1 py-px" title={name}>
                {body}
              </div>
            )}
          </li>
        );
      })}
    </ol>
  );
}

/** A block's values over the run on its own scale: the shape, not the size. */
function Spark({ row }: { row: (number | null)[] }) {
  const v = row.map((x) => (x != null && Number.isFinite(x) ? x : null));
  const ok = v.filter((x): x is number => x !== null);
  if (ok.length < 2) return <span className="w-14 shrink-0" />;
  const lo = Math.min(...ok);
  const hi = Math.max(...ok);
  const W = 56;
  const H = 16;
  const pts = v
    .map((x, i) => (x === null ? null : `${((i / (v.length - 1)) * W).toFixed(1)},${(H - 2 - ((x - lo) / (hi - lo || 1)) * (H - 4)).toFixed(1)}`))
    .filter(Boolean)
    .join(" ");
  return (
    <svg aria-hidden viewBox={`0 0 ${W + 6} ${H}`} className="h-4 w-14 shrink-0 overflow-visible">
      <polyline points={pts} fill="none" stroke="currentColor" strokeOpacity="0.7" strokeWidth="1.25" />
      {variesALot(row) && <circle cx={W + 4} cy={H / 2} r="2.5" fill="#f0885a" />}
    </svg>
  );
}

function Output({ out }: { out: OutputBars }) {
  const t = useT();
  return (
    <ul className="m-0 flex list-none flex-col gap-1 p-0">
      {out.classes.map((c, i) => {
        const p = out.probs[i] ?? 0;
        return (
          <li key={c} className="flex items-center gap-2 text-xs">
            <span className={cn("w-24 shrink-0 truncate", i === out.pred ? "font-semibold text-slab-ink" : "text-slab-ink-2")}>{c}</span>
            <span className="h-2 min-w-0 flex-1 overflow-hidden rounded-full bg-white/[0.06]">
              <span
                className="block h-full rounded-full bg-[#b9b0f2] motion-safe:transition-[width] motion-safe:duration-700"
                style={{ width: `${Math.round(p * 100)}%` }}
              />
            </span>
            <span className="w-10 shrink-0 text-right tabular-nums">{Math.round(p * 100)} %</span>
            <span className="w-16 shrink-0 text-slab-ink-2">{i === out.label ? t("tour.truth") : ""}</span>
          </li>
        );
      })}
    </ul>
  );
}
