// Building blocks of the visual system (docs/web_v2.md, "Sistema visual"), owned by the project.
// Ink on white, hairlines instead of boxes: figures and charts hang from a rule (Plate), tables sit
// on the page, and a frame (Panel) only goes around what is handled as a unit (a form, the log). Colour belongs to the data: the interface
// marks what is selected with ink and weight, and the accent is only for links and the focus ring.
// No pills, shadows, upper-case labels or monospace for data.
import { AlertOctagon, AlertTriangle, ChevronRight, Info, type LucideIcon } from "lucide-react";
import type {
  ButtonHTMLAttributes,
  HTMLAttributes,
  InputHTMLAttributes,
  ReactNode,
  SelectHTMLAttributes,
} from "react";
import { t } from "../../i18n";
import type { MessageKey } from "../../i18n/en";
import { cn } from "../../lib/utils";

/** A figure or a chart: a rule over it, no box. Several in a row line up by their rules. */
export function Plate({ className, ...p }: HTMLAttributes<HTMLDivElement>) {
  return <div className={cn("min-w-0 border-t border-rule-strong pt-3", className)} {...p} />;
}

/** The frame of what is handled as a unit: a form, a notice, the log. */
export function Panel({ className, ...p }: HTMLAttributes<HTMLDivElement>) {
  return <div className={cn("rounded-surface border border-rule bg-surface", className)} {...p} />;
}

/** Dense table: sticky header over an ink rule, 36 px rows, thin rules (Runs and Inside use it). */
export const TH =
  "narrow sticky top-[var(--sticky-top)] z-10 h-8 border-b border-ink bg-surface px-3 text-left text-xs font-medium whitespace-nowrap text-ink-2";
export const TD = "border-b border-rule-soft px-3 py-1.5 align-top group-last:border-b-0";

/** A block the reader opens when they want it (``<details>``): for what is secondary, so that the
 * main thing is not pushed down. Nothing in it scrolls by itself. */
export function Fold({ summary, children, className }: { summary: ReactNode; children: ReactNode; className?: string }) {
  return (
    <details className={cn("group text-ui", className)}>
      <summary className="flex w-fit cursor-pointer list-none items-center gap-1.5 rounded-sm font-medium text-ink-2 select-none hover:text-ink [&::-webkit-details-marker]:hidden">
        <ChevronRight aria-hidden size={14} strokeWidth={1.8} className="shrink-0 transition-transform group-open:rotate-90 motion-reduce:transition-none" />
        {summary}
      </summary>
      <div className="mt-2.5 flex flex-col gap-3">{children}</div>
    </details>
  );
}

/** The button under a table that shows only its first rows: "Show all (n)" and "Show fewer". */
export function ShowAllButton({ expanded, total, onToggle, className }: { expanded: boolean; total: number; onToggle: () => void; className?: string }) {
  return (
    <button
      type="button"
      aria-expanded={expanded}
      onClick={onToggle}
      className={cn("w-full cursor-pointer border-t border-rule-soft px-3 py-2.5 text-ui font-medium text-ink hover:bg-surface-2", className)}
    >
      {expanded ? t("common.showFewer") : t("common.showAll", { n: total })}
    </button>
  );
}

/** The page title. */
export function PageTitle({ className, ...p }: HTMLAttributes<HTMLHeadingElement>) {
  return (
    <h1
      className={cn("text-[clamp(23px,2.4vw,28px)] leading-[1.15] font-semibold tracking-[-0.01em] [overflow-wrap:anywhere]", className)}
      {...p}
    />
  );
}

/** A page section: from ``lg`` up its title and its one-line reading sit in the left margin, as
 * in a journal, and the figures take the column beside it; below, one over the other. */
export function Section({
  id,
  title,
  description,
  actions,
  className,
  children,
}: {
  /** Anchor of the section (``#id``), for the "On this page" bar. */
  id?: string;
  title: string;
  description?: ReactNode;
  actions?: ReactNode;
  className?: string;
  children: ReactNode;
}) {
  return (
    <section
      id={id}
      className={cn("grid gap-x-10 gap-y-4 border-t border-ink pt-3.5 lg:grid-cols-[13rem_minmax(0,1fr)]", className)}
    >
      <div className="flex min-w-0 flex-wrap items-start justify-between gap-x-4 gap-y-2 lg:flex-col lg:justify-start">
        <div className="min-w-0">
          <h2 className="text-xl font-semibold tracking-[-0.005em]">{title}</h2>
          {description && <p className="mt-1.5 max-w-prose text-ui text-ink-2">{description}</p>}
        </div>
        {actions}
      </div>
      <div className="flex min-w-0 flex-col gap-5">{children}</div>
    </section>
  );
}

// State: a dot (or an icon) plus a label; the text stays in ink. Server tones map onto it.
const DOT = {
  ok: "bg-good",
  warn: "bg-warning",
  error: "bg-critical",
  info: "bg-ink-3",
  neutral: "bg-ink-3",
} as const;

export type Tone = keyof typeof DOT;

export function toneOf(tone: string): Tone {
  return tone in DOT ? (tone as Tone) : "neutral";
}

export function StatusDot({ tone, label, className }: { tone: Tone; label?: string; className?: string }) {
  return <span {...(label ? { role: "img", "aria-label": label } : { "aria-hidden": true })} className={cn("inline-block size-2 shrink-0 rounded-full", DOT[tone], className)} />;
}

/** Dot plus label (rows of a table). */
export function Status({ tone, children, className }: { tone: Tone; children: ReactNode; className?: string }) {
  return (
    <span className={cn("inline-flex items-center gap-2 whitespace-nowrap", className)}>
      <StatusDot tone={tone} />
      {children}
    </span>
  );
}

/** The state of the run in its bar: a dot and its label. */
export function StatePill({ tone, children, className }: { tone: Tone; children: ReactNode; className?: string }) {
  return (
    <span className={cn("inline-flex items-center gap-1.5 text-ui text-ink", className)}>
      <StatusDot tone={tone} />
      {children}
    </span>
  );
}

const LEVEL_ICON: Record<Tone, { icon: LucideIcon; className: string; label: MessageKey }> = {
  error: { icon: AlertOctagon, className: "text-critical", label: "level.critical" },
  warn: { icon: AlertTriangle, className: "text-warning", label: "level.warning" },
  ok: { icon: Info, className: "text-ink-2", label: "level.ok" },
  info: { icon: Info, className: "text-ink-2", label: "level.note" },
  neutral: { icon: Info, className: "text-ink-2", label: "level.note" },
};

/** Level icon (critical, warning or note) with its accessible name. */
export function LevelIcon({ level, className }: { level: Tone; className?: string }) {
  const { icon: Icon, className: cls, label } = LEVEL_ICON[level];
  return <Icon aria-label={t(label)} role="img" size={16} strokeWidth={1.6} className={cn("shrink-0", cls, className)} />;
}

/** Compact list with a level icon per line; the text is in ink, never in the level's colour. */
export function LevelList({ items, className }: { items: { level: Tone; text: ReactNode }[]; className?: string }) {
  return (
    <ul className={cn("flex flex-col gap-2", className)}>
      {items.map((it, i) => {
        return (
          <li key={i} className="flex items-start gap-2.5">
            <LevelIcon level={it.level} className="mt-0.5" />
            <span>{it.text}</span>
          </li>
        );
      })}
    </ul>
  );
}

/** Notes about a run: an icon and the text, one line per message, between hairlines. */
export function NoteList({ items, className }: { items: { level: Tone; text: ReactNode }[]; className?: string }) {
  return (
    <ul className={cn("m-0 flex list-none flex-col border-t border-rule p-0", className)}>
      {items.map((it, i) => (
        <li key={i} className="flex items-start gap-2.5 border-b border-rule py-2.5">
          <LevelIcon level={it.level} className="mt-0.5" />
          <p className="m-0 max-w-3xl text-ui">{it.text}</p>
        </li>
      ))}
    </ul>
  );
}

/** A quiet block for "nothing here": icon, one sentence and, when useful, the command to fix it. */
export function EmptyState({
  icon: Icon = Info,
  command,
  children,
}: {
  icon?: LucideIcon;
  command?: string;
  children: ReactNode;
}) {
  return (
    <div className="flex items-start gap-3 border-y border-rule py-3.5">
      <Icon aria-hidden size={18} strokeWidth={1.6} className="mt-0.5 shrink-0 text-ink-2" />
      <div className="flex min-w-0 flex-col gap-1.5">
        <p className="text-ink-2">{children}</p>
        {command && (
          <code className="w-fit max-w-full overflow-x-auto rounded-[2px] bg-surface-2 px-2 py-1 font-mono text-xs">
            {command}
          </code>
        )}
      </div>
    </div>
  );
}

const control =
  "h-8 rounded-control border border-rule-strong bg-surface px-2.5 text-ui text-ink placeholder:text-ink-2";

export function Button({
  primary,
  className,
  ...p
}: ButtonHTMLAttributes<HTMLButtonElement> & { primary?: boolean }) {
  return (
    <button
      className={cn(
        control,
        "inline-flex cursor-pointer items-center gap-1.5 hover:bg-surface-2 disabled:cursor-not-allowed disabled:opacity-50",
        primary && "border-ink bg-ink text-page hover:bg-ink hover:opacity-90",
        className,
      )}
      {...p}
    />
  );
}

export function Input({ className, ...p }: InputHTMLAttributes<HTMLInputElement>) {
  return <input className={cn(control, className)} {...p} />;
}

export function Select({ className, ...p }: SelectHTMLAttributes<HTMLSelectElement>) {
  return <select className={cn(control, "pr-7", className)} {...p} />;
}

/** A native checkbox in the accent colour. Give it an accessible name (``aria-label``) or wrap it
 * in :func:`Check`. */
export function CheckBox({ className, ...p }: Omit<InputHTMLAttributes<HTMLInputElement>, "type">) {
  return <input type="checkbox" className={cn("size-4 shrink-0 cursor-pointer accent-accent disabled:cursor-not-allowed", className)} {...p} />;
}

/** A checkbox with its label to the right. */
export function Check({ label, className, ...p }: Omit<InputHTMLAttributes<HTMLInputElement>, "type"> & { label: ReactNode }) {
  return (
    <label className={cn("inline-flex cursor-pointer items-center gap-2 text-ui", className)}>
      <CheckBox {...p} />
      {label}
    </label>
  );
}

interface SegmentedProps<T extends string> {
  label: string;
  /** ``muted`` dims an option that leads to an empty view (it can still be chosen). */
  /** ``short`` or ``icon`` replace the visible text; ``label`` stays the accessible name. */
  options: readonly { value: T; label: string; muted?: boolean; short?: string; icon?: ReactNode }[];
  value: T;
  onChange: (value: T) => void;
  className?: string;
}

const SEGMENT = "h-8 cursor-pointer px-3 text-ui whitespace-nowrap border border-rule-strong -ml-px first:ml-0 first:rounded-l-control last:rounded-r-control";
// The selected one is outlined in ink, over its neighbours; no fill, so several in a row stay quiet.
const SEGMENT_ON = "relative z-[1] border-ink font-semibold text-ink";
const SEGMENT_OFF = "text-ink-2 hover:bg-surface-2 hover:text-ink";

/** Segmented control: joined buttons, the selected one outlined in ink. */
export function Segmented<T extends string>({ label, options, value, onChange, className }: SegmentedProps<T>) {
  return (
    <div role="group" aria-label={label} className={cn("inline-flex max-w-full overflow-x-auto", className)}>
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          aria-pressed={o.value === value}
          aria-label={o.short || o.icon ? o.label : undefined}
          title={o.short || o.icon ? o.label : undefined}
          onClick={() => onChange(o.value)}
          className={cn(SEGMENT, (o.short || o.icon) && "px-2", o.value === value ? SEGMENT_ON : SEGMENT_OFF, o.muted && "opacity-60")}
        >
          {o.icon ?? o.short ?? o.label}
        </button>
      ))}
    </div>
  );
}

interface TabsProps<T extends string> {
  label: string;
  tabs: readonly (readonly [T, string])[];
  value: T;
  onChange: (value: T) => void;
  panelId: string;
}

/** A button that stays on or off, for picking any number of a short list (classes, curves). */
export function Toggle({ on, className, ...props }: ButtonHTMLAttributes<HTMLButtonElement> & { on: boolean }) {
  return (
    <button
      type="button"
      aria-pressed={on}
      className={cn(
        "min-h-8 max-w-full cursor-pointer overflow-hidden rounded-control border px-2.5 text-ui text-ellipsis whitespace-nowrap",
        on ? "border-ink font-semibold text-ink" : "border-rule text-ink-2 hover:border-rule-strong hover:text-ink",
        className,
      )}
      {...props}
    />
  );
}

/** Tabs: words on a rule, the selected one underlined in ink (like the tabs of a run). */
export function Tabs<T extends string>({ label, tabs, value, onChange, panelId }: TabsProps<T>) {
  return (
    <div role="tablist" aria-label={label} className="flex max-w-full gap-5 self-start overflow-x-auto">
      {tabs.map(([id, text]) => (
        <button
          key={id}
          type="button"
          role="tab"
          id={`tab-${id}`}
          aria-selected={value === id}
          aria-controls={panelId}
          onClick={() => onChange(id)}
          className={cn(
            "min-h-9 cursor-pointer border-b-2 text-ui whitespace-nowrap",
            value === id ? "border-ink font-semibold text-ink" : "border-transparent text-ink-2 hover:text-ink",
          )}
        >
          {text}
        </button>
      ))}
    </div>
  );
}
