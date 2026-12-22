// Building blocks of the visual system (docs/web_v2.md, "Sistema visual"), owned by the project.
// Cards on the page, each with a one-line head (title, help, actions) and its content right under it. Help is one click away (Info), never a paragraph beside
// the figure. Colour belongs to the data: the interface marks what is selected with ink and weight,
// the accent is only for links and the focus ring, and ``action`` for the main button. No upper-case labels or question titles.
import { AlertOctagon, AlertTriangle, ChevronRight, CircleHelp, Info, type LucideIcon } from "lucide-react";
import { useId, useState, type ButtonHTMLAttributes, type HTMLAttributes, type InputHTMLAttributes, type ReactNode, type SelectHTMLAttributes } from "react";
import { t } from "../../i18n";
import type { MessageKey } from "../../i18n/en";
import { cn } from "../../lib/utils";

/** A figure or a chart: a panel of its own on the desk, and without a frame inside another panel. */
export function Plate({ className, ...p }: HTMLAttributes<HTMLDivElement>) {
  return <div className={cn("plate min-w-0", className)} {...p} />;
}

/** The frame of what is handled as a unit: a form, a notice, the log. */
export function Panel({ className, ...p }: HTMLAttributes<HTMLDivElement>) {
  return <div className={cn("panel", className)} {...p} />;
}

/** Help on demand: a small button beside a title that opens its explanation. */
export function Help({ about, children }: { /** What it explains, for its accessible name. */ about: string; children: ReactNode }) {
  const [open, setOpen] = useState(false);
  const id = useId();
  return (
    <span
      className="relative inline-flex"
      onKeyDown={(e) => e.key === "Escape" && setOpen(false)}
      onBlur={(e) => !e.currentTarget.contains(e.relatedTarget) && setOpen(false)}
    >
      <button
        type="button"
        aria-expanded={open}
        aria-controls={id}
        aria-label={t("common.help", { about })}
        onClick={() => setOpen((o) => !o)}
        className="grid size-6 cursor-pointer place-items-center rounded-control text-ink-2 hover:bg-surface-2 hover:text-ink aria-expanded:text-ink"
      >
        <CircleHelp aria-hidden size={14} strokeWidth={1.6} />
      </button>
      <span
        id={id}
        role="note"
        hidden={!open}
        className="absolute top-full left-0 z-40 mt-1 w-[min(22rem,70vw)] rounded-control bg-page px-3.5 py-3 text-ui font-normal text-ink shadow-pop"
      >
        {children}
      </span>
    </span>
  );
}

/** Dense table: sticky header over an ink rule, 36 px rows, thin rules (Runs and Inside use it). */
export const TH =
  "narrow sticky top-[var(--sticky-top)] z-10 h-8 border-b border-rule-strong bg-surface px-3 text-left text-xs font-medium whitespace-nowrap text-ink-2";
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
  return <h1 className={cn("m-0 text-xl leading-7 font-semibold tracking-[-0.01em] [overflow-wrap:anywhere]", className)} {...p} />;
}

/** The head of a page: its title, what it is for (``help``, on demand), a fact worth seeing at once
 * (``note``) and its controls on the right. With ``tabs`` (what the page shows) they take the place
 * of the title, which the tab that leads to the page already says; it stays for screen readers. */
export function PageHead({ id, title, help, note, tabs, children }: { id?: string; title: string; help?: ReactNode; note?: ReactNode; tabs?: ReactNode; children?: ReactNode }) {
  return (
    <header id={id} className="flex min-h-9 flex-wrap items-center justify-between gap-x-6 gap-y-2">
      <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-1">
        <span className={cn("flex min-w-0 items-center", tabs ? "gap-3" : "gap-1")}>
          <PageTitle className={tabs ? "sr-only" : undefined}>{title}</PageTitle>
          {tabs}
          {help && <Help about={title}>{help}</Help>}
        </span>
        {note && <p className="tnum m-0 text-ui text-ink-2">{note}</p>}
      </div>
      {children}
    </header>
  );
}

/** A panel of a page: head of one line (title, help, actions) and its content. A ``description`` that
 * is text is help; anything else (a live state) is shown in the head. */
export function Section({
  id,
  title,
  description,
  actions,
  className,
  flush,
  children,
}: {
  /** Anchor of the section (``#id``), for the "On this page" bar. */
  id?: string;
  title: string;
  description?: ReactNode;
  actions?: ReactNode;
  className?: string;
  /** No padding around the content: for a table that takes the whole panel. */
  flush?: boolean;
  children: ReactNode;
}) {
  const help = typeof description === "string" ? description : null;
  return (
    <section id={id} className={cn("panel min-w-0", className)}>
      <div className="flex min-h-8 flex-wrap items-center justify-between gap-x-6 gap-y-2 px-5 pt-4">
        <div className="flex min-w-0 flex-wrap items-center gap-x-3">
          <span className="flex items-center gap-1">
            <h2 className="m-0 text-base font-semibold">{title}</h2>
            {help && <Help about={title}>{help}</Help>}
          </span>
          {!help && description && <div className="text-ui text-ink-2">{description}</div>}
        </div>
        {actions}
      </div>
      <div className={cn("flex min-w-0 flex-col", flush ? "pt-3" : "gap-4 px-5 pt-3 pb-5")}>{children}</div>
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
    <ul className={cn("plate m-0 flex list-none flex-col py-0", className)}>
      {items.map((it, i) => (
        <li key={i} className="flex items-start gap-2.5 border-b border-rule-soft py-2.5 last:border-b-0">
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
    <div className="plate flex items-start gap-3">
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
  "h-8 rounded-control border border-rule bg-page px-2.5 text-ui text-ink placeholder:text-ink-2";

export function Button({
  primary,
  className,
  ...p
}: ButtonHTMLAttributes<HTMLButtonElement> & { primary?: boolean }) {
  return (
    <button
      className={cn(
        control,
        "inline-flex cursor-pointer items-center gap-1.5 rounded-button px-3.5 hover:bg-surface-2 disabled:cursor-not-allowed disabled:opacity-50",
        primary && "border-action bg-action font-medium text-on-action hover:bg-action hover:opacity-90",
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
  /** ``tabs``: pills without a tray, for choosing what the page below shows. */
  look?: "buttons" | "tabs";
}

/** A tab is a pill: the selected one is filled. The tabs of a run (pages/Run.tsx) use them too. */
export const TAB = "inline-flex h-7.5 shrink-0 cursor-pointer items-center rounded-full border px-3 text-ui whitespace-nowrap hover:no-underline";
export const TAB_ON = "border-rule bg-surface-2 font-medium text-ink hover:text-ink";
export const TAB_OFF = "border-transparent text-ink-2 hover:bg-surface-2 hover:text-ink";
const SEGMENT = "inline-flex h-7 shrink-0 cursor-pointer items-center rounded-full px-3 text-ui whitespace-nowrap";
// The options share a tray; the selected one is a raised pill on it.
const SEGMENT_ON = "bg-raised font-medium text-ink";
const SEGMENT_OFF = "text-ink-2 hover:text-ink";

/** Choose one of a few: pills on a tray with the selected one raised, or tabs. */
export function Segmented<T extends string>({ label, options, value, onChange, className, look = "buttons" }: SegmentedProps<T>) {
  const tabs = look === "tabs";
  return (
    <div role="group" aria-label={label} className={cn("inline-flex max-w-full overflow-x-auto", tabs ? "gap-1" : "rounded-full bg-surface-2 p-0.5", className)}>
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          aria-pressed={o.value === value}
          aria-label={o.short || o.icon ? o.label : undefined}
          title={o.short || o.icon ? o.label : undefined}
          onClick={() => onChange(o.value)}
          className={cn(
            tabs ? TAB : SEGMENT,
            !tabs && (o.short || o.icon) && "px-2",
            o.value === value ? (tabs ? TAB_ON : SEGMENT_ON) : tabs ? TAB_OFF : SEGMENT_OFF,
            o.muted && "opacity-60",
          )}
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
        "min-h-8 max-w-full cursor-pointer overflow-hidden rounded-full border px-3 text-ui text-ellipsis whitespace-nowrap",
        on ? "border-ink-2 bg-raised font-medium text-ink" : "border-rule text-ink-2 hover:border-rule-strong hover:text-ink",
        className,
      )}
      {...props}
    />
  );
}

/** Tabs: pills, the selected one filled (like the tabs of a run). */
export function Tabs<T extends string>({ label, tabs, value, onChange, panelId }: TabsProps<T>) {
  return (
    <div role="tablist" aria-label={label} className="flex max-w-full gap-1 self-start overflow-x-auto">
      {tabs.map(([id, text]) => (
        <button
          key={id}
          type="button"
          role="tab"
          id={`tab-${id}`}
          aria-selected={value === id}
          aria-controls={panelId}
          onClick={() => onChange(id)}
          className={cn(TAB, value === id ? TAB_ON : TAB_OFF)}
        >
          {text}
        </button>
      ))}
    </div>
  );
}
