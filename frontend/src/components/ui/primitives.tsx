// Building blocks of the visual system (docs/web_v2.md, "Sistema visual"), owned by the project.
// Big surfaces are white with a 24 px radius and no border, controls and segmented switches are
// pills, and the accent colour is only for links, the selected item, the focus ring and the
// primary action. No upper-case labels, no monospace for data.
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

/** A surface: a white block with a 24 px radius (charts, tables, settings). */
export function Panel({ className, ...p }: HTMLAttributes<HTMLDivElement>) {
  return <div className={cn("rounded-surface bg-surface", className)} {...p} />;
}

/** Dense table: sticky header on surface-2, 40 px rows, thin rules (Runs and Inside use it). */
export const TH =
  "sticky top-[var(--sticky-top)] z-10 h-9 border-b border-rule-soft bg-surface-2 px-3 text-left text-xs font-medium whitespace-nowrap text-ink-2";
export const TD = "border-b border-rule-soft px-3 py-2 align-top group-last:border-b-0";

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
      className={cn("w-full cursor-pointer border-t border-rule-soft px-3 py-2.5 text-ui font-medium text-accent hover:bg-surface-2", className)}
    >
      {expanded ? t("common.showFewer") : t("common.showAll", { n: total })}
    </button>
  );
}

/** The page title: 26-32 px, semibold, tight. */
export function PageTitle({ className, ...p }: HTMLAttributes<HTMLHeadingElement>) {
  return (
    <h1
      className={cn("text-[clamp(26px,3.2vw,32px)] leading-[1.15] font-semibold tracking-[-0.025em] [overflow-wrap:anywhere]", className)}
      {...p}
    />
  );
}

/** A page section of the Run overview: a 21-26 px title, a lead paragraph, then its content. */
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
    <section id={id} className={cn("flex flex-col gap-5", className)}>
      <div className="flex flex-wrap items-end justify-between gap-x-4 gap-y-2">
        <div className="min-w-0">
          <h2 className="text-[clamp(21px,2.4vw,26px)] leading-[1.15] font-semibold tracking-[-0.025em]">{title}</h2>
          {description && <p className="mt-1.5 max-w-3xl text-base text-ink-2">{description}</p>}
        </div>
        {actions}
      </div>
      {children}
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

const PILL: Record<Tone, string> = {
  ok: "bg-good-soft text-good",
  warn: "bg-warning-soft text-warning",
  error: "bg-critical-soft text-critical",
  info: "bg-surface-2 text-ink-2",
  neutral: "bg-surface-2 text-ink-2",
};

/** A short status label on a soft tint of its tone (the state pill of the run bar). */
export function StatePill({ tone, children, className }: { tone: Tone; children: ReactNode; className?: string }) {
  return (
    <span className={cn("inline-block rounded-full px-2.5 py-0.5 text-[13px] leading-5 font-medium", PILL[tone], className)}>
      {children}
    </span>
  );
}

const LEVEL_ICON: Record<Tone, { icon: LucideIcon; className: string; label: MessageKey }> = {
  error: { icon: AlertOctagon, className: "text-critical", label: "level.critical" },
  warn: { icon: AlertTriangle, className: "text-warning", label: "level.warning" },
  ok: { icon: Info, className: "text-accent", label: "level.ok" },
  info: { icon: Info, className: "text-accent", label: "level.note" },
  neutral: { icon: Info, className: "text-accent", label: "level.note" },
};

/** Level icon (critical, warning or note) with its accessible name. */
export function LevelIcon({ level, className }: { level: Tone; className?: string }) {
  const { icon: Icon, className: cls, label } = LEVEL_ICON[level];
  return <Icon aria-label={t(label)} role="img" size={18} strokeWidth={1.6} className={cn("shrink-0", cls, className)} />;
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

/** A quiet note on a white surface: an info icon and the text, one block per message. */
export function NoteList({ items, className }: { items: { level: Tone; text: ReactNode }[]; className?: string }) {
  return (
    <ul className={cn("m-0 flex list-none flex-col rounded-[20px] bg-surface p-0", className)}>
      {items.map((it, i) => (
        <li key={i} className="flex items-start gap-4 border-b border-rule-soft px-6 py-5 last:border-b-0 sm:px-7">
          <LevelIcon level={it.level} className="mt-0.5" />
          <p className="m-0 max-w-3xl text-[15px] leading-6">{it.text}</p>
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
    <div className="flex items-start gap-3 rounded-[20px] bg-surface px-5 py-4">
      <Icon aria-hidden size={18} strokeWidth={1.6} className="mt-0.5 shrink-0 text-accent" />
      <div className="flex min-w-0 flex-col gap-1.5">
        <p className="text-ink-2">{children}</p>
        {command && (
          <code className="w-fit max-w-full overflow-x-auto rounded-lg bg-surface-2 px-2 py-1 font-mono text-xs">
            {command}
          </code>
        )}
      </div>
    </div>
  );
}

const control =
  "h-9 rounded-control border border-rule-strong bg-surface px-3.5 text-ui text-ink placeholder:text-ink-2";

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
  return <select className={cn(control, "pr-8", className)} {...p} />;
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

const TRACK = "inline-flex max-w-full gap-1 overflow-x-auto rounded-full bg-surface-2 p-[3px]";
const SEGMENT = "min-h-[34px] cursor-pointer rounded-full px-3.5 text-ui font-medium whitespace-nowrap";
const SEGMENT_ON = "bg-surface text-ink shadow-[var(--pill-shadow)]";
const SEGMENT_OFF = "text-ink-2 hover:text-ink";

/** Segmented control in a pill track: the selected segment is a raised white pill. */
export function Segmented<T extends string>({ label, options, value, onChange, className }: SegmentedProps<T>) {
  return (
    <div role="group" aria-label={label} className={cn(TRACK, className)}>
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          aria-pressed={o.value === value}
          aria-label={o.short || o.icon ? o.label : undefined}
          title={o.short || o.icon ? o.label : undefined}
          onClick={() => onChange(o.value)}
          className={cn(SEGMENT, (o.short || o.icon) && "px-2.5", o.value === value ? SEGMENT_ON : SEGMENT_OFF, o.muted && "opacity-60")}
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

/** Tabs in the same pill track as the segmented control. */
export function Tabs<T extends string>({ label, tabs, value, onChange, panelId }: TabsProps<T>) {
  return (
    <div role="tablist" aria-label={label} className={cn(TRACK, "self-start")}>
      {tabs.map(([id, text]) => (
        <button
          key={id}
          type="button"
          role="tab"
          id={`tab-${id}`}
          aria-selected={value === id}
          aria-controls={panelId}
          onClick={() => onChange(id)}
          className={cn(SEGMENT, value === id ? SEGMENT_ON : SEGMENT_OFF)}
        >
          {text}
        </button>
      ))}
    </div>
  );
}
