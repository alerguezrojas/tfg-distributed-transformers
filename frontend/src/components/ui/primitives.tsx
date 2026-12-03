// Building blocks of the visual system (docs/web_v2.md, "Sistema visual"), owned by the project.
// Radius 4 px in controls and 6 px in panels, 1 px rules, no shadows; the accent colour is only
// for links, the selected tab or nav item, the focus ring and the primary action.
import { AlertOctagon, AlertTriangle, Info, type LucideIcon } from "lucide-react";
import type {
  ButtonHTMLAttributes,
  HTMLAttributes,
  InputHTMLAttributes,
  ReactNode,
  SelectHTMLAttributes,
} from "react";
import { cn } from "../../lib/utils";

/** A panel: only charts and tables live in one. */
export function Panel({ className, ...p }: HTMLAttributes<HTMLDivElement>) {
  return <div className={cn("rounded-panel border border-rule bg-surface", className)} {...p} />;
}

/** Dense table: 32 px sticky header on surface-2, 36 px rows, 1 px rules (Runs and Inside use it). */
export const TH =
  "sticky top-0 z-10 h-8 border-b border-rule bg-surface-2 px-3 text-left text-xs font-medium whitespace-nowrap text-ink-2";
export const TD = "border-b border-rule px-3 py-1.5 align-top group-last:border-b-0";

/** A page section: 14 px semibold title, 13 px description, then its content. */
export function Section({
  title,
  description,
  actions,
  className,
  children,
}: {
  title: string;
  description?: ReactNode;
  actions?: ReactNode;
  className?: string;
  children: ReactNode;
}) {
  return (
    <section className={cn("flex flex-col gap-3", className)}>
      <div className="flex flex-wrap items-end justify-between gap-x-4 gap-y-2">
        <div className="min-w-0">
          <h2 className="text-sm font-semibold">{title}</h2>
          {description && <p className="text-ui text-ink-2">{description}</p>}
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

/** Dot plus label. */
export function Status({ tone, children, className }: { tone: Tone; children: ReactNode; className?: string }) {
  return (
    <span className={cn("inline-flex items-center gap-2 whitespace-nowrap", className)}>
      <StatusDot tone={tone} />
      {children}
    </span>
  );
}

const LEVEL_ICON: Record<Tone, { icon: LucideIcon; className: string; label: string }> = {
  error: { icon: AlertOctagon, className: "text-critical", label: "Critical" },
  warn: { icon: AlertTriangle, className: "text-warning", label: "Warning" },
  ok: { icon: Info, className: "text-ink-3", label: "OK" },
  info: { icon: Info, className: "text-ink-3", label: "Note" },
  neutral: { icon: Info, className: "text-ink-3", label: "Note" },
};

/** Level icon (critical, warning or note) with its accessible name. */
export function LevelIcon({ level, className }: { level: Tone; className?: string }) {
  const { icon: Icon, className: cls, label } = LEVEL_ICON[level];
  return <Icon aria-label={label} role="img" size={16} strokeWidth={1.5} className={cn("shrink-0", cls, className)} />;
}

/** Compact list with a level icon per line; the text is in ink, never in the level's colour. */
export function LevelList({ items, className }: { items: { level: Tone; text: ReactNode }[]; className?: string }) {
  return (
    <ul className={cn("flex flex-col gap-1.5", className)}>
      {items.map((it, i) => {
        return (
          <li key={i} className="flex items-start gap-2">
            <LevelIcon level={it.level} className="mt-0.5" />
            <span>{it.text}</span>
          </li>
        );
      })}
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
    <div className="flex items-start gap-3 rounded-panel border border-rule bg-surface-2 px-4 py-3">
      <Icon aria-hidden size={16} strokeWidth={1.5} className="mt-0.5 shrink-0 text-ink-3" />
      <div className="flex min-w-0 flex-col gap-1.5">
        <p className="text-ink-2">{children}</p>
        {command && (
          <code className="w-fit max-w-full overflow-x-auto rounded-control border border-rule bg-surface px-2 py-1 font-mono text-xs">
            {command}
          </code>
        )}
      </div>
    </div>
  );
}

const control =
  "h-8 rounded-control border border-rule-strong bg-surface px-2.5 text-ui text-ink placeholder:text-ink-3";

export function Button({
  primary,
  className,
  ...p
}: ButtonHTMLAttributes<HTMLButtonElement> & { primary?: boolean }) {
  return (
    <button
      className={cn(
        control,
        "inline-flex cursor-pointer items-center gap-1.5 hover:bg-surface-2",
        primary && "border-accent bg-accent text-on-accent hover:bg-accent hover:opacity-90",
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

interface SegmentedProps<T extends string> {
  label: string;
  options: readonly { value: T; label: string }[];
  value: T;
  onChange: (value: T) => void;
  className?: string;
}

/** Small segmented control (28 px): the selected segment is filled with surface-2 and ink. */
export function Segmented<T extends string>({ label, options, value, onChange, className }: SegmentedProps<T>) {
  return (
    <div
      role="group"
      aria-label={label}
      className={cn("inline-flex h-7 max-w-full overflow-x-auto rounded-control border border-rule-strong", className)}
    >
      {options.map((o, i) => (
        <button
          key={o.value}
          type="button"
          aria-pressed={o.value === value}
          onClick={() => onChange(o.value)}
          className={cn(
            "cursor-pointer whitespace-nowrap px-2.5 text-ui focus-visible:outline-offset-[-2px]",
            i > 0 && "border-l border-rule-strong",
            o.value === value ? "bg-surface-2 font-medium text-ink" : "text-ink-2 hover:text-ink",
          )}
        >
          {o.label}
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

/** Tabs: the selected one has a 2 px accent underline; the text goes from ink-2 to ink. */
export function Tabs<T extends string>({ label, tabs, value, onChange, panelId }: TabsProps<T>) {
  return (
    <div role="tablist" aria-label={label} className="flex gap-1 overflow-x-auto border-b border-rule">
      {tabs.map(([id, text]) => (
        <button
          key={id}
          role="tab"
          id={`tab-${id}`}
          aria-selected={value === id}
          aria-controls={panelId}
          onClick={() => onChange(id)}
          className={cn(
            "-mb-px cursor-pointer whitespace-nowrap border-b-2 px-3 py-2 text-ui focus-visible:outline-offset-[-2px]",
            value === id ? "border-accent font-medium text-ink" : "border-transparent text-ink-2 hover:text-ink",
          )}
        >
          {text}
        </button>
      ))}
    </div>
  );
}
