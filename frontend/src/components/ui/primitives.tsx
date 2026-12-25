// Building blocks of the visual system (docs/web_v2.md, "Sistema visual"), owned by the project.
// Cards on the page, each with a one-line head (title, help, actions) and its content right under it. Help is one click away (Info), never a paragraph beside
// the figure. Colour belongs to the data: the interface marks what is selected with ink and weight,
// the accent is only for links and the focus ring, and ``action`` for the main button. No upper-case labels or question titles.
import { useId, useState, type ComponentProps, type ButtonHTMLAttributes, type HTMLAttributes, type InputHTMLAttributes, type ReactNode, type SelectHTMLAttributes } from "react";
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

/** A title that explains itself: with ``help`` it is a button (dotted underline) that opens the
 * explanation under it. No icon beside every title. */
export function Titled({ title, help, as: As = "h2", className }: { title: string; help?: ReactNode; as?: "h1" | "h2" | "h3"; className?: string }) {
  return help ? (
    <Disclosure note={help}>
      {(button) => (
        <As className={cn("m-0", className)}>
          <button {...button} className="cursor-pointer text-left underline decoration-rule-strong decoration-dotted decoration-1 underline-offset-[5px] hover:decoration-ink">
            {title}
          </button>
        </As>
      )}
    </Disclosure>
  ) : (
    <As className={cn("m-0", className)}>{title}</As>
  );
}

/** The word "Help" where there is no title in sight to carry the explanation. */
export function Help({ about, children }: { /** What it explains, for its accessible name. */ about: string; children: ReactNode }) {
  return (
    <Disclosure note={children}>
      {(button) => (
        <button {...button} aria-label={t("common.helpAbout", { about })} className="cursor-pointer text-ui text-ink-2 underline decoration-rule-strong decoration-dotted underline-offset-4 hover:text-ink">
          {t("common.help")}
        </button>
      )}
    </Disclosure>
  );
}

function Disclosure({ note, children }: { note: ReactNode; children: (button: ButtonHTMLAttributes<HTMLButtonElement>) => ReactNode }) {
  const [open, setOpen] = useState(false);
  const id = useId();
  return (
    <span
      className="relative inline-flex min-w-0"
      onKeyDown={(e) => e.key === "Escape" && setOpen(false)}
      onBlur={(e) => !e.currentTarget.contains(e.relatedTarget) && setOpen(false)}
    >
      {children({ type: "button", "aria-expanded": open, "aria-controls": id, onClick: () => setOpen((o) => !o) })}
      <span id={id} role="note" hidden={!open} className="absolute top-full left-0 z-40 mt-2 w-[min(24rem,75vw)] rounded-control bg-page px-3.5 py-3 text-ui font-normal text-ink shadow-pop">
        {note}
      </span>
    </span>
  );
}

/** Dense table: sticky header over an ink rule, 36 px rows, thin rules (Runs and Inside use it). */
export const TH =
  "narrow sticky top-[var(--sticky-top)] z-10 h-8 border-b border-rule-strong bg-page px-3 text-left text-xs font-medium first:pl-0 whitespace-nowrap text-ink-2";
export const TD = "border-b border-rule-soft px-3 py-1.5 align-top first:pl-0 group-last:border-b-0";

/** A block the reader opens when they want it (``<details>``): for what is secondary, so that the
 * main thing is not pushed down. Nothing in it scrolls by itself. */
export function Fold({ summary, children, className }: { summary: ReactNode; children: ReactNode; className?: string }) {
  return (
    <details className={cn("text-ui", className)}>
      <summary className="w-fit rounded-sm text-ink-2 select-none hover:text-ink">{summary}</summary>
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

const PAGE_TITLE = "display text-[1.875rem] leading-[1.2] [overflow-wrap:anywhere]";

/** The page title. */
export function PageTitle({ className, ...p }: HTMLAttributes<HTMLHeadingElement>) {
  return <h1 className={cn("m-0", PAGE_TITLE, className)} {...p} />;
}

/** The head of a page: its title, what it is for (``help``, on demand), a fact worth seeing at once
 * (``note``) and its controls on the right. With ``tabs`` (what the page shows) they take the place
 * of the title, which the tab that leads to the page already says; it stays for screen readers. */
export function PageHead({ id, title, help, note, tabs, children }: { id?: string; title: string; help?: ReactNode; note?: ReactNode; tabs?: ReactNode; children?: ReactNode }) {
  return (
    <header id={id} className="flex min-h-9 flex-wrap items-center justify-between gap-x-6 gap-y-2">
      <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-1">
        {tabs ? (
          <span className="flex min-w-0 flex-wrap items-center gap-x-6">
            <PageTitle className="sr-only">{title}</PageTitle>
            {tabs}
            {help && <Help about={title}>{help}</Help>}
          </span>
        ) : (
          <Titled as="h1" title={title} help={help} className={PAGE_TITLE} />
        )}
        {note && <p className="tnum m-0 text-ui text-ink-2">{note}</p>}
      </div>
      {children}
    </header>
  );
}

/** A part of a page: a rule, its title and its content on the page itself; the filled cards are for
 * what is drawn. A ``description`` that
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
    <section id={id} className={cn("mt-5 min-w-0 border-t border-rule pt-5", className)}>
      <div className="flex min-h-8 flex-wrap items-baseline justify-between gap-x-6 gap-y-2">
        <div className="flex min-w-0 flex-wrap items-baseline gap-x-3">
          <Titled title={title} help={help} className="display text-[1.3125rem] leading-7" />
          {!help && description && <div className="text-ui text-ink-2">{description}</div>}
        </div>
        {actions}
      </div>
      <div className={cn("flex min-w-0 flex-col", flush ? "pt-2" : "gap-4 pt-3")}>{children}</div>
    </section>
  );
}

// State: a word, and only when there is something to say. What went well is quiet; a warning is in
// ink and a failure in its colour. No dots or icons: in a list they repeat and stop meaning anything.
const TONE = {
  ok: "text-ink-2",
  warn: "font-medium text-ink",
  error: "font-medium text-critical",
  info: "text-ink-2",
  neutral: "text-ink-2",
} as const;

export type Tone = keyof typeof TONE;

export function toneOf(tone: string): Tone {
  return tone in TONE ? (tone as Tone) : "neutral";
}

/** The state of something, as a word. */
export function StateText({ tone, children, className }: { tone: Tone; children: ReactNode; className?: string }) {
  return <span className={cn("text-ui whitespace-nowrap", TONE[tone], className)}>{children}</span>;
}

const LEVEL: Record<Tone, MessageKey> = { error: "level.critical", warn: "level.warning", ok: "level.ok", info: "level.note", neutral: "level.note" };

/** "Critical:" or "Warning:" before a message; a plain note only says so to a screen reader. */
export function Level({ level }: { level: Tone }) {
  const loud = level === "error" || level === "warn";
  return <span className={loud ? TONE[level] : "sr-only"}>{t(LEVEL[level])}: </span>;
}

/** Messages about a run or a view, one per line, each with its level in words. */
export function NoteList({ items, className }: { items: { level: Tone; text: ReactNode }[]; className?: string }) {
  return (
    <ul className={cn("m-0 flex list-none flex-col gap-1 p-0", className)}>
      {items.map((it, i) => (
        <li key={i} className="max-w-[85ch] text-ui">
          <Level level={it.level} />
          <span>{it.text}</span>
        </li>
      ))}
    </ul>
  );
}

/** A quiet line for "nothing here" and, when useful, the command to fix it. */
export function EmptyState({ command, children }: { command?: string; children: ReactNode }) {
  return (
    <div className="flex min-w-0 flex-col gap-1.5">
      <p className="m-0 text-ink-2">{children}</p>
      {command && <code className="w-fit max-w-full overflow-x-auto rounded-[4px] bg-surface-2 px-2 py-1 font-mono text-xs">{command}</code>}
    </div>
  );
}

const control =
  "h-8 rounded-control border border-rule bg-page px-2.5 text-ui text-ink placeholder:text-ink-2";

/** The look of a button, also for a link that takes the place of one. */
export function buttonClass({ primary = false, className }: { primary?: boolean; className?: string } = {}) {
  return cn(
    control,
    "inline-flex shrink-0 cursor-pointer items-center gap-1.5 rounded-button px-3.5 hover:bg-surface-2 hover:no-underline disabled:cursor-not-allowed disabled:opacity-50",
    primary && "border-action bg-action font-medium text-on-action hover:bg-action hover:opacity-90",
    className,
  );
}

export function Button({ primary, className, ...p }: ComponentProps<"button"> & { primary?: boolean }) {
  return <button className={buttonClass({ primary, className })} {...p} />;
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
  /** ``tabs``: words, for choosing what the page below shows. */
  look?: "buttons" | "tabs";
}

/** A tab is a word on the rule of its bar, the selected one underlined in ink. The tabs of a run (pages/Run.tsx) use them too. */
export const TAB = "inline-flex h-9 shrink-0 cursor-pointer items-center border-b-2 text-sm whitespace-nowrap hover:no-underline";
export const TAB_ON = "border-ink font-medium text-ink hover:text-ink";
export const TAB_OFF = "border-transparent text-ink-2 hover:text-ink";
const SEGMENT = "inline-flex h-7 shrink-0 cursor-pointer items-center rounded-full px-3 text-ui whitespace-nowrap";
// The options share a tray; the selected one is a raised pill on it.
const SEGMENT_ON = "bg-raised font-medium text-ink";
const SEGMENT_OFF = "text-ink-2 hover:text-ink";

/** Choose one of a few: pills on a tray with the selected one raised, or words. */
export function Segmented<T extends string>({ label, options, value, onChange, className, look = "buttons" }: SegmentedProps<T>) {
  const tabs = look === "tabs";
  return (
    <div role="group" aria-label={label} className={cn("inline-flex max-w-full overflow-x-auto", tabs ? "gap-6" : "rounded-full bg-surface-2 p-0.5", className)}>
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

/** Tabs: words, the selected one underlined (like the tabs of a run). */
export function Tabs<T extends string>({ label, tabs, value, onChange, panelId }: TabsProps<T>) {
  return (
    <div role="tablist" aria-label={label} className="flex max-w-full gap-6 self-start overflow-x-auto">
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
