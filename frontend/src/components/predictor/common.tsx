import { useEffect, useState, type ReactNode } from "react";
import type { FormulaRow } from "../../lib/api";
import { useT } from "../../i18n";
import { cn } from "../../lib/utils";
import { Input, Panel, TD, TH } from "../ui/primitives";

/** A heading inside a view (the page itself has one title and one control). */
export function Block({ id, title, note, children }: { id?: string; title: string; note?: ReactNode; children: ReactNode }) {
  return (
    <section id={id} className="flex flex-col gap-3">
      <div>
        <h2 className="m-0 text-[22px] leading-tight font-semibold tracking-[-0.02em]">{title}</h2>
        {note && <p className="m-0 mt-1 max-w-3xl text-ui text-ink-2">{note}</p>}
      </div>
      {children}
    </section>
  );
}

/** The formulas of one quantity: term, value and the formula that gives it. */
export function FormulaTable({ title, note, rows }: { title: string; note?: ReactNode; rows: FormulaRow[] }) {
  const t = useT();
  if (!rows.length) return null;
  const last = rows.length - 1;
  return (
    <Block title={title} note={note}>
      <Panel className="overflow-auto">
        <table className="w-full border-separate border-spacing-0 text-ui">
          <caption className="sr-only">{title}</caption>
          <thead>
            <tr>
              <th scope="col" className={cn(TH, "pl-6")}>{t("pred.f.term")}</th>
              <th scope="col" className={cn(TH, "text-right")}>{t("pred.f.value")}</th>
              <th scope="col" className={cn(TH, "pr-6")}>{t("pred.f.formula")}</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={r.term} className="group hover:bg-surface-2">
                <th scope="row" className={cn(TD, "pl-6 text-left font-normal whitespace-nowrap", i === last && "font-semibold")}>{r.term}</th>
                <td className={cn(TD, "text-right whitespace-nowrap tabular-nums", i === last && "font-semibold text-accent")}>{r.value}</td>
                <td className={cn(TD, "pr-6 text-ink-2")}>{r.formula.replaceAll(" · ", " x ")}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Panel>
    </Block>
  );
}

/** A field of the form: its label above the control. */
export function Field({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
  return (
    <label className="flex min-w-0 flex-col gap-1 text-ui">
      <span className="text-ink-2">{label}</span>
      {children}
      {hint && <span className="text-xs text-ink-2">{hint}</span>}
    </label>
  );
}

interface NumberProps {
  label: string;
  value: number | null;
  min: number;
  max: number;
  step?: number;
  hint?: string;
  disabled?: boolean;
  /** An empty box is a valid answer (``null``): the validation size, the measured throughput. */
  optional?: boolean;
  onCommit: (v: number | null) => void;
}

/** A number box that tells the page once typing stops (each value is a request) and only if it is
 * inside its range. */
export function NumberField({ label, value, min, max, step = 1, hint, disabled, optional, onCommit }: NumberProps) {
  const t = useT();
  const [text, setText] = useState(value == null ? "" : String(value));
  // A value that changed from outside (a preset, a link) replaces what is typed.
  const [seen, setSeen] = useState(value);
  if (seen !== value) {
    setSeen(value);
    setText(value == null ? "" : String(value));
  }
  const parsed = text.trim() === "" ? (optional ? null : undefined) : Number(text);
  const valid = parsed === null || (parsed !== undefined && Number.isFinite(parsed) && parsed >= min && parsed <= max);
  useEffect(() => {
    if (!valid || parsed === undefined || parsed === value) return;
    const timer = setTimeout(() => onCommit(parsed), 450);
    return () => clearTimeout(timer);
  }, [parsed, valid, value, onCommit]);
  return (
    <Field label={label} hint={valid ? hint : t("pred.form.range", { min, max })}>
      <Input
        type="number"
        inputMode="decimal"
        min={min}
        max={max}
        step={step}
        value={text}
        disabled={disabled}
        aria-invalid={!valid}
        onChange={(e) => setText(e.target.value)}
        className="w-full tabular-nums"
      />
    </Field>
  );
}
