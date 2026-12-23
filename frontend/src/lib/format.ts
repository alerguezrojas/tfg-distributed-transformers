// Number and date formats of the two languages (docs/web_idiomas.md, section 1): decimal point in
// both, and in Spanish a thin no-break space (U+202F) between the thousands, never a dot or a comma.
import { getLang } from "../i18n";

const THIN = " ";

/** Thousands grouping of an already formatted English number ("15,807" -> "15 807" in Spanish). */
export function group(text: string): string {
  return getLang() === "es" ? text.replaceAll(",", THIN) : text;
}

/** A number with thousands separators; ``maxDigits`` caps the decimals (none by default). */
export function fmtInt(n: number, maxDigits = 0): string {
  return group(n.toLocaleString("en-GB", { maximumFractionDigits: maxDigits }));
}

/** A date with its year ("1 Dec 2026" / "1 dic 2026") from its ISO form. */
export function fmtDay(iso: string): string {
  return new Date(`${iso}T12:00:00`).toLocaleDateString(getLang() === "es" ? "es-ES" : "en-GB", { day: "numeric", month: "short", year: "numeric" });
}

/** A date and time as the table of runs shows it ("5 Dec, 10:00" / "5 dic, 10:00"). */
export function fmtDateTime(d: Date): string {
  return d.toLocaleString(getLang() === "es" ? "es-ES" : "en-GB", {
    day: "numeric",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
  });
}

const locale = () => (getLang() === "es" ? "es-ES" : "en-GB");

/** "Tuesday 22 December", with the year when it is not this one. */
export function fmtLongDay(iso: string, now = new Date()): string {
  const d = new Date(`${iso.slice(0, 10)}T12:00:00`);
  if (Number.isNaN(d.getTime())) return iso;
  const text = d.toLocaleDateString(locale(), { weekday: "long", day: "numeric", month: "long", ...(d.getFullYear() !== now.getFullYear() && { year: "numeric" }) });
  return text.charAt(0).toUpperCase() + text.slice(1);
}

/** "19:52". */
export function fmtTime(iso: string): string {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleTimeString(locale(), { hour: "2-digit", minute: "2-digit" });
}
