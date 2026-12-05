// Logic of the Log tab: which lines the filter keeps and where its text sits in each one. Pure.
import { t } from "../i18n";
import { fmtInt } from "./format";
import type { RunLog } from "./api";

export interface LogLine {
  /** Line number in the whole log (the API sends only its tail). */
  n: number;
  text: string;
}

/** The lines of ``log`` whose text contains ``term`` (case-insensitive); all of them without a term. */
export function filterLines(log: Pick<RunLog, "lines" | "first_line">, term: string): LogLine[] {
  const all = log.lines.map((text, i) => ({ n: log.first_line + i, text }));
  const needle = term.trim().toLowerCase();
  return needle ? all.filter((l) => l.text.toLowerCase().includes(needle)) : all;
}

export interface Piece {
  text: string;
  hit: boolean;
}

/** ``text`` cut into pieces, the ones that match ``term`` flagged (case-insensitive). */
export function splitMatches(text: string, term: string): Piece[] {
  const needle = term.trim().toLowerCase();
  if (!needle) return [{ text, hit: false }];
  const lower = text.toLowerCase();
  const out: Piece[] = [];
  let at = 0;
  for (let i = lower.indexOf(needle); i >= 0; i = lower.indexOf(needle, at)) {
    if (i > at) out.push({ text: text.slice(at, i), hit: false });
    out.push({ text: text.slice(i, i + needle.length), hit: true });
    at = i + needle.length;
  }
  if (at < text.length) out.push({ text: text.slice(at), hit: false });
  return out.length ? out : [{ text, hit: false }];
}

const nf = fmtInt;

/** What the toolbar says about the lines on screen. */
export function logSummary(log: RunLog, shown: number, term: string): string {
  const tail = log.truncated
    ? t("log.tail", { shown: nf(log.lines.length), total: nf(log.total_lines) })
    : t("log.all", { total: nf(log.total_lines) });
  return term.trim() ? t("log.match", { shown: nf(shown), tail }) : tail;
}

/** The text of a download: the lines on screen, one per row. */
export function linesText(lines: LogLine[]): string {
  return lines.map((l) => l.text).join("\n") + "\n";
}
