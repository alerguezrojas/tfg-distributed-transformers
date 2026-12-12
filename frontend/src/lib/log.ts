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

/** The lines that call for a look: warnings, errors and Python tracebacks. */
const ISSUE = /\[WARN|\[ERROR|Traceback/;

export function isIssue(text: string): boolean {
  return ISSUE.test(text);
}

/** Positions (in ``lines``) of the lines that contain ``term`` (case-insensitive); none without a term. */
export function matchPositions(lines: readonly LogLine[], term: string): number[] {
  const needle = term.trim().toLowerCase();
  if (!needle) return [];
  const out: number[] = [];
  lines.forEach((l, i) => {
    if (l.text.toLowerCase().includes(needle)) out.push(i);
  });
  return out;
}

/** The position that follows (``dir`` 1) or precedes (-1) ``at`` among ``count`` items, wrapping at
 * the ends; ``at`` -1 (nothing chosen yet) goes to the first or the last. */
export function stepWrap(at: number, count: number, dir: 1 | -1): number {
  if (count <= 0) return -1;
  if (at < 0) return dir === 1 ? 0 : count - 1;
  return (at + dir + count) % count;
}

/** The nearest issue line after (``dir`` 1) or before (-1) position ``from`` in ``lines`` (``from``
 * -1: start from the top for 1 and from the end for -1), without wrapping; -1 when there is none. */
export function nextIssue(lines: readonly LogLine[], from: number, dir: 1 | -1): number {
  let i = from < 0 ? (dir === 1 ? 0 : lines.length - 1) : from + dir;
  for (; i >= 0 && i < lines.length; i += dir) if (isIssue(lines[i]!.text)) return i;
  return -1;
}

/** The text of a download: the lines on screen, one per row. */
export function linesText(lines: LogLine[]): string {
  return lines.map((l) => l.text).join("\n") + "\n";
}
