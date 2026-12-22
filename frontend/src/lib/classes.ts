// Logic of "Grade by grade" / "Class by class" and of the shading of the confusion matrix, with the
// sentences computed from it. Pure; the numbers are the API's.
import { t } from "../i18n";
import type { ClassReport } from "./api";
import { classTag } from "./cases";

/** Shade of a cell, 0 to 85 (percent of the accent over the surface): the row share, saturating
 * at 90%. The diagonal is the usual deep cell of a good model. */
export function shadePercent(share: number): number {
  return Math.round(Math.min(1, share / 0.9) * 85);
}

/** The cell is dark enough for light text. */
export const isDeepCell = (share: number): boolean => shadePercent(share) >= 72;

/** The class that takes most of the mistakes of a row, how many and out of how many. */
export function topMistake(row: number[], own: number): { to: number; n: number; errors: number } | null {
  let to = -1;
  let errors = 0;
  row.forEach((n, j) => {
    if (j === own) return;
    errors += n;
    if (n > 0 && (to < 0 || n > (row[to] ?? 0))) to = j;
  });
  return to < 0 ? null : { to, n: row[to] ?? 0, errors };
}

/** Label of a matrix row: the class name, with its tag in front when the name is long (the
 * columns only have room for the tag). */
export function rowLabel(classes: string[], i: number): string {
  const name = classes[i] ?? String(i);
  const tag = classTag(classes, i);
  // Every row whose column shows a number gets that number, so the rows read alike; a name that
  // already ends in it ('ISUP 3') is left as it is.
  return tag === name || name.endsWith(` ${tag}`) ? name : `${tag}. ${name}`;
}

/** Errors of a confusion matrix, and how many of them fall on a neighbouring class. */
export function errorSpread(confusion: number[][]): { errors: number; nearby: number } {
  let errors = 0;
  let nearby = 0;
  confusion.forEach((row, i) =>
    row.forEach((n, j) => {
      if (i === j) return;
      errors += n;
      if (Math.abs(i - j) === 1) nearby += n;
    }),
  );
  return { errors, nearby };
}

/** '70% of the mistakes are one grade off.' Only for ordered classes with at least one mistake. */
export function nearbySentence(r: Pick<ClassReport, "ordinal" | "confusion">): string | null {
  if (!r.ordinal) return null;
  const { errors, nearby } = errorSpread(r.confusion);
  if (errors <= 0) return null;
  return t("classes.nearby", { pct: Math.round((nearby / errors) * 100) });
}

/** The classes with the lowest recall (those with validation samples), lowest first: two when
 * there are four classes or more, else the lowest one. */
export function lowestRecall(r: Pick<ClassReport, "classes" | "recall" | "support">): { name: string; recall: number }[] {
  const known = r.classes
    .map((name, i) => ({ name, recall: r.recall[i], n: r.support[i] ?? 0 }))
    .filter((c): c is { name: string; recall: number; n: number } => c.recall != null && c.n > 0)
    .sort((a, b) => a.recall - b.recall);
  return known.slice(0, r.classes.length >= 4 ? 2 : 1).map(({ name, recall }) => ({ name, recall }));
}

/** '0.85': a recall for a card. */
export const fmtRecall = (recall: number | null | undefined): string => (recall == null ? "-" : recall.toFixed(2));

/** 'ISUP 3 (0.49) and ISUP 2 (0.52) have the lowest recall.' */
export function recallSentence(r: Pick<ClassReport, "classes" | "recall" | "support">): string | null {
  const low = lowestRecall(r).map((c) => `${c.name} (${fmtRecall(c.recall)})`);
  if (low.length === 0) return null;
  return low.length === 1
    ? t("classes.lowest1", { names: low[0] ?? "" })
    : t("classes.lowest2", { names: low.join(` ${t("common.and")} `) });
}
