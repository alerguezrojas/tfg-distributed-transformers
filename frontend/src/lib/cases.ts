// Logic of "Case by case": which case opens first, what each one says about itself, how its
// probabilities and its thumbnail tag read. Pure; the component only draws what these return.
import { t } from "../i18n";
import type { Case } from "./api";

/** The model got the case wrong. */
export const isMisclassified = (c: Pick<Case, "label" | "pred">): boolean => c.label !== c.pred;

/** The highest probability of a case. */
export const maxProb = (c: Pick<Case, "probs">): number => c.probs.reduce((m, p) => (p > m ? p : m), 0);

/** Position (in ``cases``) of the case the viewer opens: the failed one with the lowest top
 * probability (the most doubtful mistake), else the first. */
export function initialCase(cases: Pick<Case, "label" | "pred" | "probs">[]): number {
  let pick = 0;
  let doubt = Infinity;
  cases.forEach((c, i) => {
    if (isMisclassified(c) && maxProb(c) < doubt) {
      pick = i;
      doubt = maxProb(c);
    }
  });
  return pick;
}

/** How many cases are wrong. */
export const misclassifiedCount = (cases: Pick<Case, "label" | "pred">[]): number =>
  cases.filter(isMisclassified).length;

/** 'Matches the label'; for a wrong case 'One grade off' / 'N grades off' when the classes are
 * ordered, else 'Misclassified'. */
export function caseVerdict(c: Pick<Case, "label" | "pred">, ordinal: boolean): string {
  if (!isMisclassified(c)) return t("case.matches");
  if (!ordinal) return t("case.misclassified");
  const gap = Math.abs(c.pred - c.label);
  return gap === 1 ? t("case.oneOff") : t("case.nOff", { n: gap });
}

/** The count line of the viewer: '5 of 16 misgraded' (ordered classes) or '5 of 16
 * misclassified'. */
export function countLine(wrong: number, total: number, ordinal: boolean): string {
  return t(ordinal ? "case.countGraded" : "case.countClass", { wrong, total });
}

/** A probability as the bars show it: '>99%' near one, '<1%' for a small non-zero one. */
export function fmtProb(p: number): string {
  if (p >= 0.995) return ">99%";
  if (p > 0 && p < 0.005) return "<1%";
  return `${Math.round(p * 100)}%`;
}

/** Width of a bar (percent): a tiny non-zero probability keeps a visible sliver. */
export function barWidth(p: number): number {
  return p > 0 ? Math.max(p * 100, 2) : 0;
}

/** The short tag of a class for a thumbnail or a matrix column: the number of 'ISUP 3' ('3'), a
 * name of up to four characters as it is, else the class index. The full name is always in the
 * accessible name and the tooltip. */
export function classTag(classes: string[], i: number): string {
  const name = classes[i] ?? String(i);
  const numbered = /^\S+ (\d+)$/.exec(name);
  if (numbered) return numbered[1] ?? name;
  return name.length <= 4 ? name : String(i);
}

/** The tag of a thumbnail: the label, or 'a to b' (label to prediction) when the model failed. */
export function thumbTag(c: Pick<Case, "label" | "pred">, classes: string[]): string {
  const label = classTag(classes, c.label);
  return isMisclassified(c) ? t("case.tag", { label, pred: classTag(classes, c.pred) }) : label;
}

/** Accessible name of a thumbnail button. */
export function caseName(c: Case, position: number, classes: string[]): string {
  const label = classes[c.label] ?? String(c.label);
  const pred = classes[c.pred] ?? String(c.pred);
  return t("case.name", { n: position + 1, label, pred });
}

/** Position of the first case of the panel with that label (the example of its class card), or -1. */
export function exampleOf(cases: Pick<Case, "label">[], label: number): number {
  return cases.findIndex((c) => c.label === label);
}
