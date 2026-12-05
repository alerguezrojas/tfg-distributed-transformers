import { describe, expect, it } from "vitest";
import {
  barWidth,
  caseName,
  caseVerdict,
  classTag,
  countLine,
  exampleOf,
  fmtProb,
  initialCase,
  misclassifiedCount,
  thumbTag,
} from "./cases";
import type { Case } from "./api";

const c = (label: number, pred: number, probs: number[]): Case => ({
  index: 0,
  label,
  pred,
  probs,
  has_cam: true,
});

describe("initialCase", () => {
  it("opens the failed case with the lowest top probability", () => {
    const cases = [
      c(1, 1, [0, 1, 0]),
      c(0, 1, [0.1, 0.9, 0]), // wrong, sure
      c(2, 1, [0, 0.55, 0.45]), // wrong, doubtful
      c(2, 0, [0.7, 0.1, 0.2]), // wrong, less sure than the first one, more than the doubtful one
    ];
    expect(initialCase(cases)).toBe(2);
  });
  it("opens the first case when the model got all of them right", () => {
    expect(initialCase([c(0, 0, [1, 0]), c(1, 1, [0, 1])])).toBe(0);
  });
  it("copes with an empty panel", () => {
    expect(initialCase([])).toBe(0);
  });
});

describe("caseVerdict", () => {
  it("says it matches", () => expect(caseVerdict(c(2, 2, []), true)).toBe("Matches the label"));
  it("counts the grades off, in either direction", () => {
    expect(caseVerdict(c(2, 3, []), true)).toBe("One grade off");
    expect(caseVerdict(c(4, 1, []), true)).toBe("3 grades off");
  });
  it("only says misclassified without ordered classes", () => {
    expect(caseVerdict(c(2, 3, []), false)).toBe("Misclassified");
    expect(caseVerdict(c(2, 2, []), false)).toBe("Matches the label");
  });
});

describe("counts", () => {
  it("counts the wrong cases and words the line by task", () => {
    expect(misclassifiedCount([c(0, 0, []), c(0, 1, []), c(2, 1, [])])).toBe(2);
    expect(countLine(5, 16, true)).toBe("5 of 16 misgraded");
    expect(countLine(5, 16, false)).toBe("5 of 16 misclassified");
  });
});

describe("probabilities", () => {
  it("writes >99% and <1% at the extremes, whole percents otherwise", () => {
    expect(fmtProb(1)).toBe(">99%");
    expect(fmtProb(0.995)).toBe(">99%");
    expect(fmtProb(0.994)).toBe("99%");
    expect(fmtProb(0.0000011)).toBe("<1%");
    expect(fmtProb(0)).toBe("0%");
    expect(fmtProb(0.839)).toBe("84%");
  });
  it("keeps a sliver for a tiny probability and nothing for zero", () => {
    expect(barWidth(0)).toBe(0);
    expect(barWidth(0.001)).toBe(2);
    expect(barWidth(0.5)).toBe(50);
  });
});

describe("tags", () => {
  const isup = ["ISUP 0", "ISUP 1", "ISUP 2", "ISUP 3"];
  it("uses the number of a numbered class, short names as they are, else the index", () => {
    expect(classTag(isup, 3)).toBe("3");
    expect(classTag(["nv", "mel"], 1)).toBe("mel");
    expect(classTag(["basal cell carcinoma", "melanoma"], 1)).toBe("1");
  });
  it("writes 'a to b' when the model failed", () => {
    expect(thumbTag(c(3, 3, []), isup)).toBe("3");
    expect(thumbTag(c(3, 1, []), isup)).toBe("3 to 1");
  });
  it("names the button with the full class names", () => {
    expect(caseName(c(3, 1, []), 0, isup)).toBe("Case 1: label ISUP 3, model ISUP 1");
  });
});

describe("exampleOf", () => {
  it("is the first case of the label, or -1 when the panel has none", () => {
    const cases = [{ label: 2 }, { label: 0 }, { label: 2 }];
    expect(exampleOf(cases, 2)).toBe(0);
    expect(exampleOf(cases, 0)).toBe(1);
    expect(exampleOf(cases, 5)).toBe(-1);
  });
});
