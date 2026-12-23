import { describe, expect, it } from "vitest";
import { en, type MessageKey } from "./en";
import { es } from "./es";
import { translate } from "./index";

/** Messages whose Spanish is the English word on purpose: names of metrics and tables (the glossary
 * of docs/web_idiomas.md keeps them), acronyms, section names that are the same in both languages
 * and the like. Anything else that is equal in both languages is a translation that was forgotten. */
export const SAME_IN_SPANISH = new Set<string>([
  "pred.set.batchOne",
  "check.col.benchmark",
  "launch.view.benchmark",
  "net.p.tokens",
  "net.w.tokens",
  "pred.r.hBenchmark",
  "live.gpu",
  "live.job",
  "bench.config",
  "cmp.diff.env.gpu",
  "cmp.diff.env.python",
  "cmp.diff.env.torch",
  "cmp.diff.env.timm",
  "cmp.diff.env.commit",
  "inside.tab.embeddings",
  "nav.runs",
  "md.row.run",
  "md.row.runs",
  "nav.predictor",
  "nav.dataset",
  "palette.group.datasets",
  "palette.dataset.hint",
  "ds.index.title",
  "ds.index.list",
  "ds.split.test",
  "ds.card.runs",
  "ds.ex.share",
  "ds.ex.extra",
  "launch.config",
  "launch.configHint",
  "launch.gpuName",
  "launch.micro",
  "launch.log.trace",
  "launch.log.monitor",
  "launch.est.total",
  "launch.job.title",
  "launch.diff.micro",
  "launch.queue.position",
  "lang.en",
  "lang.es",
  "runs.title",
  "runs.count",
  "runs.dataset",
  "runs.col.run",
  "runs.col.dataset",
  "runs.col.test",
  "runs.best.test",
  "runs.best.of",
  "runs.best.one",
  "classes.colRecall",
  "palette.group.runs",
  "run.tab.log",
  "live.batch",
  "logpage.log",
  "classes.recall",
  "details.run",
  "details.lr",
  "details.weightDecay",
  "details.dropout",
  "details.hardware",
  "precision.bf16",
  "curves.lr",
  "system.colGpu",
  "alerts.colBatch",
  "err.sampleRow",
  "err.conf.colLift",
  "err.cell.count",
  "err.col.precision",
  "err.col.recall",
  "err.col.f1",
  "err.col.auc",
  "err.col.ap",
  "err.col.accuracy",
  "err.col.f1Macro",
  "err.col.adaptiveEce",
  "err.op.roc",
  "err.sg.variable",
  "err.cal.ideal",
  "err.macro.auc",
  "err.macro.ap",
  "err.macro.f1",
  "err.micro.auc",
  "err.micro.ap",
  "err.point.ppv",
  "err.point.npv",
  "err.sg.ece",
  "cmp.dataset",
  "disk.runs",
  "disk.col.run",
  "disk.col.dataset",
  "disk.col.logs",
  "disk.col.checkpoints",
  "disk.col.total",
  "cmp.dataset.one",
  "cmp.dataset.many",
  "cmp.legend",
  "cmp.picker.runs",
  "cmp.chart.totalWh",
  "cmp.chart.run",
  "cmp.chart.speedupTip",
  "cmp.chart.speedup",
  "cmp.chart.workersTip",
  "cmp.chart.workers",
  "pred.title",
  "pred.view.benchmark",
  "pred.form.gpu",
  "pred.form.micro",
  "pred.form.dataset",
  "pred.cost.gpu",
  "pred.bm.trace",
  "pred.bm.cuda",
  "pred.bm.speedup",
  "pred.bm.hSpeedup",
  "pred.bm.hTotal",
  "pred.q.hGpu",
  "pred.q.hRuns",
  "pred.r.hRun",
  "console.batch",
  "console.lr",
  "console.runBar",
  "pred.r.hError",
  "pred.c.batchTip",
  "pred.c.hBatch",
  "pred.c.hTrace",
  "pred.c.no",
  "pred.c.errorTip",
  "xray.fwd",
  "step.fwd",
  "step.bwd",
  "xray.bwd",
  // Names of matrices, as in the papers, and sizes.
  "net.m.q",
  "net.m.k",
  "net.m.v",
  "net.m.mixed",
  "net.m.w_q",
  "net.m.w_k",
  "net.m.w_v",
  "net.m.w_fc1",
  "net.m.w_fc2",
  "net.size",
  "net.sizeHeads",
]);

const keys = Object.keys(en) as MessageKey[];
const params = (text: string) => [...text.matchAll(/\{(\w+)\}/g)].map((m) => m[1]!).sort();

describe("the messages", () => {
  it("have the same keys in both languages", () => {
    expect(Object.keys(es).sort()).toEqual([...keys].sort());
  });

  it("have a Spanish text that differs from the English one, except for the glossary words", () => {
    const forgotten = keys.filter((k) => es[k] === en[k] && !SAME_IN_SPANISH.has(k));
    expect(forgotten).toEqual([]);
  });

  it("keep the whitelist honest: every entry is still the same in both languages", () => {
    const stale = [...SAME_IN_SPANISH].filter((k) => !(k in en) || es[k as MessageKey] !== en[k as MessageKey]);
    expect(stale).toEqual([]);
  });

  it("use the same parameters in both languages", () => {
    const different = keys.filter((k) => params(en[k]).join() !== params(es[k]).join());
    expect(different).toEqual([]);
  });

  it("follow the style of the Spanish version: no emojis, arrows, middle dots or double spaces", () => {
    const bad = keys.filter((k) => /[\u{1F300}-\u{1FAFF}\u2190-\u21FF\u00B7]| {2}/u.test(es[k]));
    expect(bad).toEqual([]);
  });

  it("open questions and exclamations in Spanish", () => {
    const bad = keys.filter((k) => (/\?$/.test(es[k]) && !es[k].startsWith("¿")) || (/!$/.test(es[k]) && !es[k].startsWith("¡")));
    expect(bad).toEqual([]);
  });
});

describe("translate", () => {
  it("fills the parameters in the language asked", () => {
    expect(translate("runs.count", { n: 3 }, "en")).toBe("3 runs");
    expect(translate("cmp.picker.count", { n: 2, max: 12 }, "es")).toBe("2 de 12");
  });

  it("writes a missing or empty parameter as a dash and leaves unknown ones in place", () => {
    expect(translate("cmp.picker.count", { n: null, max: 12 }, "en")).toBe("- of 12");
    expect(translate("cmp.picker.count", { n: 1 }, "en")).toBe("1 of {max}");
  });
});
