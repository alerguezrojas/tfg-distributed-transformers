import { describe, expect, it } from "vitest";
import type { EpochMap, ReplaySamples, RunDetail } from "./api";
import {
  olderEpoch,
  ReplayClock, blend, byChanges, changesOf, countsAt, epochMs, epochSentence, fmtTrained, fullestCell, limits, linePath,
  packing, profileOf, slotsByEpoch, storedIndex, travel, turnsAt,
} from "./replay";

// Five samples of two classes over three epochs; sample 1 changes its answer twice.
const labels = [0, 0, 0, 1, 1];
const preds = [
  [0, 1, 0, 1, 0],
  [0, 0, 0, 1, 1],
  [0, 1, 0, 1, 1],
];
const samples: ReplaySamples = {
  available: true, classes: ["a", "b"], ordinal: false, epochs: [1, 2, 4], labels, preds,
  true_prob: preds.map((p) => p.map((c, i) => (c === labels[i] ? 90 : 10))), panel: [1, 3],
};

describe("clock", () => {
  it("plays to the last epoch and stops there", () => {
    const c = new ReplayClock(3);
    let heard = 0;
    c.subscribe(() => heard++);
    c.play();
    c.tick(epochMs(3) * 0.5);
    expect([c.pos, c.index, c.playing]).toEqual([0.5, 0, true]);
    c.tick(epochMs(3) * 5);
    expect([c.pos, c.index, c.playing]).toEqual([2, 2, false]);
    expect(heard).toBe(3);
  });

  it("starts again from the first epoch when it is at the last", () => {
    const c = new ReplayClock(3);
    c.seek(99);
    expect(c.index).toBe(2);
    c.play();
    expect([c.index, c.playing]).toEqual([0, true]);
  });

  it("rests on an epoch when paused, and does not move while paused", () => {
    const c = new ReplayClock(4);
    c.play();
    c.tick(epochMs(4) * 1.6);
    c.pause();
    c.tick(1000);
    expect(c.pos).toBe(2);
  });

  it("draws only whole epochs with reduced motion", () => {
    const c = new ReplayClock(3, false);
    c.play();
    c.tick(epochMs(3) * 0.9);
    expect(c.pos).toBe(0);
  });

  it("takes the speed and does nothing with a single epoch", () => {
    const c = new ReplayClock(5);
    c.setSpeed(2);
    c.play();
    c.tick(epochMs(5) * 0.5);
    expect(c.pos).toBe(1);
    const one = new ReplayClock(1);
    one.play();
    expect(one.playing).toBe(false);
  });

  it("keeps its place when a run in progress gains an epoch", () => {
    const c = new ReplayClock(3);
    c.seek(2);
    c.resize(4);
    expect([c.index, c.atEnd]).toEqual([2, false]);
  });

  it("lasts about the same for any number of epochs, within limits", () => {
    expect(epochMs(2)).toBe(1800);
    expect(epochMs(25)).toBe(1000);
    expect(epochMs(500)).toBe(350);
  });
});

describe("samples", () => {
  it("uses the last stored epoch up to the current one", () => {
    expect([0, 1, 3, 4, 9].map((e) => storedIndex(samples.epochs, e))).toEqual([-1, 0, 1, 2, 2]);
  });

  it("moves only the samples whose answer changed, when there is room", () => {
    const s = slotsByEpoch(preds, labels, 2);
    expect(s[0]).toEqual([0, 0, 1, 0, 0]);
    // Sample 1 arrives to the cell of 0 and 2, which keep their places.
    expect(s[1]).toEqual([0, 2, 1, 0, 1]);
  });

  it("never puts two samples in the same place, nor leaves gaps", () => {
    let seed = 7;
    const rnd = (n: number) => (seed = (seed * 16807) % 2147483647) % n;
    const truth = Array.from({ length: 200 }, () => rnd(4));
    const runs = Array.from({ length: 12 }, () => truth.map(() => rnd(4)));
    slotsByEpoch(runs, truth, 4).forEach((slots, e) => {
      const cells = new Map<string, number[]>();
      slots.forEach((v, i) => {
        const k = `${truth[i]}-${runs[e]![i]}`;
        cells.set(k, [...(cells.get(k) ?? []), v]);
      });
      for (const v of cells.values()) expect(v.sort((a, b) => a - b)).toEqual(v.map((_, i) => i));
    });
  });

  it("counts cells, turns and changes", () => {
    expect(countsAt(samples, 0)).toEqual([[2, 1], [1, 1]]);
    expect(countsAt(samples, -1)).toEqual([[0, 0], [0, 0]]);
    expect(fullestCell(preds, labels, 2)).toBe(3);
    expect(turnsAt(samples, 1)).toEqual({ right: 2, wrong: 0, correct: 5, total: 5 });
    expect(turnsAt(samples, 2)).toEqual({ right: 0, wrong: 1, correct: 4, total: 5 });
    expect(turnsAt(samples, 0)).toEqual({ right: 0, wrong: 0, correct: 3, total: 5 });
    expect(changesOf(preds, 1)).toBe(2);
    expect(byChanges(preds)).toEqual([1, 4, 0, 2, 3]);
    expect(byChanges(preds, [3, 1])).toEqual([1, 3]);
  });

  it("packs the marks inside the cell", () => {
    const { pitch, cols } = packing(120, 110, 52);
    expect(cols * Math.floor(52 / pitch)).toBeGreaterThanOrEqual(120);
    expect(packing(1, 100, 50).pitch).toBe(9);
    expect(packing(10, 0, 0)).toEqual({ pitch: 1, cols: 1 });
  });

  it("waits before travelling and arrives on time", () => {
    expect([travel(0), travel(0.35), travel(1)]).toEqual([0, 0, 1]);
  });
});

describe("sentence of the epoch", () => {
  const curve = (epoch: number, val_metric: number | null) => ({ epoch, val_metric, train_loss: 1, val_loss: 1 });
  const d = { metric_name: "QWK", curves: [curve(1, 0.6), curve(2, 0.7), curve(3, 0.65), curve(4, 0.65)] } as unknown as RunDetail;

  it("tells the first epoch, a new best and a step back", () => {
    expect(epochSentence(d, 0, samples)).toBe("QWK starts at 0.600. The model gets 3 of the 5 monitored samples right.");
    expect(epochSentence(d, 1, samples)).toContain("QWK rises to 0.700, the best so far (+0.100). Since epoch 1, 2 samples came right and 0 went wrong");
    expect(epochSentence(d, 2, samples)).toBe("QWK is 0.650, below the best so far (0.700).");
  });

  it("calls a tie what three decimals do not tell apart", () => {
    const tie = { ...d, curves: [curve(1, 0.5), curve(2, 0.5), curve(3, 0.5003)] } as unknown as RunDetail;
    expect(epochSentence(tie, 1, undefined)).toBe("QWK is 0.500, level with the best so far.");
    expect(epochSentence(tie, 2, undefined)).toBe("QWK is 0.500, level with the best so far.");
  });

  it("says which stored epoch is on show when the monitor skipped the current one", () => {
    expect([olderEpoch([2, 4], 3), olderEpoch([2, 4], 4), olderEpoch([2, 4], 1), olderEpoch([], undefined)]).toEqual([2, null, null, null]);
  });

  it("does without samples and without a metric", () => {
    expect(epochSentence(d, 1, undefined)).toBe("QWK rises to 0.700, the best so far (+0.100).");
    expect(epochSentence({ ...d, curves: [curve(1, null)] } as unknown as RunDetail, 0, undefined)).toBe("");
    expect(epochSentence(d, 9, samples)).toBe("");
  });

  it("writes the time trained", () => {
    expect([fmtTrained(null), fmtTrained(48), fmtTrained(2460), fmtTrained(3900)]).toEqual([null, "48 s", "41 min", "1 h 5 min"]);
    expect(fmtTrained(3599)).toBe("1 h 0 min");
  });
});

describe("drawing", () => {
  it("breaks the line at a missing value", () => {
    expect(linePath([0, 1, null, 1], [0, 1], 300, 100)).toBe("M0.00,100.00L100.00,0.00M300.00,0.00");
  });

  it("gives limits with air, also for a flat series", () => {
    expect(limits([[null]])).toBeNull();
    const [lo, hi] = limits([[2, 2]])!;
    expect(lo).toBeLessThan(2);
    expect(hi).toBeGreaterThan(2);
  });

  const map = { layers: ["patch_embed", "blocks.0", "blocks.1"], epochs: [1, 2], values: [[9, 9], [10, 100], [1, 0]], log: true } as unknown as EpochMap;

  it("keeps the blocks of a transformer, counted from one, in log scale", () => {
    const p = profileOf(map)!;
    expect(p.names).toEqual(["1", "2"]);
    expect(p.rows).toEqual([[1, 0], [2, null]]);
    expect(p.raw).toEqual([[10, 1], [100, 0]]);
  });

  it("keeps every layer of a network without blocks", () => {
    expect(profileOf({ ...map, layers: ["stem", "layer1.0", "layer1.1"], log: false })!.names).toEqual(["stem", "layer1.0", "layer1.1"]);
    expect(profileOf({ ...map, layers: ["stem"], values: [[1, 2]] })).toBeNull();
  });

  it("blends two profiles", () => {
    expect(blend([0, null, 2], [10, 4, null], 0.5)).toEqual([5, 4, 2]);
    expect(blend([1], undefined, 0.5)).toEqual([1]);
  });
});
