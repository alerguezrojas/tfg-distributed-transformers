import { describe, expect, it } from "vitest";
import { duelView } from "../test/cloudFixtures";
import { FIRST, paintDuel, rarely, readDuel } from "./duel";

describe("two networks on the same images", () => {
  it("counts who answers each one well", () => {
    const d = readDuel(duelView());
    expect(d.count).toEqual([1, 1, 1, 1]);
    expect([...d.lead].map((v) => +v.toFixed(2))).toEqual([0, 0.75, -0.5, 0.25]);
  });

  it("gives each image the colour of who answers it, and one kind stands out", () => {
    const all = paintDuel([0, 1, 2, 3], ["#000000", "#ff0000", "#0000ff", "#ffffff"], null);
    expect([...all.colours]).toEqual([0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 1]);
    expect([...all.lit]).toEqual([1, 1, 1, 1]);
    expect([...paintDuel([0, 1, 2, 1], ["#000000", "#ff0000", "#0000ff", "#ffffff"], FIRST).lit]).toEqual([0, 1, 0, 1]);
  });

  it("never says that something is impossible", () => {
    expect([0.00001, 0.012, 0.148, 1].map(rarely)).toEqual(["<\u00a01\u00a0%", "1\u00a0%", "15\u00a0%", "100\u00a0%"]);
  });
});
