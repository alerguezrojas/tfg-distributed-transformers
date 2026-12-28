import { describe, expect, it } from "vitest";
import { duelView } from "../test/cloudFixtures";
import { FIRST, paintDuel, rarely, readDuel, share, together } from "./duel";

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

  it.each([
    [0.7856, 0.8076, 0.03, "duel.jointYes", "+2.2"], [0.79, 0.8, 0.32, "duel.jointMaybe", "+1"], [0.7, 0.7002, 0.01, "duel.jointSame", "0"],
    [0.6, 0.59, 0.17, "duel.jointNo", "-1"], [0.2013, 0.1687, 0.0001, "duel.jointWorse", "-3.3"],
  ])("says what comes of putting the two together: %s and %s", (best, joint, joint_chance, say, points) => {
    const sides = duelView().sides!.map((s, i) => ({ ...s, right: i ? best : best - 0.05 }));
    expect(together({ sides, joint, joint_chance })).toEqual({ say, points });
  });

  it("tells differences of less than a point", () => {
    expect([0.7807, 0.7856, 0.8].map(share)).toEqual(["78.1\u00a0%", "78.6\u00a0%", "80\u00a0%"]);
  });

  it("never says that something is impossible", () => {
    expect([0.00001, 0.012, 0.148, 1].map(rarely)).toEqual(["<\u00a01\u00a0%", "1\u00a0%", "15\u00a0%", "100\u00a0%"]);
  });
});
