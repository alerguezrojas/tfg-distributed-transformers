import { describe, expect, it, vi } from "vitest";
import { fuzzyScore, isPaletteKey, moveIndex, search, type PaletteItem } from "./palette";

const item = (id: string, group: PaletteItem["group"], label: string, extra: Partial<PaletteItem> = {}): PaletteItem => ({
  id,
  group,
  label,
  perform: vi.fn(),
  ...extra,
});

describe("fuzzyScore", () => {
  it("matches everything with an empty query", () => {
    expect(fuzzyScore("  ", "anything")).toBe(0);
  });
  it("ignores case and accents", () => {
    expect(fuzzyScore("ENTRENAMIENTO", "Entrenamiento")).not.toBeNull();
    expect(fuzzyScore("epoca", "Época 3")).not.toBeNull();
  });
  it("needs every word, in any order", () => {
    expect(fuzzyScore("panda vit", "ViT-B/16 on PANDA")).not.toBeNull();
    expect(fuzzyScore("panda swin", "ViT-B/16 on PANDA")).toBeNull();
  });
  it("accepts letters that are in order but apart, and ranks tighter matches higher", () => {
    expect(fuzzyScore("vtb", "ViT-B/16")).not.toBeNull();
    expect(fuzzyScore("bvt", "ViT-B/16")).toBeNull();
    expect(fuzzyScore("17", "1 xx 7")).toBeNull(); // two letters must be found whole
    expect(fuzzyScore("oct", "o....... c....... t")).toBeNull(); // and not spread far apart
    expect(fuzzyScore("cmp", "Compare")!).toBeGreaterThan(fuzzyScore("cmp", "Cxxmxxp")!);
  });
  it("ranks a substring over a scattered match, and a word start over the middle", () => {
    expect(fuzzyScore("log", "Log")!).toBeGreaterThan(fuzzyScore("log", "Catalogo")!);
    expect(fuzzyScore("run", "Runs")!).toBeGreaterThan(fuzzyScore("run", "Predictor with runs")!);
  });
});

describe("search", () => {
  const items = [
    item("p1", "pages", "Runs"),
    item("p2", "pages", "Compare"),
    item("a1", "actions", "Theme: Dark"),
    item("t1", "run", "Log"),
    ...Array.from({ length: 12 }, (_, i) => item(`r${i}`, "runs", `ViT-B/16 on PANDA ${i}`, { hint: `29 Nov, ${i}`, keywords: `id${i}` })),
  ];
  it("lists the groups in a fixed order: this run, pages, actions, runs", () => {
    expect(search(items, "", { emptyRuns: 2 }).map((i) => i.id)).toEqual(["t1", "p1", "p2", "a1", "r0", "r1"]);
  });
  it("caps each group and matches the hint and the keywords", () => {
    expect(search(items, "panda").length).toBe(8);
    expect(search(items, "id7").map((i) => i.id)).toEqual(["r7"]);
    expect(search(items, "29 nov").length).toBe(8);
  });
  it("keeps the order of the list among equal scores (newest run first)", () => {
    expect(search(items, "vit").map((i) => i.id).slice(0, 3)).toEqual(["r0", "r1", "r2"]);
  });
  it("is empty when nothing matches", () => {
    expect(search(items, "zzzz")).toEqual([]);
  });
});

describe("moveIndex", () => {
  it("wraps at both ends", () => {
    expect(moveIndex(0, -1, 4)).toBe(3);
    expect(moveIndex(3, 1, 4)).toBe(0);
    expect(moveIndex(1, 1, 4)).toBe(2);
    expect(moveIndex(0, 1, 0)).toBe(0);
  });
});

describe("isPaletteKey", () => {
  const key = (over: Partial<Parameters<typeof isPaletteKey>[0]>) => ({ key: "k", ctrlKey: false, metaKey: false, altKey: false, shiftKey: false, ...over });
  it("is Ctrl+K or Cmd+K, in either case", () => {
    expect(isPaletteKey(key({ ctrlKey: true }))).toBe(true);
    expect(isPaletteKey(key({ metaKey: true, key: "K" }))).toBe(true);
  });
  it("is not K alone, nor with Alt or Shift, nor another letter", () => {
    expect(isPaletteKey(key({}))).toBe(false);
    expect(isPaletteKey(key({ ctrlKey: true, altKey: true }))).toBe(false);
    expect(isPaletteKey(key({ ctrlKey: true, shiftKey: true }))).toBe(false);
    expect(isPaletteKey(key({ ctrlKey: true, key: "j" }))).toBe(false);
  });
});

describe("datasets in the palette", () => {
  const items = [
    item("p1", "pages", "Dataset"),
    item("d1", "datasets", "PANDA", { keywords: "panda dataset multiclass" }),
    item("d2", "datasets", "ChestMNIST", { keywords: "medmnist_chest dataset" }),
    item("r1", "runs", "ViT-B/16 on PANDA"),
  ];
  it("stay out of the list without a query, the Dataset page does not", () => {
    expect(search(items, "").map((i) => i.id)).toEqual(["p1", "r1"]);
  });
  it("come between the pages and the runs when asked for, by name or by id", () => {
    expect(search(items, "panda").map((i) => i.id)).toEqual(["d1", "r1"]);
    expect(search(items, "medmnist_chest").map((i) => i.id)).toEqual(["d2"]);
  });
});
