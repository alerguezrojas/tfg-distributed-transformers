import { afterEach, describe, expect, it } from "vitest";
import { setCurrentLang } from "../i18n";
import { absent, exploreModels, network } from "../test/exploreFixtures";
import { launchOptions } from "../test/launchFixtures";
import { themeFor } from "./charts";
import { below, fmtBytes, licenseName, mapOption, mapTable, pollMs, progressOf, trainModelHref } from "./explore";
import { fmtDay } from "./format";
import { parseStart, startForm } from "./launch";
import { datasetName, modelName } from "./names";

afterEach(() => setCurrentLang("en"));

describe("explore", () => {
  it("writes sizes, dates and licenses as people do", () => {
    expect([fmtBytes(4_170_669), fmtBytes(35_461_855), fmtBytes(1_200_000_000), fmtBytes(5_300), fmtBytes(0)]).toEqual(["4.2 MB", "35 MB", "1.2 GB", "5 kB", "0 MB"]);
    expect(fmtDay("2026-12-01")).toBe("1 Dec 2026");
    expect([licenseName("apache-2.0"), licenseName("fastvit-license")]).toEqual(["Apache 2.0", "fastvit-license"]);
  });

  it("asks again only while something is on its way", () => {
    expect(pollMs([absent()])).toBe(false);
    expect(pollMs([absent(), { ...absent(), state: "running" }])).toBe(1500);
    expect(progressOf({ ...absent(100), done: 25 })).toBe(0.25);
    expect(progressOf({ ...absent(0), done: 5 })).toBe(0);
  });

  it("draws the recommended apart and leaves out, saying it, what would squash the map", () => {
    const e = exploreModels();
    const series = mapOption(e, themeFor(false)).series as { data: { name: string }[] }[];
    expect(series.map((s) => s.data.map((d) => d.name))).toEqual([["resnet18.a1_in1k"], ["edgenext_small.usi_in1k"], [e.reference.name]]);
    expect(below(e)).toBe(1);
    expect(mapTable(e).rows).toHaveLength(4);
  });

  it("names the networks and the datasets as their papers do", () => {
    const names = { "coatnet_2_rw_224.sw_in12k_ft_in1k": "CoAtNet-2 RW", "repvit_m2_3.dist_450e_in1k": "RepViT-M2.3", "fastvit_sa24.apple_dist_in1k": "FastViT-SA24", "tiny_vit_5m_224.dist_in22k_ft_in1k": "TinyViT-5M", "vit_small_patch14_dinov2.lvd142m": "ViT-S/14 DINOv2", "vit_base_patch16_224": "ViT-B/16", nobody_x1: "nobody_x1" };
    for (const [id, name] of Object.entries(names)) expect(modelName(id)).toBe(name);
    expect([datasetName("medmnist_organa"), datasetName("medmnist_oct"), datasetName("medmnist_blood")]).toEqual(["OrganAMNIST", "OCTMNIST", "BloodMNIST"]);
  });
});

describe("Launch from Explore", () => {
  const options = launchOptions();
  const last = options.configs.at(-1)!;

  it("starts on the network, built for the images of the config when it needs it", () => {
    const search = (href: string) => new URLSearchParams(href.split("?")[1]);
    const plain = startForm(options, parseStart(search(trainModelHref(network()))));
    expect([plain.model, plain.overrides]).toEqual(["edgenext_small.usi_in1k", {}]);
    const resized = startForm(options, parseStart(search(trainModelHref(network({ resize_to: 224 })))));
    expect(resized.overrides["model.img_size"]).toBe(String(options.configs[0]!.img_size ?? 224));
  });

  it("starts on the config asked for and ignores one this machine does not offer", () => {
    expect(startForm(options, { config: last.path, model: null, resize: false }).config).toBe(last.path);
    expect(startForm(options, { config: "configs/../x.yaml", model: null, resize: false }).config).toBe(options.configs[0]!.path);
    expect(parseStart(new URLSearchParams("from=run:1"))).toBeNull();
  });
});
