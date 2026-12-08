import { describe, expect, it } from "vitest";
import { compareView } from "../test/compareFixtures";
import { diffRows, hasDiff, sameCount, settingLabel, settingValue, singleRows } from "./compareDiff";

const { diff } = compareView();

describe("compareDiff", () => {
  it("shows only the settings that differ, and the shared ones on request", () => {
    expect(diffRows(diff, "config", false).map((r) => r.key)).toEqual(["data.image_size", "training.grad_accum_steps"]);
    expect(diffRows(diff, "config", true).map((r) => r.key)).toEqual(["data.image_size", "training.grad_accum_steps", "training.lr"]);
    expect(diffRows(diff, "environment", false).map((r) => r.key)).toEqual(["git_commit"]);
  });

  it("counts the settings every run shares", () => {
    expect(sameCount(diff)).toBe(2);        // not the setting only one run recorded
    expect(singleRows(diff).map((r) => r.setting.key)).toEqual(["git_dirty"]);
  });

  it("has nothing to show when no run recorded anything", () => {
    expect(hasDiff({ ...diff, config: [], environment: [], config_same: [], environment_same: [], environment_single: [], paths: [] })).toBe(false);
    expect(hasDiff(diff)).toBe(true);
  });

  it("names the environment settings in words and leaves configuration keys as they are", () => {
    expect(settingLabel("environment", "git_dirty")).toBe("Working tree");
    expect(settingLabel("config", "training.lr")).toBe("training.lr");
  });

  it("writes an absent value as not recorded, never as a value", () => {
    expect(settingValue("config", "training.lr", null)).toBe("not recorded");
    expect(settingValue("config", "training.lr", null, true)).toBe("default");
    expect(settingValue("environment", "git_dirty", "true")).toBe("uncommitted changes");
    expect(settingValue("environment", "git_dirty", "false")).toBe("clean");
    expect(settingValue("config", "training.lr", "0.1")).toBe("0.1");
  });
});
