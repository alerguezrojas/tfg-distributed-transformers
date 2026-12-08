// "What changed" of the Compare page: how the server's settings are put in words. A run without a
// value shows why: it did not use the setting (default) or did not record it (not recorded).
import type { CompareView } from "./api";
import { t } from "../i18n";

type Diff = CompareView["diff"];
export type Setting = Diff["config"][number];

/** The tables of the section; `single` lists what only one run recorded. */
export type Group = "config" | "environment";

/** A setting with the group its name is written for (environment keys are put in words). */
export interface Row {
  group: Group;
  setting: Setting;
}

const ENV_LABELS = {
  gpu: "cmp.diff.env.gpu",
  n_gpus: "cmp.diff.env.nGpus",
  python: "cmp.diff.env.python",
  torch: "cmp.diff.env.torch",
  timm: "cmp.diff.env.timm",
  git_commit: "cmp.diff.env.commit",
  git_dirty: "cmp.diff.env.dirty",
} as const;

/** The name of a setting: the environment ones in words, the configuration ones as `a.b.c` keys. */
export function settingLabel(group: Group, key: string): string {
  return group === "environment" && key in ENV_LABELS ? t(ENV_LABELS[key as keyof typeof ENV_LABELS]) : key;
}

/** The text of one cell. `unset`: the run's configuration is complete and lacks the key. */
export function settingValue(group: Group, key: string, value: string | null, unset = false): string {
  if (value === null) return t(unset ? "cmp.diff.unset" : "cmp.diff.absent");
  if (group === "environment" && key === "git_dirty") return t(value === "true" ? "cmp.diff.dirty.yes" : "cmp.diff.dirty.no");
  return value;
}

const tag = (group: Group, settings: Setting[]): Row[] => settings.map((setting) => ({ group, setting }));

/** The settings that differ and, on request, the ones every run that recorded them shares. */
export function diffRows(diff: Diff, group: Group, showSame: boolean): Setting[] {
  const changed = group === "config" ? diff.config : diff.environment;
  const same = group === "config" ? diff.config_same : diff.environment_same;
  return showSame ? [...changed, ...same] : changed;
}

/** The settings only one run recorded: neither a difference nor shared. */
export function singleRows(diff: Diff): Row[] {
  return [...tag("config", diff.config_single), ...tag("environment", diff.environment_single)];
}

/** How many settings are the same in two or more runs, in both groups. */
export function sameCount(diff: Diff): number {
  return diff.config_same.length + diff.environment_same.length;
}

/** Whether there is anything to say at all (runs without manifest or log line record nothing). */
export function hasDiff(diff: Diff): boolean {
  return diff.config.length + diff.environment.length + sameCount(diff) + singleRows(diff).length + diff.paths.length > 0;
}
