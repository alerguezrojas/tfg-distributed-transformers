// "What changed" of the Compare page: how the server's settings are put in words. A run that did not
// record a setting is shown as absent, never as a value.
import type { CompareView } from "./api";
import { t } from "../i18n";

type Diff = CompareView["diff"];
export type Setting = Diff["config"][number];

export type Group = "config" | "environment";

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

/** The text of one cell: 'not recorded' for a run without the value, words for the git state. */
export function settingValue(group: Group, key: string, value: string | null): string {
  if (value === null) return t("cmp.diff.absent");
  if (group === "environment" && key === "git_dirty") return t(value === "true" ? "cmp.diff.dirty.yes" : "cmp.diff.dirty.no");
  return value;
}

/** What the section shows: the settings that differ and, on request, the ones that do not. */
export function diffRows(diff: Diff, group: Group, showSame: boolean): Setting[] {
  const changed = group === "config" ? diff.config : diff.environment;
  const same = group === "config" ? diff.config_same : diff.environment_same;
  return showSame ? [...changed, ...same] : changed;
}

/** How many settings every run shares, in both groups. */
export function sameCount(diff: Diff): number {
  return diff.config_same.length + diff.environment_same.length;
}

/** Whether there is anything to say at all (runs without manifest or log line record nothing). */
export function hasDiff(diff: Diff): boolean {
  return diff.config.length + diff.environment.length + sameCount(diff) > 0;
}
