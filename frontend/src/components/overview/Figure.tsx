import { useT } from "../../i18n";
import type { Kpi } from "./KpiStrip";

/** The figure of a card: large, with the epoch it is of and where it started. */
export function Figure({ of: k, more }: { of: Kpi; more?: string }) {
  const t = useT();
  return (
    <p className="m-0 flex flex-wrap items-baseline gap-x-3">
      <span className="tnum text-3xl font-semibold tracking-[-0.022em]">{k.value}</span>
      <span className="text-ui text-ink-2">
        {k.from ? t("learn.from", { epoch: k.from.at, from: k.from.epoch, first: k.from.value }) : k.note}
        {more}
      </span>
    </p>
  );
}
