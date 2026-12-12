import { Info } from "lucide-react";
import { useMemo } from "react";
import { Link } from "react-router-dom";
import { useT } from "../../i18n";
import type { DatasetView } from "../../lib/api";
import { themeFor } from "../../lib/charts";
import { chartHeight, distributionOption, distributionRows, pickSplit, splitLabel } from "../../lib/datasets";
import { fmtInt } from "../../lib/format";
import { useTheme } from "../../lib/theme";
import { ChartCard } from "../ChartCard";
import { KpiStrip, type Kpi } from "../overview/KpiStrip";
import { Block } from "../predictor/common";
import { Panel, Segmented, StatePill, type Tone } from "../ui/primitives";

const TAG_TONE: Record<string, Tone> = { metadata: "ok", run: "info", reference: "warn", none: "neutral" };

/** The class distribution with its provenance first: where the figures come from is said before the
 * chart and in a box of its own, never as a footnote. */
export function Distribution({ view, split, onSplit }: { view: DatasetView; split: string | null; onSplit: (s: string) => void }) {
  const t = useT();
  const { dark } = useTheme();
  const theme = themeFor(dark);
  const d = view.distribution;
  const s = pickSplit(d, split);
  const ordered = view.ordinal;
  const option = useMemo(() => (s ? distributionOption(d, s, ordered, theme) : null), [d, s, ordered, theme]);
  const table = useMemo(() => (s ? distributionRows(d, s, ordered) : null), [d, s, ordered]);

  return (
    <Block id="distribution" title={t("ds.dist.title")} note={t("ds.dist.lead")}>
      <Panel className="flex flex-col gap-2 p-5 sm:px-6" role="note" aria-label={t("ds.dist.sourceTitle")}>
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
          <Info aria-hidden size={18} strokeWidth={1.6} className="shrink-0 text-accent" />
          <h3 className="m-0 text-base font-semibold">{t("ds.dist.sourceTitle")}</h3>
          <StatePill tone={TAG_TONE[d.source] ?? "neutral"}>{t(`ds.dist.tag.${d.source}` as "ds.dist.tag.none")}</StatePill>
          {d.run_id && (
            <Link to={`/runs/${encodeURIComponent(d.run_id)}`} className="text-ui">
              {t("ds.dist.openRun")}
            </Link>
          )}
        </div>
        <p className="m-0 max-w-3xl text-ui text-ink-2">{d.source_text}</p>
      </Panel>

      {s && option && table ? (
        <div className="flex flex-col gap-4">
          {d.splits.length > 1 && (
            <Segmented
              label={t("ds.dist.split")}
              options={d.splits.map((x) => ({ value: x.split, label: splitLabel(x.split) }))}
              value={s.split}
              onChange={onSplit}
              className="self-start"
            />
          )}
          <KpiStrip label={t("ds.dist.kpi")} items={reading(s, t)} />
          <ChartCard
            title={t("ds.dist.chart", { split: splitLabel(s.split).toLowerCase() })}
            note={s.reading}
            option={option}
            label={t("ds.dist.chartLabel", { split: splitLabel(s.split).toLowerCase() })}
            table={table}
            height={chartHeight(d.classes.length)}
          />
        </div>
      ) : null}
    </Block>
  );
}

type T = ReturnType<typeof useT>;

/** The figures that say how the classes are balanced. */
function reading(s: NonNullable<ReturnType<typeof pickSplit>>, t: T): Kpi[] {
  const items: Kpi[] = [
    {
      label: t("ds.dist.samples"),
      value: s.n == null ? "-" : fmtInt(s.n),
      note: s.n == null ? t("ds.dist.unknownN") : hospitals(s.providers ?? {}),
    },
    {
      label: t("ds.dist.ratio"),
      value: s.ratio == null ? "-" : `${fmtInt(s.ratio, 1)}x`,
      note: s.ratio == null ? t("ds.dist.noRatio") : t("ds.dist.ratioNote", { big: s.largest, small: s.smallest }),
    },
  ];
  if (s.labels_per_sample != null) {
    items.push({ label: t("ds.dist.labels"), value: fmtInt(s.labels_per_sample, 1), note: t("ds.dist.labelsNote") });
  }
  return items;
}

/** "Karolinska 3,821, Radboud 3,612": the hospitals of a split, largest first. */
function hospitals(p: Record<string, number>): string | undefined {
  const names: Record<string, string> = { karolinska: "Karolinska", radboud: "Radboud" };
  const parts = Object.entries(p)
    .sort((a, b) => b[1] - a[1])
    .map(([k, n]) => `${names[k] ?? k} ${fmtInt(n)}`);
  return parts.length ? parts.join(", ") : undefined;
}

