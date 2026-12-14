import { useMemo, useState } from "react";
import { useT } from "../../i18n";
import { themeFor } from "../../lib/charts";
import { confidenceHistogram, evolutionOption, reliabilityOption } from "../../lib/errorCharts";
import { calibrationClassTable, calibrationTable, evolutionTable, f2, f4, withSign2 } from "../../lib/errors";
import { errorsApi, type CalibrationResult, type DataChoice } from "../../lib/errorsApi";
import { fmtInt } from "../../lib/format";
import { useTheme } from "../../lib/theme";
import { ChartCard } from "../ChartCard";
import { HowToRead } from "../inside/common";
import { KpiStrip } from "../overview/KpiStrip";
import { LevelList, Panel, type Tone } from "../ui/primitives";
import { DataSwitch, NumberSlider, Result, ScopeNote, useErrorQuery } from "./common";
import { useErrors } from "./context";
import { TableDetails } from "./TableDetails";

const LEVEL: Record<string, Tone> = { over: "warn", under: "warn", ok: "ok", none: "info" };

/** Calibration: does a confidence of 0.9 mean it is right nine times in ten? */
export function CalibrationView() {
  const { id, scope } = useErrors();
  const t = useT();
  const data: DataChoice = scope.data ?? "full";
  const [bins, setBins] = useState(15);
  const sc = { ...scope, data };
  const q = useErrorQuery(["calibration", sc.source, sc.epoch, data, bins], () => errorsApi.calibration(id, sc, bins));
  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
        <DataSwitch value={data} />
        <NumberSlider label={t("err.cal.bins")} min={5} max={30} step={1} value={bins} onCommit={setBins} format={(v) => String(v)} />
      </div>
      <Result q={q} what={t("err.what.calibration")}>
        {(r) => <Body r={r} />}
      </Result>
    </div>
  );
}

function Body({ r }: { r: CalibrationResult }) {
  const { scope } = useErrors();
  const t = useT();
  const { dark } = useTheme();
  const theme = themeFor(dark);
  const reliability = useMemo(() => reliabilityOption(r, theme), [r, theme]);
  const histogram = useMemo(() => confidenceHistogram(r, theme), [r, theme]);
  const ece = useMemo(() => (r.evolution ? evolutionOption(r.evolution, ["ECE", "MCE", "Brier"], theme, scope.epoch) : null), [r.evolution, theme, scope.epoch]);
  const slope = useMemo(
    () => (r.evolution ? evolutionOption(r.evolution, ["Slope"], theme, scope.epoch, { hline: { value: 1, label: t("err.cal.ideal") } }) : null),
    [r.evolution, theme, scope.epoch, t],
  );
  return (
    <>
      <ScopeNote>
        {r.note} {r.basis}
      </ScopeNote>
      <KpiStrip
        label={t("err.cal.figures")}
        items={[
          { label: "ECE", value: f4(r.ece), note: t("err.cal.eceNote") },
          { label: "MCE", value: f4(r.mce), note: t("err.cal.mceNote") },
          { label: "Brier", value: f4(r.brier), note: t("err.cal.brierNote") },
          { label: t("err.cal.slope"), value: f2(r.slope), note: t("err.cal.slopeNote") },
        ]}
      />
      <KpiStrip
        label={t("err.cal.more")}
        items={[
          { label: t("err.col.intercept"), value: withSign2(r.intercept), note: t("err.cal.interceptNote") },
          { label: t("err.col.adaptiveEce"), value: f4(r.adaptive_ece), note: t("err.cal.adaptiveNote") },
          { label: "Class-wise ECE", value: f4(r.classwise_ece), note: t("err.cal.classwiseNote") },
        ]}
      />
      <LevelList items={[{ level: LEVEL[r.level] ?? "info", text: r.reading }]} />
      <div className="grid grid-cols-[minmax(0,1fr)] gap-4 lg:grid-cols-2">
        <ChartCard
          title={t("err.cal.reliability")}
          note={t("err.cal.reliabilityNote")}
          option={reliability}
          label={t("err.cal.reliabilityLabel")}
          height={340}
          table={calibrationTable(r)}
        />
        <ChartCard title={t("err.cal.histogram")} note={t("err.cal.histogramNote")} option={histogram} label={t("err.cal.histogramLabel")} height={340} table={calibrationTable(r)} />
      </div>
      <HowToRead>
        {t("err.cal.how")}
      </HowToRead>
      <Panel className="p-2 sm:p-4">
        <h3 className="m-0 px-2 pb-3 text-base font-semibold">{t("err.cal.perClass")}</h3>
        <div className="overflow-x-auto">
          <table className="w-full border-separate border-spacing-0 text-ui">
            <caption className="sr-only">{t("err.cal.caption")}</caption>
            <thead>
              <tr>
                {[t("err.col.class"), t("err.col.positives"), "ECE", "MCE", "Brier", t("err.col.adaptiveEce"), t("err.col.slope"), t("err.col.intercept")].map((h, k) => (
                  <th key={h} scope="col" className={`sticky top-[var(--sticky-top)] h-9 border-b border-rule-soft bg-surface-2 px-3 text-xs font-medium whitespace-nowrap text-ink-2 ${k === 0 ? "text-left" : "text-right"}`}>
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {r.classes.map((c) => (
                <tr key={c.name} className="hover:bg-surface-2">
                  <th scope="row" className="h-9 border-b border-rule-soft px-3 text-left font-normal [overflow-wrap:anywhere]">
                    {c.name}
                  </th>
                  <td className="h-9 border-b border-rule-soft px-3 text-right tabular-nums">{fmtInt(c.positives)}</td>
                  {[f4(c.ece), f4(c.mce), f4(c.brier), f4(c.ace), f2(c.slope), withSign2(c.intercept)].map((v, k) => (
                    <td key={k} className="h-9 border-b border-rule-soft px-3 text-right tabular-nums">
                      {v}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
      <TableDetails title={t("err.cal.table")} data={calibrationClassTable(r)} />
      {ece && slope && r.evolution && (
        <div className="grid grid-cols-[minmax(0,1fr)] gap-4 lg:grid-cols-2">
          <ChartCard title={t("err.cal.errByEpoch")} note={t("err.cal.errNote")} option={ece} label={t("err.cal.errLabel")} height={260} table={evolutionTable(r.evolution)} />
          <ChartCard title={t("err.cal.slopeByEpoch")} note={t("err.cal.slopeByEpochNote")} option={slope} label={t("err.cal.slopeByEpoch")} height={260} table={evolutionTable({ epochs: r.evolution.epochs, series: { Slope: r.evolution.series.Slope ?? [] } })} />
        </div>
      )}
    </>
  );
}
