import { useMemo, useState } from "react";
import { themeFor } from "../../lib/charts";
import { confidenceHistogram, evolutionOption, reliabilityOption } from "../../lib/errorCharts";
import { calibrationClassTable, calibrationTable, evolutionTable, f2, f4, withSign2 } from "../../lib/errors";
import { errorsApi, type CalibrationResult, type DataChoice } from "../../lib/errorsApi";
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
  const data: DataChoice = scope.data ?? "full";
  const [bins, setBins] = useState(15);
  const sc = { ...scope, data };
  const q = useErrorQuery(["calibration", sc.source, sc.epoch, data, bins], () => errorsApi.calibration(id, sc, bins));
  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
        <DataSwitch value={data} />
        <NumberSlider label="Confidence bins" min={5} max={30} step={1} value={bins} onCommit={setBins} format={(v) => String(v)} />
      </div>
      <Result q={q} what="the calibration">
        {(r) => <Body r={r} />}
      </Result>
    </div>
  );
}

function Body({ r }: { r: CalibrationResult }) {
  const { scope } = useErrors();
  const { dark } = useTheme();
  const theme = themeFor(dark);
  const reliability = useMemo(() => reliabilityOption(r, theme), [r, theme]);
  const histogram = useMemo(() => confidenceHistogram(r, theme), [r, theme]);
  const ece = useMemo(() => (r.evolution ? evolutionOption(r.evolution, ["ECE", "MCE", "Brier"], theme, scope.epoch) : null), [r.evolution, theme, scope.epoch]);
  const slope = useMemo(
    () => (r.evolution ? evolutionOption(r.evolution, ["Slope"], theme, scope.epoch, { hline: { value: 1, label: "ideal (1)" } }) : null),
    [r.evolution, theme, scope.epoch],
  );
  return (
    <>
      <ScopeNote>
        {r.note} {r.basis}
      </ScopeNote>
      <KpiStrip
        label="Calibration figures"
        items={[
          { label: "ECE", value: f4(r.ece), note: "Expected calibration error: the weighted gap between confidence and accuracy" },
          { label: "MCE", value: f4(r.mce), note: "The largest gap in any bin" },
          { label: "Brier", value: f4(r.brier), note: "Mean squared error of the probabilities" },
          { label: "Calibration slope", value: f2(r.slope), note: "1 is ideal; below 1 is overconfident" },
        ]}
      />
      <KpiStrip
        label="More calibration figures"
        items={[
          { label: "Intercept", value: withSign2(r.intercept), note: "Calibration in the large: 0 is ideal" },
          { label: "Adaptive ECE", value: f4(r.adaptive_ece), note: "ECE with bins of equal size" },
          { label: "Class-wise ECE", value: f4(r.classwise_ece), note: "Mean over classes of the ECE of each class probability" },
        ]}
      />
      <LevelList items={[{ level: LEVEL[r.level] ?? "info", text: r.reading }]} />
      <div className="grid grid-cols-[minmax(0,1fr)] gap-4 lg:grid-cols-2">
        <ChartCard
          title="Reliability diagram"
          note="Bars: how often the model is right in each confidence bin. Dashed: a perfect model."
          option={reliability}
          label="Accuracy against confidence by bin"
          height={340}
          table={calibrationTable(r)}
        />
        <ChartCard title="Confidence histogram" note="How many predictions fall in each bin." option={histogram} label="Predictions by confidence bin" height={340} table={calibrationTable(r)} />
      </div>
      <HowToRead>
        Bars under the diagonal mean the model is more sure than it should be: it says 0.9 and is right less often. Bars above mean the opposite. A slope below 1 is overconfidence; above 1,
        underconfidence. The histogram tells you which bins carry the weight.
      </HowToRead>
      <Panel className="p-2 sm:p-4">
        <h3 className="m-0 px-2 pb-3 text-base font-semibold">Per class</h3>
        <div className="overflow-x-auto">
          <table className="w-full border-separate border-spacing-0 text-ui">
            <caption className="sr-only">Calibration of each class</caption>
            <thead>
              <tr>
                {["Class", "Positives", "ECE", "MCE", "Brier", "Adaptive ECE", "Slope", "Intercept"].map((h, k) => (
                  <th key={h} scope="col" className={`sticky top-0 h-9 border-b border-rule-soft bg-surface-2 px-3 text-xs font-medium whitespace-nowrap text-ink-2 ${k === 0 ? "text-left" : "text-right"}`}>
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
                  <td className="h-9 border-b border-rule-soft px-3 text-right tabular-nums">{c.positives.toLocaleString("en-US")}</td>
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
      <TableDetails title="Per-class calibration as a table" data={calibrationClassTable(r)} />
      {ece && slope && r.evolution && (
        <div className="grid grid-cols-[minmax(0,1fr)] gap-4 lg:grid-cols-2">
          <ChartCard title="Calibration error by epoch" note="ECE, MCE and Brier at each inspected epoch. The dotted line is the epoch shown above." option={ece} label="ECE, MCE and Brier by epoch" height={260} table={evolutionTable(r.evolution)} />
          <ChartCard title="Calibration slope by epoch" note="Below 1 is overconfident." option={slope} label="Calibration slope by epoch" height={260} table={evolutionTable({ epochs: r.evolution.epochs, series: { Slope: r.evolution.series.Slope ?? [] } })} />
        </div>
      )}
    </>
  );
}
