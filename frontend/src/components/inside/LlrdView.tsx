import { useMemo } from "react";
import type { LlrdStudy } from "../../lib/api";
import { themeFor } from "../../lib/charts";
import { llrdOption } from "../../lib/insideCharts";
import { useTheme } from "../../lib/theme";
import { EChart } from "../EChart";
import { Panel } from "../ui/primitives";
import { HowToRead, Notice } from "./common";

export function LlrdView({ llrd }: { llrd: LlrdStudy }) {
  const { dark } = useTheme();
  const option = useMemo(() => (llrd.applicable ? llrdOption(llrd, themeFor(dark)) : null), [llrd, dark]);
  if (!option) return <Notice>{llrd.reason ?? "The LLRD check does not apply to this run."}</Notice>;
  return (
    <div className="flex flex-col gap-4">
      <p className="text-sm">{llrd.sentence}</p>
      <Panel className="px-5 py-4 sm:px-6">
        <EChart option={option} height={300} label="Step size per block against the LLRD schedule" />
      </Panel>
      <HowToRead>
        With layer-wise learning-rate decay (decay {llrd.decay}) each block trains at {llrd.decay} times the rate of the
        next one, so the size of the optimizer step should climb in a straight line from the first block to the last.
        The dots are the measured step size after the first epoch and the grey line is that schedule, fitted to the
        same mean; the percentage is how much of the schedule&apos;s slope the measurements show and R&sup2; how straight
        they are.
      </HowToRead>
    </div>
  );
}
