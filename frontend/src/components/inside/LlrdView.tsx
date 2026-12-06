import { useMemo } from "react";
import { useT } from "../../i18n";
import type { LlrdStudy } from "../../lib/api";
import { themeFor } from "../../lib/charts";
import { llrdOption } from "../../lib/insideCharts";
import { useTheme } from "../../lib/theme";
import { EChart } from "../EChart";
import { Panel } from "../ui/primitives";
import { HowToRead, Notice } from "./common";

export function LlrdView({ llrd }: { llrd: LlrdStudy }) {
  const t = useT();
  const { dark } = useTheme();
  const option = useMemo(() => (llrd.applicable ? llrdOption(llrd, themeFor(dark)) : null), [llrd, dark]);
  if (!option) return <Notice>{llrd.reason ?? t("llrd.notApplicable")}</Notice>;
  return (
    <div className="flex flex-col gap-4">
      <p className="text-sm">{llrd.sentence}</p>
      <Panel className="px-5 py-4 sm:px-6">
        <EChart option={option} height={300} label={t("llrd.chart")} />
      </Panel>
      <HowToRead>
        {t("llrd.how", { decay: llrd.decay })}
      </HowToRead>
    </div>
  );
}
