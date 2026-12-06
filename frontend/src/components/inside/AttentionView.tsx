import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useLiveMs } from "../../lib/live";
import { useMemo } from "react";
import { useT } from "../../i18n";
import { api } from "../../lib/api";
import { heatHeight, themeFor } from "../../lib/charts";
import { attentionOption, attentionScale } from "../../lib/insideCharts";
import { useTheme } from "../../lib/theme";
import { EChart } from "../EChart";
import { ScaleBar } from "../ScaleBar";
import { Panel } from "../ui/primitives";
import { HowToRead, Notice, Slider, queryStatus, sampleText } from "./common";

interface Props {
  runId: string;
  sample: number | null;
  onSample: (i: number) => void;
}

export function AttentionPanel({ runId, sample, onSample }: Props) {
  const t = useT();
  const { dark } = useTheme();
  const live = useLiveMs(runId);
  const q = useQuery({
    queryKey: ["attention", runId, sample],
    queryFn: () => api.attention(runId, sample),
    refetchInterval: live,
    placeholderData: keepPreviousData,
  });
  const data = q.data;
  const option = useMemo(() => (data?.available ? attentionOption(data, themeFor(dark)) : null), [data, dark]);
  const status = queryStatus(q, t("attn.what"));
  if (status || !data) return status;
  if (!data.available || !option) return <Notice>{data.reason}</Notice>;

  return (
    <div className="flex flex-col gap-4">
      {data.samples.length > 1 && data.sample != null && (
        <div className="flex">
          <Slider
            label={t("inside.sample")}
            max={data.samples.length - 1}
            value={data.sample}
            text={sampleText(data.samples)}
            onCommit={onSample}
          />
        </div>
      )}
      <Panel className="flex flex-col gap-2 px-5 py-4 sm:px-6">
        <EChart option={option} height={heatHeight(data.blocks.length)} label={t("attn.chart")} />
        <ScaleBar scale={attentionScale(themeFor(dark))} label={t("attn.scale")} />
      </Panel>
      <HowToRead>{data.how_to_read}</HowToRead>
    </div>
  );
}
