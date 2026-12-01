import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useMemo } from "react";
import { api } from "../../lib/api";
import { themeFor } from "../../lib/charts";
import { attentionOption } from "../../lib/insideCharts";
import { useTheme } from "../../lib/theme";
import { EChart } from "../EChart";
import { HowToRead, Notice, Slider, queryStatus, sampleText } from "./common";

const ROW_PX = 22;

interface Props {
  runId: string;
  sample: number | null;
  onSample: (i: number) => void;
}

export function AttentionPanel({ runId, sample, onSample }: Props) {
  const { dark } = useTheme();
  const q = useQuery({
    queryKey: ["attention", runId, sample],
    queryFn: () => api.attention(runId, sample),
    placeholderData: keepPreviousData,
  });
  const data = q.data;
  const option = useMemo(() => (data?.available ? attentionOption(data, themeFor(dark)) : null), [data, dark]);
  const status = queryStatus(q, "the attention entropy");
  if (status || !data) return status;
  if (!data.available || !option) return <Notice>{data.reason}</Notice>;

  return (
    <div className="flex flex-col gap-4">
      {data.samples.length > 1 && data.sample != null && (
        <div className="flex">
          <Slider
            label="Sample"
            max={data.samples.length - 1}
            value={data.sample}
            text={sampleText(data.samples)}
            onCommit={onSample}
          />
        </div>
      )}
      <EChart option={option} height={Math.max(260, data.blocks.length * ROW_PX + 130)} label="Attention entropy per block and head" />
      <HowToRead>{data.how_to_read}</HowToRead>
    </div>
  );
}
