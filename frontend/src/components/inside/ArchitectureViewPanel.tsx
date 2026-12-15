import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useLiveMs } from "../../lib/live";
import { useT } from "../../i18n";
import { namedBlocks } from "../../lib/blocks";
import { api } from "../../lib/api";
import { useState } from "react";
import { useTheme } from "../../lib/theme";
import { LevelList, Plate, Select, TD, TH, toneOf } from "../ui/primitives";
import { HowToRead, Notice, Slider, queryStatus, sampleText } from "./common";

interface Props {
  runId: string;
  sample: number | null;
  onSample: (i: number) => void;
}

export function ArchitecturePanel({ runId, sample, onSample }: Props) {
  const t = useT();
  const [metric, setMetric] = useState<string | undefined>(undefined);
  const [block, setBlock] = useState<number | null>(null);
  const { dark } = useTheme();
  const theme = dark ? "dark" : "light";
  const live = useLiveMs(runId);
  const q = useQuery({
    queryKey: ["architecture", runId, metric, sample, block, theme],
    queryFn: () => api.architecture(runId, { metric, sample, block, theme }),
    refetchInterval: live,
    placeholderData: keepPreviousData,
  });
  const status = queryStatus(q, t("arch.what"));
  if (status || !q.data) return status;
  const d = q.data;
  if (!d.available) return <Notice>{d.reason}</Notice>;

  return (
    <div className="flex flex-col gap-4">
      <p>{d.caption}</p>
      <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
        <label className="flex flex-col gap-1">
          <span className="text-ink-2">{t("arch.colourBy")}</span>
          <Select value={d.metric ?? ""} onChange={(e) => setMetric(e.target.value)}>
            {d.metrics.map((m) => (
              <option key={m.key} value={m.key}>
                {m.label}
              </option>
            ))}
          </Select>
        </label>
        {d.samples.length > 1 && d.sample != null && (
          <Slider
            label={t("inside.sample")}
            max={d.samples.length - 1}
            value={d.sample}
            text={sampleText(d.samples)}
            onCommit={onSample}
          />
        )}
        {d.n_blocks >= 2 && d.block != null && (
          <Slider
            label={t("arch.block")}
            max={d.n_blocks - 1}
            value={d.block}
            text={(i) => t("arch.blockOf", { i: i + 1, n: d.n_blocks })}
            onCommit={setBlock}
          />
        )}
      </div>
      {d.note && <Notice>{d.note}</Notice>}
      {d.svg && (
        <Plate className="overflow-x-auto">
          {/* The SVG is drawn by the API from the model's own spec (text escaped there). */}
          <div
            className="min-w-[760px] [&>svg]:h-auto [&>svg]:w-full"
            role="img"
            aria-label={t("arch.aria", { model: d.model ?? t("arch.theModel") })}
            dangerouslySetInnerHTML={{ __html: d.svg }}
          />
        </Plate>
      )}
      {d.findings.length > 0 && (
        <div>
          <h3 className="mb-1 text-sm font-semibold">{t("arch.reading")}</h3>
          <LevelList items={d.findings.map((f) => ({ level: toneOf(f.level), text: namedBlocks(f.message) }))} />
        </div>
      )}
      {d.table.length > 0 && <StageTable rows={d.table} />}
      <HowToRead>
        {t("arch.how")}
      </HowToRead>
    </div>
  );
}

function StageTable({ rows }: { rows: Record<string, string>[] }) {
  const cols = Object.keys(rows[0] ?? {});
  return (
    <div className="overflow-x-auto">
      <table className="w-full border-separate border-spacing-0 text-ui">
        <thead>
          <tr>
            {cols.map((c) => (
              <th key={c} scope="col" className={TH}>
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} className="group hover:bg-surface-2">
              {cols.map((c) => (
                <td key={c} className={TD}>
                  {r[c]}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
