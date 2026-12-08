import { useQuery } from "@tanstack/react-query";
import { useMemo } from "react";
import { useSearchParams } from "react-router-dom";
import { useT } from "../../i18n";
import { api, type LayerStudy } from "../../lib/api";
import { fmtValue, themeFor } from "../../lib/charts";
import {
  blockColors, blockMaps, blockNumber, epochAlertList, epochIndex, narrowHeads, ratioText, sampleOfEpoch, stagesOf,
  type BlockSeries,
} from "../../lib/insideTour";
import { useLiveMs } from "../../lib/live";
import { useTheme } from "../../lib/theme";
import { cn } from "../../lib/utils";
import { LevelList, Panel, Select } from "../ui/primitives";
import { Slider } from "./common";
import { SLAB_HEX } from "./InsideTour";
import { NetworkFigure } from "./NetworkFigure";

/** "Inside the model" as a workbench: metric, epoch and block are linked (and kept in the URL).
 * The network column, the block card, the block x epoch grid and the epoch's alerts all follow
 * the same three choices; a cell of the grid picks a block and an epoch at once. */
export function InsideBench({ runId, bestEpoch }: { runId: string; bestEpoch: number | null }) {
  const t = useT();
  const live = useLiveMs(runId);
  const study = useQuery({ queryKey: ["layer-study", runId], queryFn: () => api.layerStudy(runId), refetchInterval: live });
  if (study.isPending) return <p className="text-ink-2">{t("status.loading", { what: t("inside.study") })}</p>;
  if (!study.data) return null;
  return <Bench runId={runId} study={study.data} bestEpoch={bestEpoch} />;
}

function Bench({ runId, study, bestEpoch }: { runId: string; study: LayerStudy; bestEpoch: number | null }) {
  const t = useT();
  const { dark } = useTheme();
  const [params, setParams] = useSearchParams();
  const all = useMemo(() => blockMaps(study.maps), [study.maps]);
  const arch = useQuery({ queryKey: ["architecture", runId, {}], queryFn: () => api.architecture(runId, {}), retry: false });
  const alerts = useQuery({ queryKey: ["alerts", runId], queryFn: () => api.alerts(runId), retry: false });

  const s: BlockSeries | undefined = all.find((m) => m.key === params.get("metric")) ?? all[0];
  if (!s) return null;
  const epochs = s.epochs;
  const wantedEpoch = params.get("epoch");
  const e = epochIndex(epochs, wantedEpoch == null ? bestEpoch : Number(wantedEpoch));
  const wantedBlock = Number(params.get("block"));
  const b = Number.isInteger(wantedBlock) && wantedBlock >= 1 && wantedBlock <= s.names.length ? wantedBlock - 1 : s.names.length - 1;

  const set = (next: Record<string, string | number>) =>
    setParams(
      (prev) => {
        const p = new URLSearchParams(prev);
        for (const [k, v] of Object.entries(next)) p.set(k, String(v));
        return p;
      },
      { replace: true },
    );

  const stages = stagesOf(arch.data?.table ?? [], arch.data?.has_spec ?? false);
  const epoch = epochs[e] ?? 0;
  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-wrap items-end gap-x-8 gap-y-3">
        <label className="flex flex-col gap-1 text-ui">
          <span className="text-ink-2">{t("inside.statistic")}</span>
          <Select value={s.key} onChange={(ev) => set({ metric: ev.target.value })} className="min-w-60">
            {all.map((m) => (
              <option key={m.key} value={m.key}>
                {m.label}
              </option>
            ))}
          </Select>
        </label>
        <div className="w-72">
          <Slider label={t("chart.epoch")} max={epochs.length - 1} value={e} text={(i) => String(epochs[i] ?? "")} onCommit={(i) => set({ epoch: epochs[i] ?? 0 })} />
        </div>
      </div>
      <div className="grid gap-6 xl:grid-cols-[minmax(320px,380px)_minmax(0,1fr)]">
        <div className="rounded-slab bg-slab p-5 sm:p-6">
          <NetworkFigure
            stages={stages}
            blockNames={s.names}
            paint={{ colors: blockColors(s, e, SLAB_HEX), values: s.rows.map((r) => r[e] ?? null), log: s.log }}
            sparks={s.rows}
            selected={b}
            onBlock={(i) => set({ block: blockNumber(i) })}
          />
          <p className="m-0 mt-3 text-xs leading-5 text-slab-ink-2">{t("bench.sparkNote")}</p>
        </div>
        <div className="flex min-w-0 flex-col gap-6">
          <BlockCard runId={runId} all={all} block={b} e={e} />
          <Panel className="flex flex-col gap-3 px-5 py-4 sm:px-6">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h3 className="m-0 text-base font-semibold">{t("bench.gridTitle", { label: s.label })}</h3>
              <span className="text-ui text-ink-2">{t("bench.gridHint")}</span>
            </div>
            <Grid s={s} e={e} b={b} ramp={themeFor(dark).heat} onPick={(blk, ep) => set({ block: blockNumber(blk), epoch: ep })} />
          </Panel>
          <Panel className="flex flex-col gap-2 px-5 py-4 sm:px-6">
            <h3 className="m-0 text-base font-semibold">{t("bench.alertsTitle", { e: epoch })}</h3>
            {alerts.data ? (
              (() => {
                const list = epochAlertList(alerts.data.alerts, epoch);
                return list.length ? (
                  <LevelList
                    items={list.map(({ row, count }) => ({
                      level: row.level === "critical" ? ("error" as const) : ("warn" as const),
                      text: count > 1 ? t("bench.alertTimes", { msg: row.message, n: count }) : row.message,
                    }))}
                  />
                ) : (
                  <p className="m-0 text-ui text-ink-2">{t("bench.noAlerts")}</p>
                );
              })()
            ) : (
              <p className="m-0 text-ui text-ink-2">{t("bench.noAlerts")}</p>
            )}
          </Panel>
        </div>
      </div>
    </div>
  );
}

/** Every block metric of one block at the chosen epoch against its first epoch, and its heads. */
function BlockCard({ runId, all, block, e }: { runId: string; all: BlockSeries[]; block: number; e: number }) {
  const t = useT();
  const name = all[0]?.names[block] ?? "";
  const epoch = all[0]?.epochs[e] ?? 0;
  const first = all[0]?.epochs[0] ?? 0;
  const base = useQuery({ queryKey: ["attention", runId, null], queryFn: () => api.attention(runId, null), retry: false });
  const sample = base.data?.available ? sampleOfEpoch(base.data.samples, epoch) : null;
  const att = useQuery({
    queryKey: ["attention", runId, sample],
    queryFn: () => api.attention(runId, sample),
    enabled: sample != null,
    retry: false,
  });
  const at = att.data?.available ? att.data : undefined;
  const heads = at ? (at.z[block] ?? []) : [];
  const point = at && at.sample != null ? at.samples[at.sample] : undefined;
  const narrow = narrowHeads(heads);
  return (
    <Panel className="flex flex-col gap-4 px-5 py-5 sm:px-6">
      <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <h3 className="m-0 text-xl font-semibold tracking-[-0.01em]">{t("tour.block", { n: blockNumber(block) })}</h3>
        <code className="text-ui text-ink-2">{name}</code>
        <span className="text-ui text-ink-2">{t("bench.atEpoch", { e: epoch })}</span>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[460px] border-collapse text-ui">
          <thead>
            <tr className="text-left text-ink-2">
              <th className="py-1.5 pr-3 font-medium">{t("bench.measure")}</th>
              <th className="py-1.5 pr-3 text-right font-medium">{t("bench.epochN", { e: epoch })}</th>
              <th className="py-1.5 pr-3 text-right font-medium">{t("bench.epochN", { e: first })}</th>
              <th className="py-1.5 text-right font-medium">{t("bench.change")}</th>
            </tr>
          </thead>
          <tbody>
            {all.map((m) => {
              // Matched by block name and epoch number: the maps need not share their rows.
              const row = m.rows[m.names.indexOf(name)];
              const j = m.epochs.indexOf(epoch);
              const now = (j >= 0 ? row?.[j] : null) ?? null;
              const then = row?.[0] ?? null;
              let change = "-";
              if (now != null && then != null) {
                if (m.log && now > 0 && then > 0) change = ratioText(now / then, (v) => fmtValue(v, 2));
                else if (!m.log) change = `${now - then >= 0 ? "+" : ""}${fmtValue(now - then, 2)}`;
              }
              return (
                <tr key={m.key} className="border-t border-rule-soft">
                  <td className="py-1.5 pr-3">{m.label}</td>
                  <td className="py-1.5 pr-3 text-right tabular-nums">{now == null ? "-" : fmtValue(now, 3)}</td>
                  <td className="py-1.5 pr-3 text-right text-ink-2 tabular-nums">{then == null ? "-" : fmtValue(then, 3)}</td>
                  <td className="py-1.5 text-right tabular-nums">{change}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {heads.length > 0 && point && (
        <div>
          <p className="m-0 text-ui text-ink-2">{t("bench.heads", { heads: heads.length, epoch: point.epoch, batch: point.batch })}</p>
          <div className="mt-2 flex flex-wrap gap-1">
            {heads.map((v, h) => (
              <span
                key={h}
                title={t("tour.headTip", { h, v: v == null ? "-" : fmtValue(v, 2) })}
                className={cn(
                  "flex h-10 w-10 items-end justify-center rounded-lg pb-1 text-[11px] tabular-nums",
                  v != null && v < 0.3 ? "bg-[#f0885a] text-[#1d1d1f]" : "bg-accent-soft text-ink",
                )}
              >
                {v == null ? "-" : fmtValue(v, 2)}
              </span>
            ))}
          </div>
          <p className="m-0 mt-2 text-xs text-ink-2">
            {narrow.length ? t("bench.narrow", { k: narrow.length }) : t("bench.noNarrow")}
          </p>
        </div>
      )}
    </Panel>
  );
}

/** Block x epoch grid (first block on top) on the run-wide colour range; each cell is a button. */
function Grid({ s, e, b, ramp, onPick }: { s: BlockSeries; e: number; b: number; ramp: string[]; onPick: (block: number, epoch: number) => void }) {
  const t = useT();
  const cols = s.epochs.map((_, j) => blockColors(s, j, ramp));
  const step = Math.max(1, Math.ceil(s.epochs.length / 15));
  return (
    <div className="overflow-x-auto">
      <div className="grid min-w-[420px] grid-cols-[64px_minmax(0,1fr)] gap-x-2">
        <div className="flex flex-col gap-[3px] text-right text-xs text-ink-2">
          {s.names.map((n, i) => (
            <div key={n} className="h-6 leading-6">
              {t("tour.block", { n: blockNumber(i) })}
            </div>
          ))}
        </div>
        <div className="flex flex-col gap-[3px]">
          {s.names.map((n, i) => (
            <div key={n} className="grid gap-[3px]" style={{ gridTemplateColumns: `repeat(${s.epochs.length}, minmax(0, 1fr))` }}>
              {s.epochs.map((ep, j) => {
                const v = s.rows[i]?.[j] ?? null;
                const on = i === b && j === e;
                return (
                  <button
                    key={ep}
                    type="button"
                    onClick={() => onPick(i, ep)}
                    aria-pressed={on}
                    aria-label={t("bench.cell", { n: blockNumber(i), e: ep, v: v == null ? "-" : fmtValue(v, 3) })}
                    title={t("bench.cell", { n: blockNumber(i), e: ep, v: v == null ? "-" : fmtValue(v, 3) })}
                    className={cn(
                      "h-6 rounded focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent",
                      on ? "ring-2 ring-ink ring-offset-1 ring-offset-surface" : j === e ? "opacity-100" : "opacity-90",
                    )}
                    style={{ background: cols[j]?.[i] ?? "var(--surface-2)" }}
                  />
                );
              })}
            </div>
          ))}
          <div className="mt-1 grid gap-[3px] text-center text-[11px] text-ink-2" style={{ gridTemplateColumns: `repeat(${s.epochs.length}, minmax(0, 1fr))` }}>
            {s.epochs.map((ep, j) => (
              <span key={ep} className={cn("tabular-nums", j === e && "font-semibold text-ink")}>
                {j % step === 0 || j === e ? ep : ""}
              </span>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
