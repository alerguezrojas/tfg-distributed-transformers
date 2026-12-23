import { useQuery } from "@tanstack/react-query";
import { useLiveMs } from "../../lib/live";
import { useState } from "react";
import { useT } from "../../i18n";
import { namedBlocks } from "../../lib/blocks";
import { api } from "../../lib/api";
import { isFolded, visibleRows } from "../../lib/rows";
import { Segmented, Select, ShowAllButton, StateText, TD, TH } from "../ui/primitives";
import { HowToRead, Notice, queryStatus } from "./common";

const FOLD_AT = 10;

const fmtNum = (v: number | null | undefined) => (v == null ? "-" : Number(v.toPrecision(4)).toString());

export function AlertsPanel({ runId }: { runId: string }) {
  const t = useT();
  const [level, setLevel] = useState<"all" | "critical" | "warning">("all");
  const [code, setCode] = useState("all");
  const [all, setAll] = useState(false);
  const live = useLiveMs(runId);
  const q = useQuery({ queryKey: ["alerts", runId], queryFn: () => api.alerts(runId), refetchInterval: live });
  const status = queryStatus(q, t("alerts.what"));
  if (status || !q.data) return status;
  const d = q.data;
  const codes = [...new Set(d.alerts.map((a) => a.code))].sort();
  const rows = d.alerts.filter((a) => (level === "all" || a.level === level) && (code === "all" || a.code === code));

  return (
    <div className="flex flex-col gap-4">
      {d.alerts.length === 0 ? (
        <Notice>{t("alerts.none")}</Notice>
      ) : (
        <>
          <div>
            <h3 className="mb-1 text-sm font-semibold">{t("alerts.summary")}</h3>
            {d.summary.length ? (
              <ul className="list-disc pl-5">
                {d.summary.map((s) => (
                  <li key={s}>{s}</li>
                ))}
              </ul>
            ) : (
              <p className="text-ui text-ink-2">{t("alerts.nothing")}</p>
            )}
          </div>
          <div className="flex flex-wrap items-center gap-x-6 gap-y-2">
            <p className="tnum">
              {t("alerts.counts", { n: d.alerts.length, critical: d.n_critical, warning: d.n_warning })}
            </p>
            <Segmented
              label={t("alerts.level")}
              value={level}
              onChange={setLevel}
              options={[
                { value: "all", label: t("alerts.all") },
                { value: "critical", label: t("alerts.critical") },
                { value: "warning", label: t("alerts.warning") },
              ]}
            />
            <Select aria-label={t("alerts.code")} value={code} onChange={(e) => setCode(e.target.value)}>
              <option value="all">{t("alerts.allCodes")}</option>
              {codes.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </Select>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full border-separate border-spacing-0 text-ui">
              <thead>
                <tr>
                  {(["alerts.colTime", "alerts.colLevel", "alerts.colCode", "alerts.colGroup", "alerts.colEpoch", "alerts.colBatch", "alerts.colValue", "alerts.colThreshold", "alerts.colMessage"] as const).map((h) => (
                    <th key={h} scope="col" className={TH}>
                      {t(h)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {visibleRows(rows, all, FOLD_AT).map((a, i) => (
                  <tr key={i} className="group hover:bg-surface-2">
                    <td className={`${TD} whitespace-nowrap`}>{a.time?.replace("T", " ").replace("+00:00", "") ?? "-"}</td>
                    <td className={TD}>
                      <StateText tone={a.level === "critical" ? "error" : "warn"}>
                        {a.level === "critical" ? t("alerts.levelCritical") : t("alerts.levelWarning")}
                      </StateText>
                    </td>
                    <td className={`${TD} whitespace-nowrap text-ui`}>{a.code}</td>
                    <td className={`${TD} whitespace-nowrap`}>{a.group || "-"}</td>
                    <td className={TD}>{a.epoch ?? "-"}</td>
                    <td className={TD}>{a.batch ?? "-"}</td>
                    <td className={TD}>{fmtNum(a.value)}</td>
                    <td className={TD}>{fmtNum(a.threshold)}</td>
                    <td className={`${TD} min-w-72`}>{namedBlocks(a.message)}</td>
                  </tr>
                ))}
                {!rows.length && (
                  <tr>
                    <td colSpan={9} className="px-3 py-6 text-center text-ink-2">
                      {t("alerts.noMatch")}
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
            {isFolded(rows.length, FOLD_AT) && <ShowAllButton expanded={all} total={rows.length} onToggle={() => setAll(!all)} />}
          </div>
          <p className="text-ui text-ink-2">
            {t("alerts.shown", { n: rows.length, total: d.alerts.length, kept: d.kept })}
          </p>
        </>
      )}
      <HowToRead>
        {t("alerts.how")}
      </HowToRead>
    </div>
  );
}
