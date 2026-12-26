import { useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { useT } from "../../i18n";
import type { WorthMachine } from "../../lib/api";
import { themeFor } from "../../lib/charts";
import { useTheme } from "../../lib/theme";
import { worthOption, worthReading, worthRows } from "../../lib/worth";
import { ChartCard } from "../ChartCard";
import { Segmented } from "../ui/primitives";

/** Which run is worth its time, one machine at a time: durations of two machines cannot be compared. */
export function Worth({ machines, metric, near }: { machines: WorthMachine[]; metric: string; near: number }) {
  const t = useT();
  const { dark } = useTheme();
  const theme = themeFor(dark);
  const navigate = useNavigate();
  const [env, setEnv] = useState(machines[0]!.env);
  const m = machines.find((x) => x.env === env) ?? machines[0]!;
  const option = useMemo(() => worthOption(m, metric, theme), [m, metric, theme]);
  return (
    <ChartCard
      title={t("ds.worth.title")} note={t("ds.worth.note", { env: m.env })} option={option} height={300}
      label={t("ds.worth.aria", { metric, env: m.env })} table={worthRows(m, metric)} onPick={(id) => navigate(`/runs/${id}`)}
      header={
        <div className="flex flex-col items-start gap-3 pt-2">
          <p className="m-0 max-w-3xl text-base">{worthReading(m, near)}</p>
          {machines.length > 1 && <Segmented label={t("ds.worth.machine")} options={machines.map((x) => ({ value: x.env, label: x.env }))} value={m.env} onChange={setEnv} />}
        </div>
      }
    >
      <p className="m-0 text-xs text-ink-2">{t("ds.worth.pick")}</p>
    </ChartCard>
  );
}
