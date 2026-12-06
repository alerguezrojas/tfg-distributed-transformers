import { useT } from "../../i18n";
import type { PredictionView } from "../../lib/api";
import { HowToRead } from "../inside/common";
import { NoteList } from "../ui/primitives";
import { FormulaTable } from "./common";

/** The estimate with the formulas plugged in: time, memory and energy. */
export function FormulasView({ view }: { view: PredictionView }) {
  const t = useT();
  const p = view.profile;
  return (
    <div className="flex flex-col gap-10">
      <p className="m-0 max-w-3xl text-ui text-ink-2">
        {t(p.calibrated ? "pred.f.profileCal" : "pred.f.profileAuto", {
          name: p.name,
          params: p.params_m.toFixed(1),
          gflops: p.gflops_fwd.toFixed(2),
          px: view.params.img_size,
        })}
        {view.calibrated_with_rc && ` ${t("pred.f.rc")}`}
      </p>
      <FormulaTable title={t("pred.f.time")} note={t("pred.f.timeNote")} rows={view.time_rows} />
      <FormulaTable title={t("pred.f.memory")} note={t("pred.f.memoryNote")} rows={view.memory_rows} />
      <FormulaTable title={t("pred.f.energy")} note={`${view.energy_caption}${view.energy_note ? ` ${view.energy_note}` : ""}`} rows={view.energy_rows} />
      {view.assumptions && <p className="m-0 max-w-3xl text-ui text-ink-2">{view.assumptions}</p>}
      {view.notes.length > 0 && <NoteList items={view.notes.map((text) => ({ level: "info" as const, text }))} />}
      <HowToRead>
        {t("pred.f.howto")}
      </HowToRead>
    </div>
  );
}
