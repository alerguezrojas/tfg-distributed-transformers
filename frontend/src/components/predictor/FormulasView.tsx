import type { PredictionView } from "../../lib/api";
import { HowToRead } from "../inside/common";
import { NoteList } from "../ui/primitives";
import { FormulaTable } from "./common";

/** The estimate with the formulas plugged in: time, memory and energy. */
export function FormulasView({ view }: { view: PredictionView }) {
  const p = view.profile;
  return (
    <div className="flex flex-col gap-10">
      <p className="m-0 max-w-3xl text-ui text-ink-2">
        {p.name} has {p.params_m.toFixed(1)} M parameters and {p.gflops_fwd.toFixed(2)} GFLOPs per image at {view.params.img_size} px
        {p.calibrated ? ", from the calibrated table." : ", profiled automatically: its memory is a rough estimate."}
        {view.calibrated_with_rc && " Calibrated with the measured throughput of the form."}
      </p>
      <FormulaTable title="Time per epoch" note="Training only: the largest of compute and disk, plus the gradient sync. Validation comes on top in the epoch time above." rows={view.time_rows} />
      <FormulaTable title="Memory per GPU" note="Weights, gradients and optimizer, plus the activations the backward pass keeps." rows={view.memory_rows} />
      <FormulaTable title="Energy per epoch" note={`${view.energy_caption}${view.energy_note ? ` ${view.energy_note}` : ""}`} rows={view.energy_rows} />
      {view.assumptions && <p className="m-0 max-w-3xl text-ui text-ink-2">{view.assumptions}</p>}
      {view.notes.length > 0 && <NoteList items={view.notes.map((text) => ({ level: "info" as const, text }))} />}
      <HowToRead>
        Each table is one formula with the numbers of this configuration in it. The last line of each is the answer; the lines above add up to it. Change the form and the numbers follow.
      </HowToRead>
    </div>
  );
}
