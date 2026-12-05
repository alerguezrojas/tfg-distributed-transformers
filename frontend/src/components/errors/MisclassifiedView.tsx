import { useState } from "react";
import { errorsApi } from "../../lib/errorsApi";
import { countsTable, f2 } from "../../lib/errors";
import { Segmented } from "../ui/primitives";
import { HowToRead } from "../inside/common";
import { LabelledSelect, Result, ScopeNote, ThresholdSlider, useErrorQuery } from "./common";
import { useErrors } from "./context";
import { SamplePager } from "./SamplePager";
import { TableDetails } from "./TableDetails";

const KS = [4, 8, 12, 24, 48];
const KINDS = [
  { value: "tp", label: "True positives" },
  { value: "fp", label: "False positives" },
  { value: "fn", label: "False negatives" },
] as const;

/** Misclassified: the most costly errors and, per class, the true positives, false positives and
 * false negatives of the monitored samples. */
export function MisclassifiedView() {
  const { id, scope, ov } = useErrors();
  const [k, setK] = useState(12);
  const [cls, setCls] = useState(0);
  const [kind, setKind] = useState<"tp" | "fp" | "fn">("fn");
  const sc = { ...scope, data: "subset" as const };
  const q = useErrorQuery(["confusion", sc.source, sc.epoch, "subset", sc.threshold ?? null], () => errorsApi.confusion(id, sc));
  return (
    <div className="flex flex-col gap-8">
      <ScopeNote>
        Only the monitored samples ({ov.n_monitored?.toLocaleString("en-US") ?? "-"}) have a picture and a stored loss, so these lists come from them at epoch {ov.epoch ?? "-"}.
      </ScopeNote>
      <section className="flex flex-col gap-3">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <h3 className="m-0 text-base font-semibold">The {k} costliest errors</h3>
          <LabelledSelect label="How many" value={k} onChange={(v) => setK(Number(v))}>
            {KS.map((n) => (
              <option key={n} value={n}>
                {n}
              </option>
            ))}
          </LabelledSelect>
        </div>
        <p className="m-0 max-w-3xl text-ui text-ink-2">Wrong samples with the highest loss: the model was confident and mistaken.</p>
        <SamplePager key={k} fixed={{ outcome: "wrong", sort: "loss_desc" }} pageSize={k} empty="The model got every monitored sample right." />
      </section>
      <section className="flex flex-col gap-3">
        <h3 className="m-0 text-base font-semibold">Right and wrong calls of one class</h3>
        <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
          {ov.classes.length > 1 && (
            <LabelledSelect label="Class" value={cls} onChange={(v) => setCls(Number(v))}>
              {ov.classes.map((n, i) => (
                <option key={n} value={i}>
                  {n}
                </option>
              ))}
            </LabelledSelect>
          )}
          <Segmented label="Kind of call" options={KINDS} value={kind} onChange={setKind} />
          {ov.task !== "multiclass" && q.data?.threshold != null && <ThresholdSlider value={q.data.threshold} />}
        </div>
        <SamplePager
          key={`${cls}-${kind}`}
          fixed={{ cls, kind }}
          pageSize={12}
          empty={`No monitored sample is a ${KINDS.find((x) => x.value === kind)?.label.toLowerCase()} of ${ov.classes[cls] ?? "this class"}.`}
        />
      </section>
      <Result q={q} what="the counts of each class">
        {(r) => (
          <TableDetails title={`Counts of each class ${r.threshold != null ? `at threshold ${f2(r.threshold)}` : "at the argmax"}`} data={countsTable(r)} />
        )}
      </Result>
      <HowToRead>
        A false positive is a sample the model called the class but is not; a false negative is a sample of the class the model missed. The costliest errors tend to be label noise or a real blind spot: open a few and look.
      </HowToRead>
    </div>
  );
}
