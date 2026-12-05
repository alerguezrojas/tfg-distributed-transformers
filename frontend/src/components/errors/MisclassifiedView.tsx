import { useState } from "react";
import { useT } from "../../i18n";
import type { MessageKey } from "../../i18n/en";
import { errorsApi } from "../../lib/errorsApi";
import { fmtInt } from "../../lib/format";
import { countsTable, f2 } from "../../lib/errors";
import { Segmented } from "../ui/primitives";
import { HowToRead } from "../inside/common";
import { LabelledSelect, Result, ScopeNote, ThresholdSlider, useErrorQuery } from "./common";
import { useErrors } from "./context";
import { SamplePager } from "./SamplePager";
import { TableDetails } from "./TableDetails";

const KS = [4, 8, 12, 24, 48];
const KINDS = [
  { value: "tp", label: "err.mis.tp" },
  { value: "fp", label: "err.mis.fp" },
  { value: "fn", label: "err.mis.fn" },
] as const satisfies readonly { value: string; label: MessageKey }[];

/** Misclassified: the most costly errors and, per class, the true positives, false positives and
 * false negatives of the monitored samples. */
export function MisclassifiedView() {
  const { id, scope, ov } = useErrors();
  const t = useT();
  const [k, setK] = useState(12);
  const [cls, setCls] = useState(0);
  const [kind, setKind] = useState<"tp" | "fp" | "fn">("fn");
  const sc = { ...scope, data: "subset" as const };
  const q = useErrorQuery(["confusion", sc.source, sc.epoch, "subset", sc.threshold ?? null], () => errorsApi.confusion(id, sc));
  return (
    <div className="flex flex-col gap-8">
      <ScopeNote>
        {t("err.mis.scope", { n: ov.n_monitored != null ? fmtInt(ov.n_monitored) : "-", epoch: ov.epoch ?? "-" })}
      </ScopeNote>
      <section className="flex flex-col gap-3">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <h3 className="m-0 text-base font-semibold">{t("err.mis.costliest", { k })}</h3>
          <LabelledSelect label={t("err.mis.howMany")} value={k} onChange={(v) => setK(Number(v))}>
            {KS.map((n) => (
              <option key={n} value={n}>
                {n}
              </option>
            ))}
          </LabelledSelect>
        </div>
        <p className="m-0 max-w-3xl text-ui text-ink-2">{t("err.mis.costliestNote")}</p>
        <SamplePager key={k} fixed={{ outcome: "wrong", sort: "loss_desc" }} pageSize={k} empty={t("err.mis.allRight")} />
      </section>
      <section className="flex flex-col gap-3">
        <h3 className="m-0 text-base font-semibold">{t("err.mis.calls")}</h3>
        <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
          {ov.classes.length > 1 && (
            <LabelledSelect label={t("err.mis.class")} value={cls} onChange={(v) => setCls(Number(v))}>
              {ov.classes.map((n, i) => (
                <option key={n} value={i}>
                  {n}
                </option>
              ))}
            </LabelledSelect>
          )}
          <Segmented label={t("err.mis.kind")} options={KINDS.map((x) => ({ value: x.value, label: t(x.label) }))} value={kind} onChange={setKind} />
          {ov.task !== "multiclass" && q.data?.threshold != null && <ThresholdSlider value={q.data.threshold} />}
        </div>
        <SamplePager
          key={`${cls}-${kind}`}
          fixed={{ cls, kind }}
          pageSize={12}
          empty={t("err.mis.none", { kind: t(KINDS.find((x) => x.value === kind)?.label ?? "err.mis.fn").toLowerCase(), class: ov.classes[cls] ?? t("err.mis.thisClass") })}
        />
      </section>
      <Result q={q} what={t("err.what.counts")}>
        {(r) => (
          <TableDetails title={r.threshold != null ? t("err.mis.countsThr", { t: f2(r.threshold) }) : t("err.mis.countsArgmax")} data={countsTable(r)} />
        )}
      </Result>
      <HowToRead>
        {t("err.mis.how")}
      </HowToRead>
    </div>
  );
}
