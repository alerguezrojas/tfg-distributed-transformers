import { useMemo, useState } from "react";
import { useT } from "../../i18n";
import { themeFor } from "../../lib/charts";
import { trajectoryOption } from "../../lib/errorCharts";
import { FLIP_LABELS, OUTCOME_LABELS, SORT_LABELS, sampleAlt, topText } from "../../lib/errors";
import { errorsApi, sampleImageUrl, type SampleDetail } from "../../lib/errorsApi";
import { useTheme } from "../../lib/theme";
import { ChartCard } from "../ChartCard";
import { HowToRead } from "../inside/common";
import { Panel, Segmented } from "../ui/primitives";
import { LabelledSelect, Result, ScopeNote, useErrorQuery } from "./common";
import { useErrors } from "./context";
import { SamplePager } from "./SamplePager";

type Outcome = keyof typeof OUTCOME_LABELS;
type Flip = keyof typeof FLIP_LABELS;
type Sort = keyof typeof SORT_LABELS;

/** Samples: filter the monitored samples, open one and follow its probabilities over the epochs. */
export function SamplesView() {
  const { ov, scope } = useErrors();
  const t = useT();
  const [trueClass, setTrue] = useState<number | null>(null);
  const [predClass, setPred] = useState<number | null>(null);
  const [outcome, setOutcome] = useState<Outcome>("all");
  const [flip, setFlip] = useState<Flip>("all");
  const [sort, setSort] = useState<Sort>("position");
  const [pos, setPos] = useState<number | null>(null);
  const classOptions = (
    <>
      <option value="">{t("err.smp.any")}</option>
      {ov.classes.map((n, i) => (
        <option key={n} value={i}>
          {n}
        </option>
      ))}
    </>
  );
  const asClass = (v: string) => (v === "" ? null : Number(v));
  return (
    <div className="flex flex-col gap-6">
      <ScopeNote>{t("err.smp.scope", { epoch: ov.epoch ?? "-" })}</ScopeNote>
      <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
        <LabelledSelect label={t("err.smp.trueClass")} value={trueClass ?? ""} onChange={(v) => setTrue(asClass(v))}>
          {classOptions}
        </LabelledSelect>
        <LabelledSelect label={t("err.smp.predClass")} value={predClass ?? ""} onChange={(v) => setPred(asClass(v))}>
          {classOptions}
        </LabelledSelect>
        <Segmented label={t("err.smp.outcome")} options={(Object.keys(OUTCOME_LABELS) as Outcome[]).map((k) => ({ value: k, label: t(OUTCOME_LABELS[k]) }))} value={outcome} onChange={setOutcome} />
        {ov.epochs.length > 1 && (
          <Segmented label={t("err.smp.flip")} options={(Object.keys(FLIP_LABELS) as Flip[]).map((k) => ({ value: k, label: t(FLIP_LABELS[k]) }))} value={flip} onChange={setFlip} />
        )}
        <LabelledSelect label={t("err.smp.order")} value={sort} onChange={(v) => setSort(v as Sort)}>
          {(Object.keys(SORT_LABELS) as Sort[]).map((k) => (
            <option key={k} value={k}>
              {t(SORT_LABELS[k])}
            </option>
          ))}
        </LabelledSelect>
      </div>
      <SamplePager
        key={`${trueClass}-${predClass}-${outcome}-${flip}-${sort}-${scope.epoch}`}
        fixed={{ trueClass, predClass, outcome, flip, sort }}
        pageSize={24}
        selected={pos}
        onSelect={setPos}
      />
      {pos != null && <Detail pos={pos} />}
      <HowToRead>{t("err.smp.how")}</HowToRead>
    </div>
  );
}

function Detail({ pos }: { pos: number }) {
  const { id, scope } = useErrors();
  const t = useT();
  const q = useErrorQuery(["sample", pos, scope.epoch, scope.threshold ?? null], () => errorsApi.sample(id, pos, scope.epoch, scope.threshold));
  return (
    <Result q={q} what={t("err.what.sample")}>
      {(d) => <DetailBody d={d} pos={pos} />}
    </Result>
  );
}

function DetailBody({ d, pos }: { d: SampleDetail; pos: number }) {
  const { id, scope } = useErrors();
  const t = useT();
  const { dark } = useTheme();
  const theme = themeFor(dark);
  const [layer, setLayer] = useState<"tissue" | "cam">("tissue");
  const row = d.row;
  const option = useMemo(() => trajectoryOption(d.epochs, d.lines, theme, scope.epoch), [d.epochs, d.lines, theme, scope.epoch]);
  if (!row) return null;
  const showing = layer === "cam" && d.has_cam ? "cam" : "tissue";
  return (
    <Panel className="grid grid-cols-[minmax(0,1fr)] gap-6 p-4 sm:p-6 lg:grid-cols-[minmax(0,320px)_minmax(0,1fr)]">
      <div className="flex flex-col gap-3">
        <img
          src={sampleImageUrl(id, pos, showing, showing === "cam" ? scope.epoch : null, 384)}
          alt={sampleAlt(row)}
          className="block aspect-square w-full rounded-[14px] bg-surface-2 object-cover"
        />
        {d.has_cam && (
          <Segmented
            label={t("case.layerLabel")}
            options={[
              { value: "tissue", label: t("case.layerImage") },
              { value: "cam", label: "Grad-CAM" },
            ]}
            value={showing}
            onChange={setLayer}
          />
        )}
        {showing === "cam" && d.cam_class && <p className="m-0 text-ui text-ink-2">{t("err.smp.camNote", { cls: d.cam_class, epoch: scope.epoch })}</p>}
      </div>
      <div className="flex min-w-0 flex-col gap-3">
        <h3 className="m-0 text-base font-semibold">
          {t("err.smp.title", { pos, outcome: t(row.correct ? "err.right" : "err.wrong") })}
        </h3>
        <p className="m-0 text-ui text-ink-2">
          {t("err.smp.line", { true: row.true, pred: row.pred, top: topText(row.top) })}
        </p>
        {d.epochs.length > 1 ? (
          <ChartCard
            title={t("err.smp.chart")}
            note={t("err.smp.chartNote")}
            option={option}
            label={t("err.smp.chartLabel", { pos })}
            height={280}
            table={{ header: [t("chart.epoch"), ...d.lines.map((l) => l.name)], rows: d.epochs.map((e, i) => [String(e), ...d.lines.map((l) => (l.probs[i] == null ? "-" : l.probs[i]!.toFixed(3)))]) }}
          />
        ) : (
          <p className="m-0 text-ui text-ink-2">{t("err.smp.needTwo")}</p>
        )}
      </div>
    </Panel>
  );
}
