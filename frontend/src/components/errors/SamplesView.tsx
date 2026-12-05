import { useMemo, useState } from "react";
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
  const [trueClass, setTrue] = useState<number | null>(null);
  const [predClass, setPred] = useState<number | null>(null);
  const [outcome, setOutcome] = useState<Outcome>("all");
  const [flip, setFlip] = useState<Flip>("all");
  const [sort, setSort] = useState<Sort>("position");
  const [pos, setPos] = useState<number | null>(null);
  const classOptions = (
    <>
      <option value="">Any</option>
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
      <ScopeNote>The monitored samples at epoch {ov.epoch ?? "-"}. "Changed" compares each sample with the previous inspected epoch.</ScopeNote>
      <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
        <LabelledSelect label="True class" value={trueClass ?? ""} onChange={(v) => setTrue(asClass(v))}>
          {classOptions}
        </LabelledSelect>
        <LabelledSelect label="Predicted class" value={predClass ?? ""} onChange={(v) => setPred(asClass(v))}>
          {classOptions}
        </LabelledSelect>
        <Segmented label="Outcome" options={(Object.keys(OUTCOME_LABELS) as Outcome[]).map((k) => ({ value: k, label: OUTCOME_LABELS[k] }))} value={outcome} onChange={setOutcome} />
        {ov.epochs.length > 1 && (
          <Segmented label="Change since the previous epoch" options={(Object.keys(FLIP_LABELS) as Flip[]).map((k) => ({ value: k, label: FLIP_LABELS[k] }))} value={flip} onChange={setFlip} />
        )}
        <LabelledSelect label="Order" value={sort} onChange={(v) => setSort(v as Sort)}>
          {(Object.keys(SORT_LABELS) as Sort[]).map((k) => (
            <option key={k} value={k}>
              {SORT_LABELS[k]}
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
      <HowToRead>Click a sample to open it: its picture, the probability of each class and how they moved over the inspected epochs. Thick line: the true class.</HowToRead>
    </div>
  );
}

function Detail({ pos }: { pos: number }) {
  const { id, scope } = useErrors();
  const q = useErrorQuery(["sample", pos, scope.epoch, scope.threshold ?? null], () => errorsApi.sample(id, pos, scope.epoch, scope.threshold));
  return (
    <Result q={q} what="the sample">
      {(d) => <DetailBody d={d} pos={pos} />}
    </Result>
  );
}

function DetailBody({ d, pos }: { d: SampleDetail; pos: number }) {
  const { id, scope } = useErrors();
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
            label="Image layer"
            options={[
              { value: "tissue", label: "Image" },
              { value: "cam", label: "Grad-CAM" },
            ]}
            value={showing}
            onChange={setLayer}
          />
        )}
        {showing === "cam" && d.cam_class && <p className="m-0 text-ui text-ink-2">Where the model looked to say {d.cam_class}, at epoch {scope.epoch}.</p>}
      </div>
      <div className="flex min-w-0 flex-col gap-3">
        <h3 className="m-0 text-base font-semibold">
          Sample #{pos}, {row.correct ? "right" : "wrong"}
        </h3>
        <p className="m-0 text-ui text-ink-2">
          True {row.true}. Predicted {row.pred}. {topText(row.top)}
        </p>
        {d.epochs.length > 1 ? (
          <ChartCard
            title="Probability of each class by epoch"
            note="The dotted line is the epoch shown above."
            option={option}
            label={`Probabilities of sample ${pos} by epoch`}
            height={280}
            table={{ header: ["Epoch", ...d.lines.map((l) => l.name)], rows: d.epochs.map((e, i) => [String(e), ...d.lines.map((l) => (l.probs[i] == null ? "-" : l.probs[i]!.toFixed(3)))]) }}
          />
        ) : (
          <p className="m-0 text-ui text-ink-2">The trajectory needs at least two inspected epochs.</p>
        )}
      </div>
    </Panel>
  );
}
