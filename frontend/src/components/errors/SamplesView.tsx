import { useQuery } from "@tanstack/react-query";
import { useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { useT } from "../../i18n";
import type { MessageKey } from "../../i18n/en";
import { api, type Classification } from "../../lib/api";
import { themeFor } from "../../lib/charts";
import { trajectoryOption } from "../../lib/errorCharts";
import { FLIP_LABELS, OUTCOME_LABELS, SORT_LABELS, intParam, sampleAlt, topText } from "../../lib/errors";
import { errorsApi, sampleImageUrl, type SampleDetail } from "../../lib/errorsApi";
import { medicalNote } from "../../lib/imageFile";
import { useTheme } from "../../lib/theme";
import { ChartCard } from "../ChartCard";
import { useCanWrite } from "../explore/DownloadAction";
import { HowToRead } from "../inside/common";
import { Button, Plate, Segmented } from "../ui/primitives";
import { LabelledSelect, Result, ScopeNote, ThresholdSlider, useErrorQuery } from "./common";
import { useErrors } from "./context";
import { mapOf, OcclusionDetails, OcclusionLayer, OcclusionVerdict } from "./Occlusion";
import { SamplePager } from "./SamplePager";

type Outcome = keyof typeof OUTCOME_LABELS;
type Flip = keyof typeof FLIP_LABELS;
type Sort = keyof typeof SORT_LABELS;
type Layer = "tissue" | "cam" | "occlusion";

const KINDS = [
  { value: "any", label: "err.smp.any" },
  { value: "tp", label: "err.mis.tp" },
  { value: "fp", label: "err.mis.fp" },
  { value: "fn", label: "err.mis.fn" },
] as const satisfies readonly { value: string; label: MessageKey }[];

/** Samples: it opens on the most costly mistakes; filter the monitored samples, open one and follow its probabilities over the epochs. */
export function SamplesView() {
  const { ov, scope } = useErrors();
  const t = useT();
  const [trueClass, setTrue] = useState<number | null>(null);
  const [predClass, setPred] = useState<number | null>(null);
  const [outcome, setOutcome] = useState<Outcome>("wrong");
  const [flip, setFlip] = useState<Flip>("all");
  const [sort, setSort] = useState<Sort>("loss_desc");
  const [params] = useSearchParams();
  const [pos, setPos] = useState<number | null>(() => intParam(params.get("pos"))); // a link can open one
  const [linked, setLinked] = useState(pos != null); // its sample goes first, not under a page of others
  // With several labels per image, right or wrong is a question about one class.
  const perLabel = ov.task !== "multiclass";
  const [cls, setCls] = useState(0);
  const [kind, setKind] = useState<(typeof KINDS)[number]["value"]>("any");
  const call = perLabel && kind !== "any" ? { cls, kind } : {};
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
    <div className="flex flex-col gap-4">
      <ScopeNote>{t("err.smp.scope", { epoch: ov.epoch ?? "-" })}</ScopeNote>
      {pos != null && linked && <Detail pos={pos} />}
      <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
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
        {perLabel && (
          <>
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
            {ov.threshold != null && <ThresholdSlider value={scope.threshold ?? ov.threshold} />}
          </>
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
        key={`${trueClass}-${predClass}-${outcome}-${flip}-${sort}-${scope.epoch}-${cls}-${kind}`}
        fixed={{ trueClass, predClass, outcome, flip, sort, ...call }}
        pageSize={24}
        selected={pos}
        onSelect={(p) => {
          setPos(p);
          setLinked(false);
        }}
      />
      {pos != null && !linked && <Detail pos={pos} />}
      <HowToRead>{t("err.smp.how")}</HowToRead>
    </div>
  );
}

function Detail({ pos }: { pos: number }) {
  const { id, scope } = useErrors();
  const t = useT();
  const [layer, setLayer] = useState<Layer>("tissue"); // the same one from sample to sample
  const q = useErrorQuery(["sample", pos, scope.epoch, scope.threshold ?? null], () => errorsApi.sample(id, pos, scope.epoch, scope.threshold));
  return (
    <Result q={q} what={t("err.what.sample")}>
      {(d) => <DetailBody key={`${id}-${pos}`} d={d} pos={pos} layer={layer} setLayer={setLayer} />}
    </Result>
  );
}

function DetailBody({ d, pos, layer, setLayer }: { d: SampleDetail; pos: number; layer: Layer; setLayer: (l: Layer) => void }) {
  const { id, ov, scope, live } = useErrors();
  const t = useT();
  const { dark } = useTheme();
  const theme = themeFor(dark);
  const [mapClass, setMapClass] = useState("");
  const open = useRef(false);
  useEffect(() => {
    open.current = true;
    return () => void (open.current = false);
  }, []);
  // Asked for with a button; its answer stays while the page is open, sample by sample. In a run that
  // trains the weights change, so it only lasts until the next inspected epoch.
  const explain = useQuery({ queryKey: ["explain-sample", id, pos, live ? ov.epochs.length : null], queryFn: () => errorsApi.explainSample(id, pos), enabled: false, retry: false, staleTime: Infinity, gcTime: Infinity });
  const explanation = explain.data?.explanation;
  const map = mapOf(explanation, mapClass) ?? mapOf(explanation, "");
  const row = d.row;
  const option = useMemo(() => trajectoryOption(d.epochs, d.lines, theme, scope.epoch), [d.epochs, d.lines, theme, scope.epoch]);
  if (!row) return null;
  const layers = [
    { value: "tissue" as const, label: t("case.layerImage") },
    ...(d.has_cam ? [{ value: "cam" as const, label: "Grad-CAM" }] : []),
    ...(map ? [{ value: "occlusion" as const, label: t("occ.layer") }] : []),
  ];
  const showing = layers.some((l) => l.value === layer) ? layer : "tissue";
  return (
    <Plate className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[minmax(0,320px)_minmax(0,1fr)]">
      <div className="flex flex-col gap-3">
        <div className="relative">
          <img
            src={sampleImageUrl(id, pos, showing === "cam" ? "cam" : "tissue", showing === "cam" ? scope.epoch : null, 384)}
            alt={sampleAlt(row)}
            className="block aspect-square w-full rounded-[2px] bg-surface-2 object-cover"
          />
          {showing === "occlusion" && explanation && map && <OcclusionLayer explanation={explanation} map={map} />}
        </div>
        {layers.length > 1 && <Segmented label={t("case.layerLabel")} options={layers} value={showing} onChange={setLayer} />}
        {showing === "cam" && (
          <p className="m-0 text-ui text-ink-2">
            {d.cam_class && `${t("err.smp.camNote", { cls: d.cam_class, epoch: scope.epoch })} `}
            {t("cam.caveat")}
          </p>
        )}
      </div>
      <div className="flex min-w-0 flex-col gap-3">
        <h3 className="m-0 text-base font-semibold">
          {t("err.smp.title", { pos, outcome: t(row.correct ? "err.right" : "err.wrong") })}
        </h3>
        <p className="m-0 text-ui text-ink-2">
          {t("err.smp.line", { true: row.true, pred: row.pred, top: topText(row.top) })}
        </p>
        <Explain
          answer={explain.data}
          error={explain.isFetching ? null : explain.error}
          busy={explain.isFetching}
          onAsk={async () => {
            setMapClass("");
            const done = await explain.refetch();
            // Another sample may be on the page by now: its layer and the focus stay as they are.
            const here = open.current && done.isSuccess;
            if (here && done.data.explanation?.maps.length) setLayer("occlusion");
            return here;
          }}
        />
        {showing === "occlusion" && explanation && map && (
          <div className="text-ui">
            <OcclusionDetails explanation={explanation} map={map} onChoose={setMapClass} />
          </div>
        )}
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
    </Plate>
  );
}

/** The button that covers the image part by part, and what the saved weights answered. They may be of
 * another epoch than the one on the page, so their answer is told too. */
function Explain({ answer, error, busy, onAsk }: { answer?: Classification; error: Error | null; busy: boolean; onAsk: () => Promise<boolean> }) {
  const { id, scope } = useErrors();
  const t = useT();
  const write = useCanWrite();
  const info = useQuery({ queryKey: ["classify", id], queryFn: () => api.classifyInfo(id) }).data;
  const outcome = useRef<HTMLDivElement>(null);
  if (!info) return null;
  const blocked = info.samples || (write.why && t(write.why === "readOnly" ? "occ.readOnly" : "occ.locked"));
  if (blocked && !answer) return <p className="m-0 max-w-[70ch] text-ui text-ink-2">{t("occ.blocked", { why: blocked })}</p>;
  const explanation = answer?.explanation;
  const said = answer?.predicted.map((name) => `${name} (${((answer.classes.find((c) => c.name === name)?.probability ?? 0) * 100).toFixed(1)} %)`).join(", ");
  return (
    <div className="flex flex-col items-start gap-1.5 text-ui">
      {!explanation?.maps?.length && (
        <>
          {/* The button goes away with the map: the focus moves to the answer. Without one (it did not
              fit in the time, perhaps with the CPU busy) it can be asked again. */}
          <Button disabled={busy || !write.can} onClick={() => void onAsk().then((answered) => answered && outcome.current?.focus())}>
            {t("occ.button")}
          </Button>
          {!busy && <p className="m-0 max-w-[70ch] text-ink-2">{t("occ.what")}</p>}
          {error && <p role="alert" className="m-0 text-critical [overflow-wrap:anywhere]">{error.message}</p>}
        </>
      )}
      {/* Always there, so that a screen reader tells what appears in it. */}
      <div ref={outcome} role="status" tabIndex={-1} className="flex flex-col gap-1.5 outline-none">
        {busy && <p className="m-0 max-w-[70ch] text-ink-2">{t("occ.running")}</p>}
        {answer && (
          <p className="m-0 max-w-[70ch] text-ink-2">
            {t("occ.saved", { file: info.weights, pred: said || t("try.none"), epoch: scope.epoch })}
            {medicalNote(info)}
          </p>
        )}
        {explanation?.reason && <p className="m-0 max-w-[70ch] text-ink-2">{explanation.reason}</p>}
        {explanation && !explanation.reason && <OcclusionVerdict explanation={explanation} />}
      </div>
    </div>
  );
}
