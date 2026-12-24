// Requests of the Errors tab (docs/web_v2.md, "Endpoints de la pestaña Errors"). The answers are
// typed from the OpenAPI; nothing is computed in the browser that the server already measures.
import type { components } from "../api/schema";
import { getJson, postJson, query, runPath, type Classification } from "./api";

type S = components["schemas"];

export type ErrorsOverview = S["ErrorsOverview"];
export type ErrorView = S["ErrorView"];
export type ErrorSource = S["ErrorSource"];
export type ConfusionResult = S["ConfusionResult"];
export type SamplePage = S["SamplePage"];
export type SampleRow = S["SampleRow"];
export type SampleDetail = S["SampleDetail"];
export type PerClassResult = S["PerClassResult"];
export type CurvesResult = S["CurvesResult"];
export type ClassCurves = S["ClassCurves"];
export type CalibrationResult = S["CalibrationResult"];
export type OperatingResult = S["OperatingResult"];
export type SubgroupResult = S["SubgroupResult"];
export type Interval = S["Interval"];
export type Evolution = S["Evolution"];

export type Source = "val" | "test";
export type DataChoice = "full" | "subset";
export type Criterion = "fixed" | "validation" | "sensitivity" | "youden";

/** The parameters every view shares: where the numbers come from. */
export interface Scope {
  source: Source;
  epoch: number | null;
  data?: DataChoice | null;
  threshold?: number | null;
}

const base = (s: Scope) => ({ source: s.source, epoch: s.source === "val" ? s.epoch : null });

export interface SampleQuery {
  epoch: number | null;
  threshold?: number | null;
  trueClass?: number | null;
  predClass?: number | null;
  cls?: number | null;
  kind?: "tp" | "fp" | "fn" | null;
  outcome?: "all" | "correct" | "wrong";
  flip?: "all" | "changed" | "to_wrong" | "to_right";
  sort?: "position" | "loss_desc" | "loss_asc" | "confidence_desc" | "confidence_asc";
  offset?: number;
  limit?: number;
}

export interface CurvesQuery {
  nBoot: number;
  perClassCi: boolean;
}

export interface OperatingQuery {
  cls: number;
  criterion: Criterion;
  target: number;
  prevalence: number | null;
  nBoot: number;
}

export interface SubgroupQuery {
  variable: string | null;
  bins: number;
  minSize: number;
  nBoot: number;
}

export const errorsApi = {
  overview: (id: string, source: Source | null, epoch: number | null) =>
    getJson<ErrorsOverview>(runPath(id, "errors") + query({ source, epoch })),
  confusion: (id: string, s: Scope) =>
    getJson<ConfusionResult>(runPath(id, "errors/confusion") + query({ ...base(s), data: s.data, threshold: s.threshold })),
  perClass: (id: string, s: Scope) =>
    getJson<PerClassResult>(runPath(id, "errors/per-class") + query({ ...base(s), data: s.data, threshold: s.threshold })),
  curves: (id: string, s: Scope, c: CurvesQuery) =>
    getJson<CurvesResult>(
      runPath(id, "errors/curves") +
        query({ ...base(s), data: s.data, threshold: s.threshold, n_boot: c.nBoot, per_class_ci: c.perClassCi || null }),
    ),
  calibration: (id: string, s: Scope, bins: number) =>
    getJson<CalibrationResult>(runPath(id, "errors/calibration") + query({ ...base(s), data: s.data, bins })),
  operating: (id: string, s: Scope, o: OperatingQuery) =>
    getJson<OperatingResult>(
      runPath(id, "errors/operating-point") +
        query({
          ...base(s),
          data: s.data,
          cls: o.cls,
          criterion: o.criterion,
          threshold: o.criterion === "fixed" ? s.threshold : null,
          target: o.criterion === "sensitivity" ? o.target : null,
          prevalence: o.prevalence,
          n_boot: o.nBoot,
        }),
    ),
  subgroups: (id: string, s: Scope, g: SubgroupQuery) =>
    getJson<SubgroupResult>(
      runPath(id, "errors/subgroups") +
        query({ ...base(s), variable: g.variable, bins: g.bins, threshold: s.threshold, min_size: g.minSize, n_boot: g.nBoot }),
    ),
  samples: (id: string, q: SampleQuery) =>
    getJson<SamplePage>(
      runPath(id, "errors/samples") +
        query({
          epoch: q.epoch,
          threshold: q.threshold,
          true: q.trueClass,
          pred: q.predClass,
          cls: q.cls,
          kind: q.kind,
          outcome: q.outcome,
          flip: q.flip,
          sort: q.sort,
          offset: q.offset,
          limit: q.limit,
        }),
    ),
  sample: (id: string, pos: number, epoch: number | null, threshold?: number | null) =>
    getJson<SampleDetail>(runPath(id, `errors/samples/${pos}`) + query({ epoch, threshold })),
  explainSample: (id: string, pos: number) => postJson<Classification>(runPath(id, `errors/samples/${pos}/explain`), "classify", {}),
};

/** The JPEG of the monitored sample ``pos``: its thumbnail, or with the Grad-CAM map of ``epoch``. */
export function sampleImageUrl(id: string, pos: number, layer: "tissue" | "cam", epoch: number | null, size = 192): string {
  return runPath(id, `errors/samples/${pos}/image`) + query({ layer, epoch, size });
}
