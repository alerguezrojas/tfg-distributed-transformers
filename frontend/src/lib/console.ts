// The live console of a run: folds what /api/runs/{id}/stream sends (src/api/live_stream.py) into
// what the page draws. Pure: no React, no fetch; the hook in consoleStream.ts feeds it.

/** One event of the run as the stream sends it (docs/eventos.md; inspection events without payload). */
export type StreamEvent = { v: number; type: string; time: number } & Record<string, unknown>;
export type LogLine = { n: number; text: string; anomaly: boolean };
/** ``reset``: the events file was replaced; the events start over (the log is kept). */
export type StreamUpdate = { events: StreamEvent[]; log: LogLine[]; reset?: boolean };

/** What the timeline shows. ``inspect`` marks the inspection events (layers, histograms, x-ray...). */
export type TimelineKind = "start" | "epoch" | "alert" | "stop" | "end" | "inspect";

export type TimelineItem = {
  key: number;
  kind: TimelineKind;
  time: number;
  epoch: number | null;
  /** epoch: the selection metric that epoch and whether it is the best so far. */
  value?: number | null;
  loss?: number | null;
  seconds?: number | null;
  best?: boolean;
  /** alert: warning | critical; end: the run's final status. `code`: the alert's, or why it stopped. */
  level?: string;
  code?: string;
  message?: string;
  status?: string;
  /** inspect: the event type. */
  what?: string;
};

export type RunHeader = {
  model: string | null;
  dataset: string | null;
  mode: string | null;
  worldSize: number | null;
  devices: string[];
  selectMetric: string | null;
};

export type GpuSample = { name: string; util: number | null; memUsedMb: number | null; memTotalMb: number | null; powerW: number | null; tempC: number | null };

/** One ``batch`` event (only with ``--layers batch-monitor``): ``x`` is the fractional epoch,
 * ``(epoch - 1) + batch / n_batches``, as the Training tab draws it. */
export type BatchPoint = {
  x: number;
  loss: number | null;
  running: number | null;
  lr: number | null;
  rate: number | null;
  step: number | null;
  wait: number | null;
  /** Split of ``step`` (seconds); null in a run that predates it. */
  prep: number | null;
  fwd: number | null;
  bwd: number | null;
  opt: number | null;
  other: number | null;
};

/** One ``system`` sample: ``t`` is the event time (Unix seconds). */
export type SystemPoint = { t: number; gpus: GpuSample[] };

/** What ``epoch_end`` measured of one epoch. ``peakAllocMb`` is ``max_memory_allocated`` in MiB. */
export type EpochPace = {
  epoch: number;
  seconds: number | null;
  trainLoss: number | null;
  valLoss: number | null;
  rate: number | null;
  wait: number | null;
  peakAllocMb: number | null;
};

/** A series kept to at most ``MAX_POINTS``: past that, every other point goes and only one in
 * ``stride`` of the new ones is kept, so the whole run stays drawn at an even density. */
export type Thinned<T> = { points: T[]; stride: number; seen: number };

export type ConsoleState = {
  header: RunHeader | null;
  startTime: number | null;
  /** Time of the latest event of any kind (heartbeats included): the run's last sign of life. */
  lastTime: number | null;
  epoch: number | null;
  epochs: number | null;
  epochStart: number | null;
  batch: number | null;
  nBatches: number | null;
  epochSeconds: number[];
  best: { value: number; epoch: number } | null;
  gpus: GpuSample[];
  batches: Thinned<BatchPoint>;
  system: Thinned<SystemPoint>;
  epochPace: EpochPace[];
  timeline: TimelineItem[];
  log: LogLine[];
  anomalies: number;
  end: { status: string; error: string | null; time: number } | null;
};

export const MAX_LOG_LINES = 5000;
export const MAX_TIMELINE = 2000;
export const MAX_POINTS = 3000;

// Shared by both series of EMPTY: frozen, since updates always work on a copy.
const NO_POINTS: Thinned<never> = Object.freeze({ points: Object.freeze([]) as unknown as never[], stride: 1, seen: 0 });

export const EMPTY: ConsoleState = {
  header: null,
  startTime: null,
  lastTime: null,
  epoch: null,
  epochs: null,
  epochStart: null,
  batch: null,
  nBatches: null,
  epochSeconds: [],
  best: null,
  gpus: [],
  batches: NO_POINTS,
  system: NO_POINTS,
  epochPace: [],
  timeline: [],
  log: [],
  anomalies: 0,
  end: null,
};

/** The key of the selection metric inside ``epoch_end.val``. */
const VAL_KEY: Record<string, string> = { f1: "f1", f1_optimal: "f1_at_optimal_threshold", auc: "auc", qwk: "qwk" };

const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);
const str = (v: unknown): string | null => (typeof v === "string" ? v : null);
const obj = (v: unknown): Record<string, unknown> => (v && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : {});

/** Adds ``p`` to a thinned series in place (the caller owns the copy). */
export function addPoint<T>(series: Thinned<T>, p: T): void {
  const at = series.seen++;
  if (at % series.stride !== 0) return;
  series.points.push(p);
  if (series.points.length > MAX_POINTS) {
    series.points = series.points.filter((_, i) => i % 2 === 0);
    series.stride *= 2;
  }
}

const copy = <T>(t: Thinned<T>): Thinned<T> => ({ points: [...t.points], stride: t.stride, seen: t.seen });

/** The series one update appends to, copied once per update (not once per event). */
type Series = { batches: Thinned<BatchPoint>; system: Thinned<SystemPoint> };

/** The state after one update of the stream. Returns a new object (the old one is not touched). */
export function applyUpdate(previous: ConsoleState, update: StreamUpdate): ConsoleState {
  const state = update.reset ? { ...EMPTY, log: previous.log, anomalies: previous.anomalies } : previous;
  let s: ConsoleState = { ...state };
  const items: TimelineItem[] = [];
  let next = state.timeline.length ? state.timeline[state.timeline.length - 1]!.key + 1 : 0;
  const push = (item: Omit<TimelineItem, "key">) => items.push({ ...item, key: next++ });
  const series: Series = { batches: copy(state.batches), system: copy(state.system) };
  for (const ev of update.events) {
    s = foldEvent(s, ev, push, series);
  }
  if (series.batches.seen !== state.batches.seen) s.batches = series.batches;
  if (series.system.seen !== state.system.seen) s.system = series.system;
  if (items.length) s.timeline = [...state.timeline, ...items].slice(-MAX_TIMELINE);
  if (update.log.length) {
    s.log = [...state.log, ...update.log].slice(-MAX_LOG_LINES);
    s.anomalies = s.log.filter((l) => l.anomaly).length; // of the lines kept, as the filter shows
  }
  return s;
}

function gpuSample(g: unknown): GpuSample {
  const o = obj(g);
  return {
    name: str(o.name) ?? "GPU",
    util: num(o.util_pct),
    memUsedMb: num(o.mem_used_mb),
    memTotalMb: num(o.mem_total_mb),
    powerW: num(o.power_w),
    tempC: num(o.temp_c),
  };
}

function foldEvent(s: ConsoleState, ev: StreamEvent, push: (item: Omit<TimelineItem, "key">) => void, series: Series): ConsoleState {
  const time = num(ev.time) ?? s.lastTime ?? 0;
  const epoch = num(ev.epoch);
  const out = { ...s, lastTime: s.lastTime == null ? time : Math.max(s.lastTime, time) };
  switch (ev.type) {
    case "run_start":
      out.header = {
        model: str(ev.model),
        dataset: str(ev.dataset),
        mode: str(ev.mode),
        worldSize: num(ev.world_size),
        devices: Array.isArray(ev.devices) ? ev.devices.map(String) : [],
        selectMetric: str(ev.select_metric),
      };
      out.startTime = time;
      out.epochs = num(ev.epochs) ?? out.epochs;
      push({ kind: "start", time, epoch: null });
      return out;
    case "epoch_start":
      out.epoch = epoch;
      out.epochs = num(ev.epochs) ?? out.epochs;
      out.epochStart = time;
      out.batch = null;
      return out;
    case "batch": {
      if (epoch != null && epoch !== out.epoch) out.epoch = epoch;
      const batch = num(ev.batch);
      const n = num(ev.n_batches);
      out.batch = batch;
      out.nBatches = n ?? out.nBatches;
      if (epoch != null && batch != null && n) {
        const m = obj(ev.metrics);
        addPoint(series.batches, {
          x: epoch - 1 + batch / n,
          loss: num(m.batch_loss),
          running: num(m.running_loss),
          lr: num(m.lr),
          rate: num(m.samples_per_s),
          step: num(m.step_time_s),
          wait: num(m.data_time_s),
          prep: num(m.prep_time_s),
          fwd: num(m.fwd_time_s),
          bwd: num(m.bwd_time_s),
          opt: num(m.opt_time_s),
          other: num(m.other_time_s),
        });
      }
      return out;
    }
    case "epoch_end": {
      const seconds = num(ev.epoch_time_s);
      if (seconds != null) out.epochSeconds = [...s.epochSeconds, seconds];
      const val = obj(ev.val);
      const train = obj(ev.train);
      if (epoch != null) {
        out.epochPace = [
          ...s.epochPace,
          {
            epoch,
            seconds,
            trainLoss: num(train.loss),
            valLoss: num(val.loss),
            rate: num(train.samples_per_s),
            wait: num(train.data_wait_frac),
            peakAllocMb: num(train.gpu_peak_alloc_mb),
          },
        ];
      }
      const key = VAL_KEY[s.header?.selectMetric ?? ""];
      const isBest = ev.is_best === true;
      const best = num(ev.best);
      if (isBest && best != null && epoch != null) out.best = { value: best, epoch };
      out.batch = null;
      push({
        kind: "epoch",
        time,
        epoch,
        value: key ? num(val[key]) : null,
        loss: num(val.loss),
        seconds,
        best: isBest,
      });
      return out;
    }
    case "early_stop":
      push({ kind: "stop", time, epoch, code: str(ev.reason) ?? undefined });
      return out;
    case "alert":
      push({ kind: "alert", time, epoch, level: str(ev.level) ?? "warning", code: str(ev.code) ?? "", message: str(ev.message) ?? "" });
      return out;
    case "system":
      out.gpus = (Array.isArray(ev.gpus) ? ev.gpus : []).map(gpuSample);
      if (out.gpus.length) addPoint(series.system, { t: time, gpus: out.gpus });
      return out;
    case "run_end": {
      const status = str(ev.status) ?? "completed";
      out.end = { status, error: str(ev.error), time };
      push({ kind: "end", time, epoch: null, status, message: str(ev.error) ?? undefined });
      return out;
    }
    case "heartbeat":
      return out;
    default:
      push({ kind: "inspect", time, epoch, what: ev.type });
      return out;
  }
}

/** Seconds left: the mean epoch × the epochs still to run, minus the part of the current epoch
 * already done (from the batch counter). With no epoch finished yet, the current epoch's pace.
 * Null when it cannot be told or the run has ended. */
export function etaSeconds(s: ConsoleState, now: number): number | null {
  if (s.end || s.epochs == null || s.epoch == null) return null;
  const done = s.epochSeconds.length;
  const frac = s.batch != null && s.nBatches ? Math.min(s.batch / s.nBatches, 1) : 0;
  let perEpoch: number | null = null;
  if (done) perEpoch = s.epochSeconds.reduce((a, b) => a + b, 0) / done;
  else if (frac > 0 && s.epochStart != null) perEpoch = (now - s.epochStart) / frac;
  if (perEpoch == null) return null;
  const left = Math.max(0, s.epochs - done - frac);
  return left * perEpoch;
}

/** Fraction of the run done (finished epochs plus the share of the current one), 0..1. */
export function runProgress(s: ConsoleState): number | null {
  if (s.epochs == null || s.epochs <= 0) return null;
  if (s.end) return Math.min(1, s.epochSeconds.length / s.epochs);
  const frac = s.batch != null && s.nBatches ? Math.min(s.batch / s.nBatches, 1) : 0;
  return Math.min(1, (s.epochSeconds.length + frac) / s.epochs);
}

/** Which timeline items a filter keeps. */
export type TimelineFilter = { epochs: boolean; alerts: boolean; inspect: boolean };

export function filterTimeline(items: TimelineItem[], f: TimelineFilter): TimelineItem[] {
  return items.filter((it) => {
    if (it.kind === "epoch") return f.epochs;
    if (it.kind === "alert") return f.alerts;
    if (it.kind === "inspect") return f.inspect;
    return true; // start, stop and end always show
  });
}

/** Seconds since the run's last sign of life: heartbeats come every 30 s while it trains. */
export function silenceSeconds(s: ConsoleState, now: number): number | null {
  return s.lastTime == null || s.end ? null : Math.max(0, now - s.lastTime);
}

// -- Predicted against measured ------------------------------------------------------------------

/** What the predictor says for the run's setup (``/api/runs/{id}/estimate``), in the console's terms. */
export type Prediction = { epochS: number | null; rate: number | null; vramGb: number | null };

export type CompareKind = "epoch" | "rate" | "memory";

/** One line of the comparison. ``basis``: what the measured value comes from (finished epochs,
 * the batch events of an epoch still running, or nothing yet); ``n``: how many of them. */
export type CompareRow = { kind: CompareKind; predicted: number | null; measured: number | null; errorPct: number | null; basis: "epochs" | "batches" | "none"; n: number };

const median = (xs: number[]): number | null => {
  if (!xs.length) return null;
  const v = [...xs].sort((a, b) => a - b);
  const m = Math.floor(v.length / 2);
  return v.length % 2 ? v[m]! : (v[m - 1]! + v[m]!) / 2;
};

/** The median without the first value (the first epoch pays the warm-up); with one value, that one.
 * The same rule as the comparison against real runs (``measured_epoch_time_s``). */
export function medianWithoutFirst(xs: (number | null)[]): number | null {
  const v = xs.filter((x): x is number => x != null && x > 0);
  return median(v.length > 1 ? v.slice(1) : v);
}

/** Batch events used for the rate while no epoch has finished: the latest ones. */
export const RATE_WINDOW = 50;

/** Signed (predicted - measured) / measured, in percent. */
export function errorPct(predicted: number | null, measured: number | null): number | null {
  return predicted == null || measured == null || measured <= 0 ? null : ((predicted - measured) / measured) * 100;
}

/** ``max_memory_allocated`` in MiB to decimal GB, the unit of the predictor's memory. */
export const mibToGb = (mib: number): number => (mib * 1024 * 1024) / 1e9;

export function compareRows(s: ConsoleState, p: Prediction): CompareRow[] {
  const epochs = s.epochPace;
  const row = (kind: CompareKind, predicted: number | null, measured: number | null, basis: CompareRow["basis"], n: number): CompareRow => ({
    kind,
    predicted,
    measured,
    errorPct: errorPct(predicted, measured),
    basis: measured == null ? "none" : basis,
    n: measured == null ? 0 : n,
  });
  const seconds = epochs.map((e) => e.seconds);
  const timed = seconds.filter((x) => x != null && x > 0).length;
  const out = [row("epoch", p.epochS, medianWithoutFirst(seconds), "epochs", timed)];
  const rates = epochs.map((e) => e.rate);
  const rated = rates.filter((x) => x != null && x > 0).length;
  if (rated) out.push(row("rate", p.rate, medianWithoutFirst(rates), "epochs", rated));
  else {
    const recent = s.batches.points.slice(-RATE_WINDOW).map((b) => b.rate).filter((x): x is number => x != null && x > 0);
    out.push(row("rate", p.rate, median(recent), "batches", recent.length));
  }
  const peaks = epochs.map((e) => e.peakAllocMb).filter((x): x is number => x != null);
  out.push(row("memory", p.vramGb, peaks.length ? mibToGb(Math.max(...peaks)) : null, "epochs", peaks.length));
  return out;
}
