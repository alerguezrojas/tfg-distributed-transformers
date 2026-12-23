import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useId, useRef, useState } from "react";
import { useT } from "../../i18n";
import { api, type BenchmarkJob, type BenchmarkRequest, type LaunchForm, type LaunchOptions } from "../../lib/api";
import { benchProgress, benchStep, parseSizes } from "../../lib/benchmark";
import { modelName } from "../../lib/names";
import { fmtDuration } from "../../lib/utils";
import { useCanWrite } from "../explore/DownloadAction";
import { Notice } from "../inside/common";
import { Button, Check, Input, Panel, Select } from "../ui/primitives";
import { Block, Field } from "./common";

/** Options of a run that change what a step costs (``MEASURED`` in src/jobs/benchmarks.py). */
const MEASURED = ["model.img_size", "data.image_size", "training.grad_checkpointing", "training.grad_accum_steps"];

const PRECISIONS = ["fp32", "amp", "bf16", "tf32"];

/** Measure this machine: the form, how the benchmark in course goes and why the last one failed. A new
 * report opens by itself (``onReport``). */
export function Measure({ from = null, onReport }: { from?: string | null; onReport: (id: string) => void }) {
  const t = useT();
  const client = useQueryClient();
  const write = useCanWrite();
  const options = useQuery({ queryKey: ["launch-options"], queryFn: api.launchOptions, staleTime: 10_000 });
  const jobs = useQuery({
    queryKey: ["benchmark-jobs"],
    queryFn: api.benchmarkJobs,
    staleTime: 0,
    refetchInterval: (q) => (q.state.data?.[0]?.status === "running" ? 1500 : false),
  });
  const origin = useQuery({ queryKey: ["launch-prefill", "run", from], queryFn: () => api.prefill({ kind: "run", id: from! }), enabled: !!from, retry: false });
  const last = jobs.data?.[0];
  const running = last?.status === "running";

  const watched = useRef<string | null>(null);
  useEffect(() => {
    if (!last) return;
    if (last.status === "running") watched.current = last.id;
    else if (watched.current === last.id) {
      watched.current = null;
      if (last.report) {
        void client.invalidateQueries({ queryKey: ["benchmarks"] });
        onReport(last.report);
      }
    }
  }, [last, client, onReport]);

  return (
    <Block first title={t("bench.title")} note={t("bench.lead")}>
      {write.why && <Notice>{t(write.why === "readOnly" ? "bench.readOnly" : "bench.locked")}</Notice>}
      {running && <Course job={last} canStop={write.can} />}
      {/* Hidden, not gone, while it measures: what was typed is there for the next one. */}
      {options.data && options.data.configs.length > 0 && (
        <div hidden={running}>
          {origin.isLoading ? null : <Form options={options.data} from={origin.data?.form} canStart={write.can} />}
          {origin.data && <p className="m-0 pt-3 text-ui text-ink-2">{t("bench.fromRun", { run: origin.data.source.label })}</p>}
        </div>
      )}
      {last?.status === "failed" && !last.stopped && (
        <p role="alert" className="m-0 text-ui text-critical [overflow-wrap:anywhere]">
          {t("bench.failed", { error: last.error })}
        </p>
      )}
      {last?.stopped && <p className="m-0 text-ui text-ink-2">{t("bench.stopped")}</p>}
    </Block>
  );
}

function Form({ options, from, canStart }: { options: LaunchOptions; canStart: boolean; /** The setup of a run, to measure that one. */ from?: LaunchForm }) {
  const t = useT();
  const client = useQueryClient();
  const listId = useId();
  const [config, setConfig] = useState(options.configs.find((c) => c.path === from?.config)?.path ?? options.configs[0]!.path);
  const cfg = options.configs.find((c) => c.path === config) ?? options.configs[0]!;
  const [model, setModel] = useState(from?.model ?? cfg.model ?? "");
  const [sizes, setSizes] = useState(from ? String(from.batch_size ?? cfg.batch_size ?? 32) : "16, 32, 64");
  // A run without a precision trained in fp32, whatever the config is launched with today.
  const [precision, setPrecision] = useState((from ? from.precision : cfg.precision) || "fp32");
  const [compare, setCompare] = useState(false);
  const [tracing, setTracing] = useState(false);
  const [gpu, setGpu] = useState(options.gpus[0]?.index ?? 0);
  const batches = parseSizes(sizes);
  // They belong to the run's own config: with another one they would mean nothing.
  const overrides = config === from?.config ? Object.fromEntries(Object.entries(from.overrides ?? {}).filter(([k]) => MEASURED.includes(k))) : {};
  const changed = Object.entries(overrides).map(([k, v]) => `${k}=${v}`).join(", ");
  const start = useMutation({
    mutationFn: () => api.startBenchmark({ config, model: model.trim() || null, batch_sizes: batches!, precision: precision as BenchmarkRequest["precision"], compare_precision: compare, tracing, gpu, overrides }),
    onSuccess: () => void client.invalidateQueries({ queryKey: ["benchmark-jobs"] }),
  });
  const pickConfig = (path: string) => {
    const next = options.configs.find((c) => c.path === path);
    setConfig(path);
    setModel(next?.model ?? "");
    setPrecision(next?.precision || "fp32");
  };
  return (
    <Panel className="p-5">
      <form
        className="flex flex-col gap-4"
        onSubmit={(e) => {
          e.preventDefault();
          if (batches) start.mutate();
        }}
      >
        <div className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,190px),1fr))] items-start gap-x-5 gap-y-4">
          <Field label={t("bench.config")} hint={t("bench.configHint")}>
            <Select value={config} onChange={(e) => pickConfig(e.target.value)}>
              {options.configs.map((c) => (
                <option key={c.path} value={c.path}>
                  {c.label}
                </option>
              ))}
            </Select>
          </Field>
          <Field label={t("launch.model")}>
            <Input list={listId} value={model} onChange={(e) => setModel(e.target.value)} className="w-full" autoComplete="off" spellCheck={false} />
            <datalist id={listId}>
              {options.models.map((m) => (
                <option key={m} value={m} label={modelName(m)} />
              ))}
            </datalist>
          </Field>
          <Field label={t("bench.sizes")} hint={t(batches ? "bench.sizesHint" : "bench.sizesBad")}>
            <Input value={sizes} inputMode="numeric" aria-invalid={!batches || undefined} onChange={(e) => setSizes(e.target.value)} className="w-full" autoComplete="off" />
          </Field>
          <Field label={t("bench.precision")}>
            <Select value={precision} onChange={(e) => setPrecision(e.target.value)}>
              {PRECISIONS.map((p) => (
                <option key={p}>{p}</option>
              ))}
            </Select>
          </Field>
          {options.gpus.length > 1 && (
            <Field label="GPU">
              <Select value={gpu} onChange={(e) => setGpu(Number(e.target.value))}>
                {options.gpus.map((g) => (
                  <option key={g.index} value={g.index}>
                    {g.index}, {g.name}
                  </option>
                ))}
              </Select>
            </Field>
          )}
        </div>
        {changed && <p className="m-0 text-ui text-ink-2 [overflow-wrap:anywhere]">{t("bench.overrides", { o: changed })}</p>}
        <div className="flex flex-wrap items-center gap-x-6 gap-y-3">
          <Button primary type="submit" disabled={!canStart || !batches || start.isPending || options.gpus.length === 0}>
            {t("bench.start")}
          </Button>
          <Check label={t("bench.compare")} checked={compare} onChange={(e) => setCompare(e.target.checked)} />
          <Check label={t("bench.tracing")} checked={tracing} onChange={(e) => setTracing(e.target.checked)} />
        </div>
        {options.gpus.length === 0 && <p className="m-0 text-ui text-ink-2">{t("bench.noGpu")}</p>}
        {start.error && (
          <p role="alert" className="m-0 text-ui text-critical">
            {start.error.message}
          </p>
        )}
      </form>
    </Panel>
  );
}

/** The benchmark in course: what it measures now, how long it has been and the way to stop it. */
function Course({ job, canStop }: { job: BenchmarkJob; canStop: boolean }) {
  const t = useT();
  const client = useQueryClient();
  const stop = useMutation({ mutationFn: () => api.stopBenchmark(job.id), onSettled: () => void client.invalidateQueries({ queryKey: ["benchmark-jobs"] }) });
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(id);
  }, []);
  const share = Math.round(benchProgress(job) * 100);
  return (
    <Panel className="flex flex-col gap-3 p-5">
      <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1">
        <span className="font-medium">{t("bench.measuring", { model: job.model ? modelName(job.model) : job.config })}</span>
        <span className="tnum text-ui text-ink-2">{fmtDuration(Math.max(0, now / 1000 - job.started))}</span>
      </div>
      <div role="progressbar" aria-label={t("bench.progress")} aria-valuemin={0} aria-valuemax={100} aria-valuenow={share} className="h-1.5 bg-rule">
        <div className="h-full bg-accent" style={{ width: `${share}%` }} />
      </div>
      <div className="flex min-h-8 flex-wrap items-center justify-between gap-3">
        <span className="text-ui text-ink-2" role="status">
          {benchStep(job)}
        </span>
        {canStop && (
          <Button type="button" disabled={stop.isPending} onClick={() => stop.mutate()}>
            {t("bench.stop")}
          </Button>
        )}
      </div>
      {stop.error && <p role="alert" className="m-0 text-ui text-critical">{stop.error.message}</p>}
    </Panel>
  );
}
