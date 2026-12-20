import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useMemo, useRef, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { Page } from "../components/Layout";
import { Notice } from "../components/inside/common";
import { BeforeLaunch } from "../components/launch/BeforeLaunch";
import { JobsList } from "../components/launch/JobsList";
import { LaunchFormView } from "../components/launch/LaunchFormView";
import { QueueSection } from "../components/launch/QueueSection";
import { RelaunchBanner } from "../components/launch/RelaunchBanner";
import { PageTitle } from "../components/ui/primitives";
import { useT } from "../i18n";
import { api, type LaunchOptions, type PrefillResult } from "../lib/api";
import { useFitsSticky } from "../lib/stickyHooks";
import { cn } from "../lib/utils";
import { applyPrefill, badNumbers, diffForm, initialForm, newKey, parseFrom, toBody, type FormState } from "../lib/launch";

/** The value after it has stayed the same for ``ms`` (each change of the form is a request). */
function useDebounced<T>(value: T, ms: number): T {
  const [seen, setSeen] = useState(value);
  useEffect(() => {
    const id = setTimeout(() => setSeen(value), ms);
    return () => clearTimeout(id);
  }, [value, ms]);
  return seen;
}

/** Launch: what to train, where, how and what to record, with the estimate and the checks beside
 * it. Launching opens the job; the job's page follows it and links to its run. ``?from=run:<id>``
 * (or ``job:<id>``) fills the form from an earlier run: "relaunch with changes". */
export function LaunchPage() {
  const t = useT();
  const from = parseFrom(useSearchParams()[0].get("from"));
  const options = useQuery({ queryKey: ["launch-options"], queryFn: api.launchOptions, staleTime: 10_000 });
  // Asked once: the form's starting point must not move under the person while they edit.
  const original = useQuery({
    queryKey: ["launch-prefill", from?.kind, from?.id],
    queryFn: () => api.prefill(from!),
    enabled: from != null,
    staleTime: Infinity,
    refetchOnWindowFocus: false,
    retry: false,
  });
  const waiting = from != null && original.isPending;
  return (
    <Page className="flex flex-col gap-8">
      <header className="flex flex-col gap-1.5">
        <PageTitle>{t("launch.title")}</PageTitle>
        <p className="m-0 max-w-2xl text-base text-ink-2">{t("launch.lead")}</p>
      </header>
      {options.isPending && <p className="text-ink-2">{t("launch.loading")}</p>}
      {options.data && waiting && <p className="text-ink-2">{t("launch.from.loading")}</p>}
      {original.error && <Notice>{t("launch.from.error", { message: original.error.message })}</Notice>}
      {options.error && <Notice>{t("launch.loadError", { message: options.error.message })}</Notice>}
      {options.data && !waiting && (options.data.configs.length === 0 ? <Notice>{t("launch.noConfigs")}</Notice> : <Launcher key={from ? `${from.kind}:${from.id}` : "new"} options={options.data} prefill={original.data} />)}
      {options.data && <QueueSection readOnly={options.data.read_only} locked={!options.data.read_only && options.data.write_locked} />}
      <JobsList />
    </Page>
  );
}

function Launcher({ options, prefill }: { options: LaunchOptions; prefill: PrefillResult | undefined }) {
  const t = useT();
  const navigate = useNavigate();
  const client = useQueryClient();
  const [form, setForm] = useState<FormState>(() => (prefill ? applyPrefill(options, prefill.form) : initialForm(options)));
  const [start] = useState(form); // what the form held when it opened: the diff is against it
  const changes = useMemo(() => (prefill ? diffForm(start, form) : []), [prefill, start, form]);
  const [confirming, setConfirming] = useState<"launch" | "queue" | null>(null);
  const [queued, setQueued] = useState<string | null>(null);
  const queueAttempt = useRef<{ json: string; key: string } | null>(null);
  const [fitRef, fits] = useFitsSticky<HTMLDivElement>();
  const attempt = useRef<{ json: string; key: string } | null>(null);
  const inFlight = useRef(false); // a second click before the first one rendered must not send again

  const invalid = badNumbers(form).length > 0;
  const body = useMemo(() => toBody(form, options), [form, options]);
  const json = JSON.stringify(body);
  const settled = useDebounced(json, 300);
  const check = useQuery({
    queryKey: ["launch-check", settled],
    queryFn: () => api.launchCheck(JSON.parse(settled)),
    enabled: !invalid && form.config !== "",
    placeholderData: keepPreviousData,
    staleTime: 0,
    gcTime: 30_000,
    retry: false,
  });
  const stale = settled !== json || check.isFetching;

  const launch = useMutation({
    mutationFn: (confirm: boolean) => {
      // One key per distinct form: pressing the button again with the same form is the same launch.
      if (attempt.current?.json !== json) attempt.current = { json, key: newKey() };
      return api.launch({ ...body, idempotency_key: attempt.current.key, confirm_warnings: confirm });
    },
    onError: () => {
      inFlight.current = false;
    },
    onSuccess: (r) => {
      void client.invalidateQueries({ queryKey: ["jobs"] });
      navigate(`/launch/jobs/${r.job.id}`);
    },
  });

  const enqueue = useMutation({
    mutationFn: (confirm: boolean) => {
      if (queueAttempt.current?.json !== json) queueAttempt.current = { json, key: newKey() };
      return api.queueAdd({ ...body, idempotency_key: queueAttempt.current.key, confirm_warnings: confirm });
    },
    onSuccess: (r) => {
      client.setQueryData(["queue"], r.queue);
      void client.invalidateQueries({ queryKey: ["queue"] });
      setQueued(r.item.position === 0 ? t("launch.queue.alreadyLeft") : t(r.worker_started ? "launch.queue.addedWorker" : "launch.queue.added", { n: r.item.position }));
    },
  });

  const onChange = (next: FormState) => {
    setConfirming(null);
    setQueued(null);
    launch.reset();
    enqueue.reset();
    setForm(next);
  };
  const onLaunch = () => {
    if (inFlight.current) return;
    if (check.data?.needs_confirmation && confirming !== "launch") {
      setConfirming("launch");
      return;
    }
    inFlight.current = true;
    launch.mutate(!!check.data?.needs_confirmation);
  };
  const onQueue = () => {
    if (enqueue.isPending) return;
    if (check.data?.queue_needs_confirmation && confirming !== "queue") {
      setConfirming("queue");
      return;
    }
    setConfirming(null);
    enqueue.mutate(!!check.data?.queue_needs_confirmation);
  };

  return (
    <>
      {options.read_only && <Notice>{t("launch.readOnly")}</Notice>}
      {!options.read_only && options.write_locked && <Notice>{t("launch.locked")}</Notice>}
      {prefill && <RelaunchBanner prefill={prefill} changes={changes} />}
      <div className="grid items-start gap-8 lg:grid-cols-[minmax(0,1fr)_400px]">
        <LaunchFormView options={options} form={form} onChange={onChange} changed={new Set(changes.map((c) => c.key))} preset={check.data?.logging ?? options.presets["basic"] ?? { monitor: false, trace: "simple", layers: [], fn: [], inspect: [] }} />
        {/* Sticky only while it fits under the bars: a taller block would hide its end. */}
        <div ref={fitRef} className={cn(fits && "lg:sticky lg:top-[calc(var(--sticky-top)+var(--sticky-gap))]")}>
          <BeforeLaunch
            check={check.data}
            error={check.error?.message ?? null}
            stale={stale}
            invalid={invalid}
            readOnly={options.read_only}
            locked={options.write_locked}
            epochs={body.epochs ?? null}
            confirming={confirming}
            launching={launch.isPending}
            launchError={launch.error?.message ?? null}
            onLaunch={onLaunch}
            onCancel={() => setConfirming(null)}
            onQueue={onQueue}
            queuing={enqueue.isPending}
            queueError={enqueue.error?.message ?? null}
            queued={queued}
          />
        </div>
      </div>
    </>
  );
}
