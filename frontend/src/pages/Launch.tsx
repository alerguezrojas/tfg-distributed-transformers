import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Page } from "../components/Layout";
import { Notice } from "../components/inside/common";
import { BeforeLaunch } from "../components/launch/BeforeLaunch";
import { JobsList } from "../components/launch/JobsList";
import { LaunchFormView } from "../components/launch/LaunchFormView";
import { PageTitle } from "../components/ui/primitives";
import { useT } from "../i18n";
import { api, type LaunchOptions } from "../lib/api";
import { useFitsSticky } from "../lib/stickyHooks";
import { cn } from "../lib/utils";
import { badNumbers, initialForm, newKey, toBody, type FormState } from "../lib/launch";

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
 * it. Launching opens the job; the job's page follows it and links to its run. */
export function LaunchPage() {
  const t = useT();
  const options = useQuery({ queryKey: ["launch-options"], queryFn: api.launchOptions, staleTime: 10_000 });
  return (
    <Page className="flex flex-col gap-8">
      <header className="flex flex-col gap-1.5">
        <PageTitle>{t("launch.title")}</PageTitle>
        <p className="m-0 max-w-2xl text-base text-ink-2">{t("launch.lead")}</p>
      </header>
      {options.isPending && <p className="text-ink-2">{t("launch.loading")}</p>}
      {options.error && <Notice>{t("launch.loadError", { message: options.error.message })}</Notice>}
      {options.data && (options.data.configs.length === 0 ? <Notice>{t("launch.noConfigs")}</Notice> : <Launcher options={options.data} />)}
      <JobsList />
    </Page>
  );
}

function Launcher({ options }: { options: LaunchOptions }) {
  const t = useT();
  const navigate = useNavigate();
  const client = useQueryClient();
  const [form, setForm] = useState<FormState>(() => initialForm(options));
  const [confirming, setConfirming] = useState(false);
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

  const onChange = (next: FormState) => {
    setConfirming(false);
    launch.reset();
    setForm(next);
  };
  const onLaunch = () => {
    if (inFlight.current) return;
    if (check.data?.needs_confirmation && !confirming) {
      setConfirming(true);
      return;
    }
    inFlight.current = true;
    launch.mutate(!!check.data?.needs_confirmation);
  };

  return (
    <>
      {options.read_only && <Notice>{t("launch.readOnly")}</Notice>}
      {!options.read_only && options.write_locked && <Notice>{t("launch.locked")}</Notice>}
      <div className="grid items-start gap-8 lg:grid-cols-[minmax(0,1fr)_400px]">
        <LaunchFormView options={options} form={form} onChange={onChange} preset={check.data?.logging ?? options.presets["basic"] ?? { monitor: false, trace: "simple", layers: [], fn: [], inspect: [] }} />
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
            onCancel={() => setConfirming(false)}
          />
        </div>
      </div>
    </>
  );
}
