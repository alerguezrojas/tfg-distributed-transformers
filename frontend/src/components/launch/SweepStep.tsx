import { useMutation, useQuery, useQueryClient, keepPreviousData } from "@tanstack/react-query";
import { useId, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { useT, type TFunction } from "../../i18n";
import type { MessageKey } from "../../i18n/en";
import { api, type LaunchForm, type LaunchOptions, type SweepCheck } from "../../lib/api";
import { useDebounced } from "../../lib/debounce";
import { fmtInt } from "../../lib/format";
import { newKey, type FormState } from "../../lib/launch";
import { MAX_VALUES, MIN_VALUES, exampleOf, splitValues, sweepKeys } from "../../lib/sweep";
import { cn, fmtDuration } from "../../lib/utils";
import { Button, Input, Panel, Select, TD, TH, Titled } from "../ui/primitives";

const FIELD_LABEL: Record<string, MessageKey> = { seed: "launch.seed", model: "launch.model", batch_size: "launch.batch", precision: "launch.precision", epochs: "launch.epochs" };

/** The setting with the name it has in the form; the config keys are written as they are. */
export function settingName(key: string, t: TFunction): string {
  const label = FIELD_LABEL[key];
  return label ? t(label) : key;
}

/** What the person asked to vary: no key means a single training. */
export interface SweepState {
  key: string;
  text: string;
}
export const NO_SWEEP: SweepState = { key: "", text: "" };

/** Last step of the form: the setting that changes and its values. */
export function SweepStep({ options, form, sweep, onChange }: { options: LaunchOptions; form: FormState; sweep: SweepState; onChange: (next: SweepState) => void }) {
  const t = useT();
  const id = useId();
  return (
    <div role="group" aria-labelledby={id} className="panel">
      <div id={id} className="px-5 pt-4">
        <Titled title={t("sweep.step")} help={t("sweep.stepLead")} className="text-base font-semibold" />
      </div>
      <div className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,230px),1fr))] gap-x-5 gap-y-4 px-5 pt-3 pb-5 text-ui">
        <label className="flex min-w-0 flex-col gap-1">
          <span className="text-ink-2">{t("sweep.key")}</span>
          <Select value={sweep.key} onChange={(e) => onChange({ key: e.target.value, text: "" })}>
            <option value="">{t("sweep.none")}</option>
            {sweepKeys(options, form).map((k) => (
              <option key={k} value={k}>
                {settingName(k, t)}
              </option>
            ))}
          </Select>
        </label>
        {sweep.key && (
          <div className="flex min-w-0 flex-col gap-1">
            <label className="flex min-w-0 flex-col gap-1">
              <span className="text-ink-2">{t("sweep.values")}</span>
              <Input value={sweep.text} onChange={(e) => onChange({ ...sweep, text: e.target.value })} aria-describedby={`${id}-hint`} autoComplete="off" spellCheck={false} />
            </label>
            <span id={`${id}-hint`} className="text-xs text-ink-2">
              {t("sweep.valuesHint", { a: MIN_VALUES, b: MAX_VALUES, example: exampleOf(sweep.key) })}
            </span>
          </div>
        )}
      </div>
    </div>
  );
}

/** The right column while a setting varies: what each value would take, and the button that queues
 * them all. */
export function SweepPanel({ form, sweep, invalid, readOnly, locked }: { form: LaunchForm; sweep: SweepState; invalid: boolean; readOnly: boolean; locked: boolean }) {
  const t = useT();
  const client = useQueryClient();
  const values = splitValues(sweep.text);
  const enough = values.length >= MIN_VALUES;
  const json = JSON.stringify({ form, key: sweep.key, values });
  const settled = useDebounced(json, 300);
  const check = useQuery({
    queryKey: ["sweep-check", settled],
    queryFn: () => api.sweepCheck(JSON.parse(settled)),
    enabled: !invalid && enough,
    placeholderData: keepPreviousData,
    staleTime: 0,
    gcTime: 30_000,
    retry: false,
  });
  const stale = settled !== json || check.isFetching;
  const [asking, setAsking] = useState<string | null>(null); // the sweep whose warnings are being confirmed
  const attempt = useRef<{ json: string; key: string } | null>(null);
  const add = useMutation({
    mutationFn: ({ sent, confirm }: { sent: string; confirm: boolean }) => {
      // One key per distinct sweep: pressing again after an error does not queue it twice.
      if (attempt.current?.json !== sent) attempt.current = { json: sent, key: newKey() };
      return api.sweepAdd({ ...JSON.parse(sent), idempotency_key: attempt.current.key, confirm_warnings: confirm });
    },
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ["queue"] });
      void client.invalidateQueries({ queryKey: ["sweeps"] });
    },
  });
  const done = add.isSuccess && add.variables.sent === json;
  const data = enough && !invalid ? check.data : undefined;
  const warnings = data?.warnings ?? [];
  const confirming = asking === json && warnings.length > 0;
  const can = !!data?.can_queue && !stale && !readOnly && !locked && !add.isPending && !done;
  const why = readOnly ? t("launch.why.readOnly") : locked ? t("launch.why.locked") : invalid ? t("launch.why.invalid") : !enough ? t("sweep.type", { n: MIN_VALUES }) : "";
  const go = () => {
    if (warnings.length > 0 && !confirming) return setAsking(json);
    setAsking(null);
    add.mutate({ sent: json, confirm: warnings.length > 0 });
  };
  return (
    <Panel className="flex flex-col gap-4 p-4" aria-busy={stale || undefined}>
      <h2 className="m-0 text-base font-semibold">{t("sweep.before")}</h2>
      {check.error && <p role="alert" className="m-0 text-ui text-critical">{t("launch.checkError", { message: check.error.message })}</p>}
      {data?.problem && <p role="alert" className="m-0 text-ui text-critical">{data.problem}</p>}
      {data && data.items.length > 0 && <Values check={data} name={settingName(sweep.key, t)} />}
      {stale && data && <p role="status" className="m-0 text-xs text-ink-2">{t("launch.updating")}</p>}
      {confirming && (
        <div role="alertdialog" aria-label={t("sweep.confirm")} className="flex flex-col gap-3 rounded-control bg-warning-soft px-4 py-3">
          <p className="m-0 text-ui font-medium">{t("sweep.confirm")}</p>
          <ul className="m-0 flex list-disc flex-col gap-1 pl-5 text-ui">
            {warnings.map((w) => (
              <li key={w}>{w}</li>
            ))}
          </ul>
          <div className="flex flex-wrap gap-2">
            <Button primary type="button" disabled={!can} onClick={go}>{t("launch.queue.confirmGo")}</Button>
            <Button type="button" onClick={() => setAsking(null)}>{t("common.cancel")}</Button>
          </div>
        </div>
      )}
      {add.error && <p role="alert" className="m-0 text-ui text-critical">{t("sweep.error", { message: add.error.message })}</p>}
      {done && (
        <p role="status" className="m-0 text-ui">
          {t("sweep.added", { n: values.length })} <Link to="/live#sweeps">{t("sweep.see")}</Link>
        </p>
      )}
      <Button primary type="button" disabled={!can || confirming} onClick={go} className="justify-center">
        {add.isPending ? t("launch.queue.adding") : enough ? t("sweep.add", { n: values.length }) : t("sweep.addNone")}
      </Button>
      {why && <p className="m-0 text-xs text-ink-2">{why}</p>}
    </Panel>
  );
}

function Values({ check, name }: { check: SweepCheck; name: string }) {
  const t = useT();
  return (
    <div className="flex flex-col gap-2">
      <table className="w-full border-collapse text-ui">
        <thead>
          <tr>
            <th className={cn(TH, "static bg-transparent whitespace-normal")}>{name}</th>
            <th className={cn(TH, "static bg-transparent text-right")}>{t("sweep.time")}</th>
            <th className={cn(TH, "static bg-transparent pr-0 text-right")}>{t("sweep.memory")}</th>
          </tr>
        </thead>
        <tbody>
          {check.items.map(({ value, estimate: e, problems }) => (
            <tr key={value} className="group">
              <th scope="row" className={cn(TD, "text-left font-medium [overflow-wrap:anywhere]")}>
                {value}
                {problems.map((p) => (
                  <span key={p} className="block text-xs font-normal text-critical">{p}</span>
                ))}
                {!problems.length && e.skipped && <span className="block text-xs font-normal text-ink-2">{e.skipped}</span>}
              </th>
              <td className={cn(TD, "tnum text-right whitespace-nowrap")}>{e.skipped ? "-" : fmtDuration(e.total_s)}</td>
              <td className={cn(TD, "tnum pr-0 text-right whitespace-nowrap")}>
                {e.skipped ? "-" : `${fmtInt(e.vram_gb, 1)} GB`}
                {!e.skipped && !e.fits && <span className="block text-xs text-critical">{t("sweep.noFit")}</span>}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="m-0 text-ui text-ink-2">{check.total_s != null ? t("sweep.total", { time: fmtDuration(check.total_s) }) : t("sweep.noTotal")}</p>
    </div>
  );
}
