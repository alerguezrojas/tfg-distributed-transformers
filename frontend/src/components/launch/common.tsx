import { AlertOctagon, AlertTriangle, CircleCheck, Copy } from "lucide-react";
import { useId, useState, type InputHTMLAttributes } from "react";
import { Link } from "react-router-dom";
import { useT } from "../../i18n";
import type { CheckItem, JobRow } from "../../lib/api";
import { JOB_TONE, relaunchPath, type From } from "../../lib/launch";
import { cn } from "../../lib/utils";
import { fmtDateTime } from "../../lib/format";
import { Button, Input, StatePill, type Tone } from "../ui/primitives";

/** A numeric text box: it keeps what is typed and flags what is not a whole number. */
export function WholeInput({ label, hint, value, onChange, disabled, placeholder, invalid, changed, ...rest }: {
  label: string;
  hint?: string;
  value: string;
  onChange: (v: string) => void;
  invalid?: boolean;
  /** Differs from the run being relaunched. */
  changed?: boolean;
} & Omit<InputHTMLAttributes<HTMLInputElement>, "value" | "onChange">) {
  const t = useT();
  const hintId = useId();
  const note = invalid ? t("launch.wholeNumber") : hint;
  return (
    <div className={cn("flex min-w-0 flex-col gap-1 text-ui", changed && "border-l-2 border-accent pl-2.5")} data-changed={changed || undefined}>
      <label className="flex min-w-0 flex-col gap-1">
        <span className={cn("text-ink-2", disabled && "opacity-60")}>{label}</span>
        <Input
          {...rest}
          inputMode="numeric"
          value={value}
          placeholder={placeholder}
          disabled={disabled}
          aria-invalid={invalid || undefined}
          aria-describedby={note ? hintId : undefined}
          onChange={(e) => onChange(e.target.value)}
          className={cn("w-full", invalid && "border-critical")}
        />
      </label>
      {note && (
        <span id={hintId} className={cn("text-xs", invalid ? "text-critical" : "text-ink-2")}>
          {note}
        </span>
      )}
    </div>
  );
}

const ICON = { ok: CircleCheck, warn: AlertTriangle, error: AlertOctagon } as const;
const ICON_CLASS = { ok: "text-good", warn: "text-warning", error: "text-critical" } as const;
const ICON_LABEL = { ok: "level.ok", warn: "level.warning", error: "level.critical" } as const;

/** One preflight check: level icon, name and detail. */
export function CheckRow({ item }: { item: CheckItem }) {
  const t = useT();
  const Icon = ICON[item.level];
  return (
    <li className="flex items-start gap-2.5 py-1.5">
      <Icon role="img" aria-label={t(ICON_LABEL[item.level])} size={18} strokeWidth={1.6} className={cn("mt-0.5 shrink-0", ICON_CLASS[item.level])} />
      <span className="min-w-0 text-ui">
        <span className="font-medium">{item.label}</span>
        <span className="block text-ink-2 [overflow-wrap:anywhere]">{item.detail}</span>
      </span>
    </li>
  );
}

/** The exact command in a box that scrolls sideways, with a copy button. */
export function CommandBox({ text }: { text: string }) {
  const t = useT();
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      setCopied(false); // no clipboard (plain http, old browser): the text is selectable
    }
  };
  return (
    <div className="flex flex-col gap-2">
      <pre
        tabIndex={0}
        aria-label={t("launch.command")}
        className="m-0 overflow-x-auto rounded-[2px] bg-surface-2 px-3 py-2.5 font-mono text-xs leading-5 break-all whitespace-pre-wrap"
      >
        {text}
      </pre>
      <div className="flex items-center gap-3">
        <Button type="button" onClick={copy}>
          <Copy aria-hidden size={14} strokeWidth={1.8} />
          {t("launch.copy")}
        </Button>
        <span role="status" className="text-xs text-ink-2">
          {copied ? t("launch.copied") : ""}
        </span>
      </div>
    </div>
  );
}

const STATUS_LABEL = {
  running: "launch.status.running",
  finished: "launch.status.finished",
  failed: "launch.status.failed",
  unknown: "launch.status.unknown",
} as const;

export function jobTone(status: string): Tone {
  return JOB_TONE[status as keyof typeof JOB_TONE] ?? "neutral";
}

export function JobStatus({ status }: { status: string }) {
  const t = useT();
  const key = STATUS_LABEL[status as keyof typeof STATUS_LABEL] ?? STATUS_LABEL.unknown;
  return <StatePill tone={jobTone(status)}>{t(key)}</StatePill>;
}

export function startedText(job: Pick<JobRow, "started">): string {
  return fmtDateTime(new Date(job.started * 1000));
}

/** The link to the run of a job (live while it trains), or why there is none yet. */
export function RunLink({ job, className }: { job: Pick<JobRow, "run_id" | "status">; className?: string }) {
  const t = useT();
  if (job.run_id) {
    return (
      <Link to={`/runs/${encodeURIComponent(job.run_id)}`} className={className}>
        {job.status === "running" ? t("launch.openRunLive") : t("launch.openRun")}
      </Link>
    );
  }
  return <span className={cn("text-ink-2", className)}>{job.status === "running" ? t("launch.runPending") : t("launch.noRun")}</span>;
}

/** "Relaunch with changes": opens Launch with the form filled from this run or job. */
export function RelaunchLink({ kind, id, className }: { kind: From["kind"]; id: string; className?: string }) {
  const t = useT();
  return (
    <Link to={relaunchPath(kind, id)} className={cn("inline-flex h-8 items-center rounded-button bg-action px-3.5 text-ui font-medium text-on-action no-underline hover:text-on-action hover:no-underline hover:opacity-90", className)}>
      {t("launch.relaunch")}
    </Link>
  );
}
