import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { useT } from "../../i18n";
import type { MessageKey } from "../../i18n/en";
import { api, type DiagnosisAnswer } from "../../lib/api";
import { useLiveMs } from "../../lib/live";
import { StateText, type Tone } from "../ui/primitives";
import { queryStatus } from "./common";

type Told = Exclude<DiagnosisAnswer["level"], "unknown">;
const STATE: Record<Told, [Tone, MessageKey]> = {
  bad: ["error", "diag.bad"],
  warn: ["warn", "diag.warn"],
  ok: ["ok", "diag.ok"],
};

/** Where the evidence of each answer is, from ``/runs/:id/``. */
const EVIDENCE: Record<DiagnosisAnswer["topic"], [string, MessageKey]> = {
  epochs: ["training", "diag.see.training"],
  memory: ["training", "diag.see.training"],
  stable: ["training", "diag.see.training"],
  classes: ["errors", "diag.see.errors"],
  network: ["inside?mode=bench&tab=alerts", "diag.see.layers"],
  speed: ["training?view=pace", "diag.see.pace"],
  test: ["errors", "diag.see.errors"],
};

/** What went well and what did not, one question at a time: the answer with the figures of this run,
 * what to do about it and where to look. What needs a look comes first. */
export function DiagnosisView({ runId }: { runId: string }) {
  const t = useT();
  const live = useLiveMs(runId);
  const q = useQuery({ queryKey: ["diagnosis", runId], queryFn: () => api.diagnosis(runId), refetchInterval: live });
  const status = queryStatus(q, t("diag.what"));
  if (status || !q.data) return status;
  const told = q.data.answers.filter((a) => a.level !== "unknown");
  const untold = q.data.answers.filter((a) => a.level === "unknown");
  const todo = told.filter((a) => a.level !== "ok").length;
  const head = told.length === 0 ? t("diag.empty") : todo === 0 ? t("diag.none") : t(todo === 1 ? "diag.one" : "diag.some", { n: todo });
  return (
    <div className="flex max-w-5xl flex-col gap-2">
      <h2 className="m-0 display text-2xl">{head}</h2>
      {told.length > 0 && (
        <ul aria-label={t("inside.section.diagnosis")} className="m-0 flex list-none flex-col p-0">
          {told.map((a) => (
            <Row key={a.topic} answer={a} runId={runId} />
          ))}
        </ul>
      )}
      {untold.length > 0 && (
        <section className="flex flex-col gap-3 border-t border-rule-soft pt-5">
          <h3 className="m-0 text-base font-semibold">{t("diag.untold")}</h3>
          <ul aria-label={t("diag.untold")} className="m-0 flex list-none flex-col gap-2.5 p-0 text-ui">
            {untold.map((a) => (
              <li key={a.topic} className="max-w-prose">
                <span className="font-medium">{a.question}</span> <span className="text-ink-2">{[a.text, a.advice].filter(Boolean).join(" ")}</span>
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}

function Row({ answer: a, runId }: { answer: DiagnosisAnswer; runId: string }) {
  const t = useT();
  const [tone, state] = STATE[a.level as Told];
  const [to, see] = EVIDENCE[a.topic];
  return (
    <li className="grid gap-x-8 gap-y-1.5 border-t border-rule-soft py-5 md:grid-cols-[minmax(0,17rem)_minmax(0,1fr)]">
      <div className="flex flex-col gap-0.5">
        <h3 className="m-0 text-base font-semibold">{a.question}</h3>
        <StateText tone={tone}>{t(state)}</StateText>
      </div>
      <div className="flex flex-col gap-1.5">
        <p className="m-0 max-w-prose text-base">{a.text}</p>
        {a.advice && (
          <p className="m-0 max-w-prose text-base text-ink-2">
            <span className="font-medium text-ink">{t("diag.do")}</span> {a.advice}
          </p>
        )}
        <Link to={`/runs/${runId}/${to}`} className="self-start text-ui">
          {t(see)}
        </Link>
      </div>
    </li>
  );
}
