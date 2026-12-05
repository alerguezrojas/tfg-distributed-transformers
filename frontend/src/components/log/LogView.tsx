import { useQuery } from "@tanstack/react-query";
import { Download } from "lucide-react";
import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import { api, type RunLog } from "../../lib/api";
import { saveText } from "../../lib/download";
import { filterLines, linesText, logSummary, splitMatches } from "../../lib/log";
import { useLiveMs } from "../../lib/live";
import { Notice, queryStatus } from "../inside/common";
import { Button, Input, NoteList, Panel } from "../ui/primitives";

const FIRST_LINES = 5000;
const MORE_LINES = 20000;

/** The run's training log: the last lines the API sends, a text filter that keeps (and marks) the
 * lines that match, and a download of what is on screen. While the run trains the box follows
 * the end of the log, unless the reader has scrolled up. */
export function LogView({ runId }: { runId: string }) {
  const [limit, setLimit] = useState(FIRST_LINES);
  const [term, setTerm] = useState("");
  const live = useLiveMs(runId);
  const q = useQuery({
    queryKey: ["log", runId, limit],
    queryFn: () => api.log(runId, limit),
    refetchInterval: live,
    placeholderData: (prev) => prev,
  });
  const status = queryStatus(q, "the log");
  if (status || !q.data) return status;
  const log = q.data;
  if (!log.available) return <Notice>{log.note || "The log is not available."}</Notice>;
  return (
    <div className="flex flex-col gap-4">
      {log.n_anomalies > 0 && <Anomalies log={log} />}
      <Lines log={log} term={term} onTerm={setTerm} following={live !== false} onMore={log.truncated && limit < MORE_LINES ? () => setLimit(MORE_LINES) : undefined} />
    </div>
  );
}

function Anomalies({ log }: { log: RunLog }) {
  const more = log.n_anomalies - log.anomalies.length;
  return (
    <div className="flex flex-col gap-3">
      <NoteList
        items={[{ level: "warn", text: `${log.n_anomalies.toLocaleString("en-GB")} log ${log.n_anomalies === 1 ? "line reports" : "lines report"} an anomaly (exploding or vanishing gradients, dead units or out of memory).` }]}
      />
      <pre className="m-0 max-h-40 overflow-auto rounded-2xl bg-surface-2 px-5 py-4 text-[13px] leading-5 break-words whitespace-pre-wrap">
        {log.anomalies.join("\n")}
        {more > 0 && `\n... and ${more.toLocaleString("en-GB")} more`}
      </pre>
    </div>
  );
}

function Lines({ log, term, onTerm, following, onMore }: { log: RunLog; term: string; onTerm: (t: string) => void; following: boolean; onMore?: () => void }) {
  const shown = useMemo(() => filterLines(log, term), [log, term]);
  const box = useRef<HTMLDivElement>(null);
  const atEnd = useRef(true);
  // Follow the end while the run trains (and on first load), unless the reader scrolled up.
  useEffect(() => {
    const el = box.current;
    if (el && atEnd.current) el.scrollTop = el.scrollHeight;
  }, [shown, following]);
  const onScroll = () => {
    const el = box.current;
    if (el) atEnd.current = el.scrollHeight - el.scrollTop - el.clientHeight < 24;
  };
  const whole = !term.trim() && !log.truncated;
  const download = () => {
    const name = whole ? log.name : log.name.replace(/(\.[^.]+)?$/, term.trim() ? "-filtered.txt" : "-tail.txt");
    saveText(name, linesText(shown), "text/plain");
  };
  const width = String(log.first_line + log.lines.length - 1).length;

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <Input
          type="search"
          value={term}
          onChange={(e) => onTerm(e.target.value)}
          placeholder="Filter log lines"
          aria-label="Filter log lines"
          className="w-full sm:w-72"
        />
        <p className="m-0 text-ui text-ink-2" aria-live="polite">{logSummary(log, shown.length, term)}</p>
        <div className="ml-auto flex flex-wrap gap-2">
          {onMore && (
            <Button type="button" onClick={onMore}>
              Load up to {MORE_LINES.toLocaleString("en-GB")} lines
            </Button>
          )}
          <Button type="button" onClick={download} disabled={shown.length === 0}>
            <Download aria-hidden size={14} strokeWidth={1.6} />
            {whole ? "Download log" : "Download shown lines"}
          </Button>
        </div>
      </div>
      {log.truncated && (
        <p className="m-0 text-ui text-ink-2">
          The log has {log.total_lines.toLocaleString("en-GB")} lines ({(log.size_bytes / 1024).toFixed(0)} KB). Only the last{" "}
          {log.lines.length.toLocaleString("en-GB")} are shown, from line {log.first_line.toLocaleString("en-GB")}.
        </p>
      )}
      <Panel className="overflow-hidden">
        <div ref={box} onScroll={onScroll} tabIndex={0} role="region" aria-label="Log lines" className="max-h-[560px] overflow-auto px-4 py-3 sm:px-6">
          {shown.length === 0 ? (
            <p className="m-0 text-ui text-ink-2">{log.lines.length === 0 ? "The log is empty." : "No line matches the filter."}</p>
          ) : (
            <div role="log" aria-label="Training log" className="m-0 w-max min-w-full font-mono text-[13px] leading-5">
              {shown.map((l) => (
                <div key={l.n} className="flex gap-4">
                  <span aria-hidden className="shrink-0 text-right text-ink-2 select-none" style={{ minWidth: `${width}ch` }}>
                    {l.n}
                  </span>
                  <span className="whitespace-pre">
                    {splitMatches(l.text, term).map((p, i) => (
                      <Fragment key={i}>{p.hit ? <mark className="rounded-sm bg-accent-soft px-0.5 text-ink">{p.text}</mark> : p.text}</Fragment>
                    ))}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      </Panel>
    </div>
  );
}
