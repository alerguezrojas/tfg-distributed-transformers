import { useQuery } from "@tanstack/react-query";
import { ArrowDownToLine, ArrowUpToLine, ChevronDown, ChevronUp, Download } from "lucide-react";
import { Fragment, useEffect, useMemo, useRef, useState, type ButtonHTMLAttributes } from "react";
import { useT } from "../../i18n";
import { api, type RunLog } from "../../lib/api";
import { saveText } from "../../lib/download";
import { fmtInt } from "../../lib/format";
import { filterLines, linesText, logSummary, matchPositions, nextIssue, splitMatches, stepWrap } from "../../lib/log";
import { useLiveMs } from "../../lib/live";
import { useStoredFlag } from "../../lib/storedFlag";
import { cn } from "../../lib/utils";
import { Notice, queryStatus } from "../inside/common";
import { Button, Check, Input, NoteList, Panel } from "../ui/primitives";

const FIRST_LINES = 5000;
const MORE_LINES = 20000;

/** The run's training log: the last lines the API sends, a find box that marks the matches (with
 * previous and next, or keeps only the lines that match), jumps to the start, the end and the
 * warnings and errors, line wrapping, and a download of what is on screen. While the run trains the box follows
 * the end of the log, unless the reader has scrolled up. */
export function LogView({ runId }: { runId: string }) {
  const t = useT();
  const [limit, setLimit] = useState(FIRST_LINES);
  const [term, setTerm] = useState("");
  const live = useLiveMs(runId);
  const q = useQuery({
    queryKey: ["log", runId, limit],
    queryFn: () => api.log(runId, limit),
    refetchInterval: live,
    placeholderData: (prev) => prev,
  });
  const status = queryStatus(q, t("log.what"));
  if (status || !q.data) return status;
  const log = q.data;
  if (!log.available) return <Notice>{log.note || t("log.unavailable")}</Notice>;
  return (
    <div className="flex flex-col gap-4">
      {log.n_anomalies > 0 && <Anomalies log={log} />}
      <Lines log={log} term={term} onTerm={setTerm} following={live !== false} onMore={log.truncated && limit < MORE_LINES ? () => setLimit(MORE_LINES) : undefined} />
    </div>
  );
}

function Anomalies({ log }: { log: RunLog }) {
  const t = useT();
  const more = log.n_anomalies - log.anomalies.length;
  return (
    <div className="flex flex-col gap-3">
      <NoteList
        items={[{ level: "warn", text: t(log.n_anomalies === 1 ? "log.anomaly1" : "log.anomalyN", { n: fmtInt(log.n_anomalies) }) }]}
      />
      <pre className="m-0 overflow-x-auto rounded-2xl bg-surface-2 px-5 py-4 text-[13px] leading-5 break-words whitespace-pre-wrap">
        {log.anomalies.join("\n")}
        {more > 0 && `\n${t("log.more", { n: fmtInt(more) })}`}
      </pre>
    </div>
  );
}

function Lines({ log, term, onTerm, following, onMore }: { log: RunLog; term: string; onTerm: (t: string) => void; following: boolean; onMore?: () => void }) {
  const t = useT();
  const [only, setOnly] = useState(false); // keep only the lines that match, instead of marking them
  const [wrap, setWrap] = useStoredFlag("log.wrap", true);
  const [cur, setCur] = useState(-1); // the match the reader is on (position among the matches)
  const [issue, setIssue] = useState(-1); // the last warning or error the reader jumped to
  const shown = useMemo(() => (only ? filterLines(log, term) : filterLines(log, "")), [log, term, only]);
  const matches = useMemo(() => matchPositions(shown, term), [shown, term]);
  const box = useRef<HTMLDivElement>(null);
  const atEnd = useRef(true);
  const hasIssues = useMemo(() => nextIssue(shown, -1, 1) >= 0, [shown]);
  // Follow the end while the run trains (and on first load), unless the reader scrolled up.
  useEffect(() => {
    const el = box.current;
    if (el && atEnd.current) el.scrollTop = el.scrollHeight;
  }, [shown, following]);
  const onScroll = () => {
    const el = box.current;
    if (el) atEnd.current = el.scrollHeight - el.scrollTop - el.clientHeight < 24;
  };
  const scrollToLine = (pos: number) => {
    const el = box.current;
    const row = el?.querySelector<HTMLElement>(`[data-pos="${pos}"]`);
    if (!el || !row) return;
    const at = row.getBoundingClientRect().top - el.getBoundingClientRect().top;
    el.scrollTop += at - el.clientHeight / 2;
  };
  const goToMatch = (dir: 1 | -1) => {
    const next = stepWrap(cur, matches.length, dir);
    setCur(next);
    if (next >= 0) scrollToLine(matches[next]!);
  };
  const goToIssue = (dir: 1 | -1) => {
    const at = nextIssue(shown, issue, dir);
    if (at < 0) return;
    setIssue(at);
    scrollToLine(at);
  };
  const changeTerm = (value: string) => {
    onTerm(value);
    // Typing jumps to the first match, as a find box does.
    const found = matchPositions(shown, value);
    setCur(found.length ? 0 : -1);
    if (found.length && !only) scrollToLine(found[0]!);
  };
  const jump = (to: "top" | "end") => {
    const el = box.current;
    if (el) el.scrollTop = to === "top" ? 0 : el.scrollHeight;
  };
  const whole = !(only && term.trim()) && !log.truncated;
  const download = () => {
    const name = whole ? log.name : log.name.replace(/(\.[^.]+)?$/, only && term.trim() ? "-filtered.txt" : "-tail.txt");
    saveText(name, linesText(shown), "text/plain");
  };
  const width = String(log.first_line + log.lines.length - 1).length;
  const marked = term.trim() ? (cur >= 0 ? matches[cur] : -1) : -1;

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
        <Input
          type="search"
          value={term}
          onChange={(e) => changeTerm(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              e.preventDefault();
              goToMatch(e.shiftKey ? -1 : 1);
            }
          }}
          placeholder={t("log.find")}
          aria-label={t("log.find")}
          className="w-full sm:w-64"
        />
        <div className="flex items-center gap-1">
          <IconButton label={t("log.findPrev")} onClick={() => goToMatch(-1)} disabled={matches.length === 0}>
            <ChevronUp aria-hidden size={16} strokeWidth={1.8} />
          </IconButton>
          <IconButton label={t("log.findNext")} onClick={() => goToMatch(1)} disabled={matches.length === 0}>
            <ChevronDown aria-hidden size={16} strokeWidth={1.8} />
          </IconButton>
        </div>
        <p className="m-0 min-w-24 text-ui text-ink-2" aria-live="polite">
          {term.trim() ? (matches.length ? t("log.findCount", { n: cur < 0 ? "-" : fmtInt(cur + 1), total: fmtInt(matches.length) }) : t("log.findNone")) : ""}
        </p>
        <Check label={t("log.onlyMatches")} checked={only} onChange={(e) => {
          setOnly(e.target.checked);
          setIssue(-1);
        }} />
        <p className="m-0 ml-auto text-ui text-ink-2" aria-live="polite">{logSummary(log, shown.length, only ? term : "")}</p>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <IconButton label={t("log.top")} onClick={() => jump("top")}>
          <ArrowUpToLine aria-hidden size={16} strokeWidth={1.8} />
        </IconButton>
        <IconButton label={t("log.end")} onClick={() => jump("end")}>
          <ArrowDownToLine aria-hidden size={16} strokeWidth={1.8} />
        </IconButton>
        <span className="mx-1 h-5 w-px bg-rule" aria-hidden />
        <Button type="button" onClick={() => goToIssue(-1)} disabled={!hasIssues} title={hasIssues ? undefined : t("log.noIssues")}>
          <ChevronUp aria-hidden size={14} strokeWidth={1.8} />
          {t("log.prevIssue")}
        </Button>
        <Button type="button" onClick={() => goToIssue(1)} disabled={!hasIssues} title={hasIssues ? undefined : t("log.noIssues")}>
          <ChevronDown aria-hidden size={14} strokeWidth={1.8} />
          {t("log.nextIssue")}
        </Button>
        <Check label={t("log.wrap")} checked={wrap} onChange={(e) => setWrap(e.target.checked)} className="ml-2" />
        <div className="ml-auto flex flex-wrap gap-2">
          {onMore && (
            <Button type="button" onClick={onMore}>
              {t("log.loadMore", { n: fmtInt(MORE_LINES) })}
            </Button>
          )}
          <Button type="button" onClick={download} disabled={shown.length === 0}>
            <Download aria-hidden size={14} strokeWidth={1.6} />
            {whole ? t("log.download") : t("log.downloadShown")}
          </Button>
        </div>
      </div>
      {log.truncated && (
        <p className="m-0 text-ui text-ink-2">
          {t("log.truncated", {
            total: fmtInt(log.total_lines),
            kb: (log.size_bytes / 1024).toFixed(0),
            n: fmtInt(log.lines.length),
            first: fmtInt(log.first_line),
          })}
        </p>
      )}
      <Panel className="overflow-hidden">
        {/* The one scroll box of the page that is allowed (a long list): as tall as the screen leaves. */}
        <div
          ref={box}
          onScroll={onScroll}
          tabIndex={0}
          role="region"
          aria-label={t("log.region")}
          className="h-[max(20rem,calc(100vh-var(--sticky-top)-11rem))] overflow-auto px-4 py-3 sm:px-6"
        >
          {shown.length === 0 ? (
            <p className="m-0 text-ui text-ink-2">{log.lines.length === 0 ? t("log.empty") : t("log.noMatch")}</p>
          ) : (
            <div role="log" aria-label={t("log.training")} className={cn("m-0 font-mono text-[13px] leading-5", wrap ? "w-full" : "w-max min-w-full")}>
              {shown.map((l, pos) => (
                <div key={l.n} data-pos={pos} className={cn("flex gap-4", (pos === marked || pos === issue) && "-mx-2 rounded-sm bg-accent-soft px-2")}>
                  <span aria-hidden className="shrink-0 text-right text-ink-2 select-none" style={{ minWidth: `${width}ch` }}>
                    {l.n}
                  </span>
                  <span className={cn("min-w-0", wrap ? "break-all whitespace-pre-wrap" : "whitespace-pre")}>
                    {splitMatches(l.text, term).map((p, i) => (
                      <Fragment key={i}>{p.hit ? <mark className={cn("rounded-sm px-0.5 text-ink", pos === marked ? "bg-warning-soft outline outline-1 outline-warning" : "bg-accent-soft")}>{p.text}</mark> : p.text}</Fragment>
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

function IconButton({ label, children, ...p }: { label: string } & ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      className="inline-flex size-9 cursor-pointer items-center justify-center rounded-control border border-rule-strong bg-surface text-ink hover:bg-surface-2 disabled:cursor-not-allowed disabled:opacity-50"
      {...p}
    >
      {children}
    </button>
  );
}
