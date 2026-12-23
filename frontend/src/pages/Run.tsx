import { useQuery } from "@tanstack/react-query";
import { Link, NavLink, Outlet, useLocation, useParams } from "react-router-dom";
import { Page } from "../components/Layout";
import { RelaunchLink } from "../components/launch/common";
import { useT } from "../i18n";
import type { MessageKey } from "../i18n/en";
import { EmptyState, StateText, TAB, TAB_OFF, TAB_ON, toneOf } from "../components/ui/primitives";
import { ApiError, api, type RunDetail } from "../lib/api";
import { liveInterval, liveText } from "../lib/live";
import { runHeading } from "../lib/names";
import { useStickyHeight } from "../lib/stickyHooks";
import { splitTitle } from "../lib/runs";
import { cn } from "../lib/utils";

/** The run's own bar (title, state, tabs) and the page under it: ``/runs/:id`` is the Overview,
 * then ``/console`` (the run live), ``/training``, ``/errors``, ``/inside`` (Inside the model) and ``/log``. */
export function RunPage() {
  const { id = "" } = useParams();
  const t = useT();
  const { data, error, isPending } = useQuery({
    queryKey: ["run", id],
    queryFn: () => api.run(id),
    // While the run trains the page asks again every few seconds; the last answer (finished) stops it.
    refetchInterval: (q) => liveInterval(q.state.data?.run.state),
    retry: (count, e) => !(e instanceof ApiError && e.status === 404) && count < 2,
  });

  if (isPending) {
    return (
      <Page>
        <p className="text-ink-2">{t("run.loading")}</p>
      </Page>
    );
  }
  if (error) {
    return (
      <Page className="flex flex-col gap-3">
        <EmptyState>
          {error instanceof ApiError && error.status === 404 ? t("run.notFound") : error.message}
        </EmptyState>
        <Link to="/runs" className="w-fit">
          {t("run.back")}
        </Link>
      </Page>
    );
  }
  return <RunBar detail={data} />;
}

/** "Live" with where the run is: shown only while it trains, and the pages refresh on their own. */
function LiveBadge({ text }: { text: string }) {
  const t = useT();
  return (
    <span className="inline-flex items-center gap-2 text-ui text-ink-2">
      <span className="font-medium text-ink">{t("run.live")}</span>
      {text && <span>{text}</span>}
    </span>
  );
}

const TABS: { to: string; label: MessageKey; end: boolean }[] = [
  { to: "", label: "run.tab.overview", end: true },
  { to: "console", label: "run.tab.console", end: false },
  { to: "training", label: "run.tab.training", end: false },
  { to: "errors", label: "run.tab.errors", end: false },
  { to: "inside", label: "run.tab.inside", end: false },
  { to: "log", label: "run.tab.log", end: false },
];

function RunBar({ detail }: { detail: RunDetail }) {
  const t = useT();
  const { run } = detail;
  const { details } = splitTitle(run.title);
  // The console follows a run while it trains; its link stays if somebody is on it when the run ends.
  const onConsole = useLocation().pathname.endsWith("/console");
  const tabs = TABS.filter((x) => x.to !== "console" || onConsole || run.state === "running");
  const bar = useStickyHeight<HTMLDivElement>("run-bar-h");
  return (
    <>
      {/* Sticky under the main bar from ``sm`` up; its height reaches the CSS as --run-bar-h. */}
      <div ref={bar} className="z-20 border-b border-rule bg-page sm:sticky sm:top-[var(--nav-h)]">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2 page-w pt-2.5">
          <div className="flex min-w-0 flex-wrap items-center gap-x-1.5 text-sm">
            <Link to="/runs" className="text-ink-2 hover:text-ink">
              {t("nav.runs")}
            </Link>
            <span aria-hidden className="text-ink-2">/</span>
            <span className="font-medium [overflow-wrap:anywhere]">{runHeading(run.model, run.dataset)}</span>
            {details && <span className="ml-1.5 text-ui text-ink-2">{details}</span>}
          </div>
          {run.state !== "completed" && <StateText tone={toneOf(run.tone)}>{run.state_label}</StateText>}
          {run.state === "running" && <LiveBadge text={liveText(detail.live)} />}
          <span aria-hidden className="basis-full max-xl:hidden xl:order-1" />
          <span className="ml-auto">
            <RelaunchLink kind="run" id={run.id} />
          </span>
          <nav aria-label={t("run.pages")} className="-mb-px flex min-w-0 xl:order-2 gap-6 overflow-x-auto max-xl:basis-full">
            {tabs.map(({ to, label, end }) => (
              <NavLink
                key={label}
                to={to}
                end={end}
                className={({ isActive }) =>
                  cn(TAB, isActive ? TAB_ON : TAB_OFF)
                }
              >
                {t(label)}
              </NavLink>
            ))}
          </nav>
          {/* On a wide screen the "On this page" links share this row (SectionNav). */}
          <div id="run-bar-end" className="order-3 ml-auto max-xl:hidden" />
        </div>
      </div>
      <Outlet context={detail} />
    </>
  );
}
