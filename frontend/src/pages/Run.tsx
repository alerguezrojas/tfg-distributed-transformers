import { useQuery } from "@tanstack/react-query";
import { Link, NavLink, Outlet, useParams } from "react-router-dom";
import { Page } from "../components/Layout";
import { EmptyState, StatePill, toneOf } from "../components/ui/primitives";
import { ApiError, api, type RunDetail } from "../lib/api";
import { liveInterval, liveText } from "../lib/live";
import { runHeading } from "../lib/names";
import { splitTitle } from "../lib/runs";
import { cn } from "../lib/utils";

/** The run's own bar (title, state, tabs) and the page under it: ``/runs/:id`` is the Overview,
 * then ``/training``, ``/inside`` (Inside the model) and ``/log``. */
export function RunPage() {
  const { id = "" } = useParams();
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
        <p className="text-ink-2">Loading run...</p>
      </Page>
    );
  }
  if (error) {
    return (
      <Page className="flex flex-col gap-3">
        <EmptyState>
          {error instanceof ApiError && error.status === 404 ? "This run does not exist." : error.message}
        </EmptyState>
        <Link to="/runs" className="w-fit">
          Back to runs
        </Link>
      </Page>
    );
  }
  return <RunBar detail={data} />;
}

/** "Live" with where the run is: shown only while it trains, and the pages refresh on their own. */
function LiveBadge({ text }: { text: string }) {
  return (
    <span className="inline-flex items-center gap-2 text-ui text-ink-2">
      <span aria-hidden className="size-2 rounded-full bg-accent motion-safe:animate-pulse" />
      <span className="font-medium text-ink">Live</span>
      {text && <span>{text}</span>}
    </span>
  );
}

const TAB = "flex min-h-[44px] items-center border-b-2 text-ui";

function RunBar({ detail }: { detail: RunDetail }) {
  const { run } = detail;
  const { details } = splitTitle(run.title);
  return (
    <>
      <div className="border-b border-rule bg-surface">
        <div className="mx-auto flex min-h-14 max-w-[1200px] flex-wrap items-center gap-x-5 gap-y-1 px-4 py-2 md:px-6">
          <div className="min-w-0 text-[19px] leading-6 font-semibold tracking-[-0.01em] [overflow-wrap:anywhere]">
            {runHeading(run.model, run.dataset)}
            {details && <span className="ml-2.5 text-ui font-normal tracking-normal text-ink-2">{details}</span>}
          </div>
          <StatePill tone={toneOf(run.tone)}>{run.state_label}</StatePill>
          {run.state === "running" && <LiveBadge text={liveText(detail.live)} />}
          <nav aria-label="Run pages" className="ml-auto flex gap-6">
            {[
              { to: "", label: "Overview", end: true },
              { to: "training", label: "Training", end: false },
              { to: "errors", label: "Errors", end: false },
              { to: "inside", label: "Inside the model", end: false },
              { to: "log", label: "Log", end: false },
            ].map(({ to, label, end }) => (
              <NavLink
                key={label}
                to={to}
                end={end}
                className={({ isActive }) =>
                  cn(TAB, isActive ? "border-accent font-medium text-ink" : "border-transparent text-ink-2 hover:text-ink")
                }
              >
                {label}
              </NavLink>
            ))}
          </nav>
        </div>
      </div>
      <Outlet context={detail} />
    </>
  );
}
