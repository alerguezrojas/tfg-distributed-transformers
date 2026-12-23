import { useOutletContext } from "react-router-dom";
import { Page } from "../components/Layout";
import { useT } from "../i18n";
import { Timeline } from "../components/console/Timeline";
import { ReportSection } from "../components/log/ReportSection";
import { LogView } from "../components/log/LogView";
import { SettingsTable } from "../components/log/SettingsTable";
import { PageTitle, Section } from "../components/ui/primitives";
import type { RunDetail } from "../lib/api";
import { useRunStream } from "../lib/consoleStream";

/** "Log": the report of the run, every setting and the command of the run, what happened epoch by epoch and the training
 * log itself. */
export function RunLog() {
  const detail = useOutletContext<RunDetail>();
  const t = useT();
  return (
    <Page className="flex flex-col gap-4">
      <PageTitle className="sr-only">{t("logpage.title")}</PageTitle>
      <ReportSection key={`report-${detail.run.id}`} runId={detail.run.id} />
      <Section title={t("logpage.settings")} description={t("logpage.settingsDesc")}>
        <SettingsTable detail={detail} />
      </Section>
      <RunTimeline key={detail.run.id} runId={detail.run.id} />
      <Section title={t("logpage.log")} description={t("logpage.logDesc")}>
        <LogView runId={detail.run.id} />
      </Section>
    </Page>
  );
}

/** The events of the run in order; an old run without them has only its log. */
function RunTimeline({ runId }: { runId: string }) {
  const t = useT();
  const { state } = useRunStream(runId);
  if (state.timeline.length === 0) return null;
  return (
    <Section title={t("console.timeline")} description={t("console.timelineDesc")}>
      <Timeline state={state} />
    </Section>
  );
}
