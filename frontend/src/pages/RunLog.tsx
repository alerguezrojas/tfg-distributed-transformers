import { useOutletContext } from "react-router-dom";
import { Page } from "../components/Layout";
import { useT } from "../i18n";
import { LogView } from "../components/log/LogView";
import { SettingsTable } from "../components/log/SettingsTable";
import { PageHead, Section } from "../components/ui/primitives";
import type { RunDetail } from "../lib/api";

/** "Log": every setting and the command of the run, and the training log itself. */
export function RunLog() {
  const detail = useOutletContext<RunDetail>();
  const t = useT();
  return (
    <Page className="flex flex-col gap-4">
      <PageHead title={t("logpage.title")} help={t("logpage.lead")} />
      <Section title={t("logpage.settings")} description={t("logpage.settingsDesc")}>
        <SettingsTable detail={detail} />
      </Section>
      <Section title={t("logpage.log")} description={t("logpage.logDesc")}>
        <LogView runId={detail.run.id} />
      </Section>
    </Page>
  );
}
