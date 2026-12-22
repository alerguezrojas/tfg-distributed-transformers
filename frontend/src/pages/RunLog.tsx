import { useOutletContext } from "react-router-dom";
import { Page } from "../components/Layout";
import { useT } from "../i18n";
import { LogView } from "../components/log/LogView";
import { SettingsTable } from "../components/log/SettingsTable";
import { PageTitle, Section } from "../components/ui/primitives";
import type { RunDetail } from "../lib/api";

/** "Log": every setting and the command of the run, and the training log itself. */
export function RunLog() {
  const detail = useOutletContext<RunDetail>();
  const t = useT();
  return (
    <Page className="flex flex-col gap-4">
      <PageTitle className="sr-only">{t("logpage.title")}</PageTitle>
      <Section className="mt-0 border-t-0 pt-0" title={t("logpage.settings")} description={t("logpage.settingsDesc")}>
        <SettingsTable detail={detail} />
      </Section>
      <Section title={t("logpage.log")} description={t("logpage.logDesc")}>
        <LogView runId={detail.run.id} />
      </Section>
    </Page>
  );
}
