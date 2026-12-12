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
    <Page className="flex flex-col gap-8 md:gap-10">
      <header className="flex flex-col gap-1.5">
        <PageTitle>{t("logpage.title")}</PageTitle>
        <p className="m-0 max-w-2xl text-base text-ink-2">
          {t("logpage.lead")}
        </p>
      </header>
      <Section title={t("logpage.settings")} description={t("logpage.settingsDesc")}>
        <SettingsTable detail={detail} />
      </Section>
      <Section title={t("logpage.log")} description={t("logpage.logDesc")}>
        <LogView runId={detail.run.id} />
      </Section>
    </Page>
  );
}
