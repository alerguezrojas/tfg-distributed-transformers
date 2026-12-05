import { useOutletContext } from "react-router-dom";
import { Page } from "../components/Layout";
import { LogView } from "../components/log/LogView";
import { SettingsTable } from "../components/log/SettingsTable";
import { PageTitle, Section } from "../components/ui/primitives";
import type { RunDetail } from "../lib/api";

/** "Log": every setting and the command of the run, and the training log itself. */
export function RunLog() {
  const detail = useOutletContext<RunDetail>();
  return (
    <Page className="flex flex-col gap-16 md:gap-20">
      <header className="flex flex-col gap-3">
        <PageTitle>What did the run record?</PageTitle>
        <p className="m-0 max-w-2xl text-base text-ink-2">
          How it was set up, the command that launched it and everything it printed.
        </p>
      </header>
      <Section title="Settings" description="Everything the run recorded, and the command to reproduce it. Run the command from the repository root.">
        <SettingsTable detail={detail} />
      </Section>
      <Section title="Log" description="The training log. The last lines load first, and it follows the run while it trains.">
        <LogView runId={detail.run.id} />
      </Section>
    </Page>
  );
}
