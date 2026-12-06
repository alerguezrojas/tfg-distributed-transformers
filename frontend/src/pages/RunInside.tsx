import { useOutletContext } from "react-router-dom";
import { InsideSection } from "../components/InsideSection";
import { Page } from "../components/Layout";
import { useT } from "../i18n";
import { PageTitle } from "../components/ui/primitives";
import type { RunDetail } from "../lib/api";

/** "Inside the model": the complete study (layer maps, LLRD check, architecture, attention,
 * histograms and alerts). */
export function RunInside() {
  const detail = useOutletContext<RunDetail>();
  const t = useT();
  return (
    <Page className="flex flex-col gap-8">
      <header className="flex flex-col gap-3">
        <PageTitle>{t("insidepage.title")}</PageTitle>
        <p className="m-0 max-w-2xl text-base text-ink-2">
          {t("insidepage.lead")}
        </p>
      </header>
      <InsideSection runId={detail.run.id} hasLayers={detail.has_layers} />
    </Page>
  );
}
