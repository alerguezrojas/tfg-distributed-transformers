import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { useT, type TFunction } from "../../i18n";
import { api, type HubLabel, type HubTraining } from "../../lib/api";
import { pollMs, trainDatasetHref } from "../../lib/explore";
import { fmtInt } from "../../lib/format";
import { Notice } from "../inside/common";
import { Section } from "../ui/primitives";
import { DownloadAction, useCanWrite, WriteNotice } from "./DownloadAction";

/** Bring a dataset of Hugging Face to this machine, ready to train with: what the network would
 * learn, where its splits come from and the download. */
export function HubTrain({ id, label }: { id: string; label: HubLabel }) {
  const t = useT();
  const { can, why } = useCanWrite();
  const q = useQuery({
    queryKey: ["explore", "hub", id, label.column],
    queryFn: () => api.hubTraining(id, label.column),
    refetchInterval: (s) => pollMs(s.state.data ? [s.state.data.download] : []),
    retry: false,
  });
  return (
    <Section title={t("hub.train")} description={<>{t("hub.train.how")}</>}>
      {q.isPending && <p className="m-0 text-ink-2">{t("hub.train.checking")}</p>}
      {q.error && <Notice>{q.error.message}</Notice>}
      {q.data?.why_not && <Notice>{t("hub.train.cannot", { why: q.data.why_not })}</Notice>}
      {q.data && !q.data.why_not && (
        <div className="flex max-w-3xl flex-col gap-4">
          <WriteNotice why={why} />
          <ul className="m-0 flex list-none flex-col gap-1.5 p-0">
            <li>{t(label.multi ? "hub.train.learns.multi" : "hub.train.learns", { column: label.column, n: fmtInt(label.classes.length) })}</li>
            {splitNotes(q.data, t).map((x) => (
              <li key={x}>{x}</li>
            ))}
          </ul>
          <div className="max-w-md">
            <DownloadAction kind="hub" name={q.data.target} title={id} state={q.data.download} trainHref={trainDatasetHref(q.data.config)} canWrite={can} />
          </div>
          {q.data.download.state === "here" && (
            <Link to={`/datasets/${q.data.name}`} className="self-start">
              {t("hub.train.page")}
            </Link>
          )}
        </div>
      )}
    </Section>
  );
}

function splitNotes(x: HubTraining, t: TFunction): string[] {
  const made = x.made ?? [];
  const which = made.length === 2 ? "both" : made[0];
  return [
    which ? t(`hub.train.made.${which}`) : t("hub.train.made.none"),
    ...(which && x.grouped_by ? [t("hub.train.grouped", { column: x.grouped_by })] : []),
    ...(x.partial ? [t("hub.train.partial")] : []),
  ];
}
