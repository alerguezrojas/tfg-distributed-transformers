import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { lazy, Suspense, useState } from "react";
import { useT } from "../../i18n";
import { api, type MapState } from "../../lib/api";
import { fmtDateTime } from "../../lib/format";
import { useCanWrite } from "../explore/DownloadAction";
import { percent } from "../../lib/depth";
import { Block } from "../predictor/common";
import { Button, EmptyState, Select } from "../ui/primitives";

const Map3D = lazy(() => import("./Map3D").then((m) => ({ default: m.Map3D })));     // it brings three.js

/** The dataset as a pretrained network sees it, before training on it (docs/diseno_mapa.md): asks for it, follows it and
 * shows the last one. */
export function BeforeTraining({ dataset }: { dataset: string }) {
  const t = useT();
  const q = useQuery({
    queryKey: ["dataset-map", dataset],
    queryFn: () => api.datasetMap(dataset),
    refetchInterval: (s) => (s.state.data?.state === "running" ? 1000 : false),
  });
  const data = q.data;
  if (!data) return null;
  return (
    <Block id="map" title={t("map.title")} note={t("map.note")}>
      <div className="flex flex-col gap-4">
        <Ask dataset={dataset} data={data} />
        {data.made != null && (
          <Suspense fallback={<p role="status" className="m-0 text-ui text-ink-2">{t("map.loading")}</p>}>
            <Map3D key={`${dataset} ${data.made}`} dataset={dataset} made={data.made} />
          </Suspense>
        )}
      </div>
    </Block>
  );
}

function Ask({ dataset, data }: { dataset: string; data: MapState }) {
  const t = useT();
  const client = useQueryClient();
  const write = useCanWrite();
  const [chosen, setChosen] = useState("");
  const network = chosen || data.made_with || data.network;
  const start = useMutation({
    mutationFn: () => api.makeDatasetMap(dataset, data.networks.includes(network) ? network : data.network),
    onSuccess: (state) => client.setQueryData(["dataset-map", dataset], state),
  });
  const running = data.state === "running" || start.isPending;
  const made = data.made != null && (
    <p className="m-0 max-w-3xl text-ui text-ink-2">
      {t("map.made", { network: data.made_with, when: fmtDateTime(new Date(data.made * 1000)) })} {data.stale && t("map.stale")}
    </p>
  );
  if (data.reason) return <>{made || <EmptyState>{data.reason}</EmptyState>}</>;
  return (
    <div className="flex flex-col items-start gap-2 text-ui">
      {made || <p className="m-0 max-w-3xl text-ink-2">{t(data.task === "multilabel" ? "map.offerMulti" : "map.offer")}</p>}
      {running ? (
        <p role="status" className="tnum m-0">{data.share == null ? t("map.starting") : t("map.reading", { share: percent(data.share) })}</p>
      ) : (
        <div className="flex max-w-full flex-wrap items-center gap-2">
          <Select aria-label={t("map.network")} value={data.networks.includes(network) ? network : data.network} onChange={(e) => setChosen(e.target.value)} className="max-w-full">
            {data.networks.map((n) => <option key={n}>{n}</option>)}
          </Select>
          <Button disabled={!write.can} onClick={() => start.mutate()}>{t(data.made == null ? "map.do" : "map.again")}</Button>
        </div>
      )}
      {write.why && <p className="m-0 text-ink-2">{t(write.why === "readOnly" ? "map.readOnly" : "map.locked")}</p>}
      {data.state === "failed" && !running && <p role="alert" className="m-0 text-critical [overflow-wrap:anywhere]">{t("map.failed", { error: data.error })}</p>}
      {start.error && <p role="alert" className="m-0 text-critical">{start.error.message}</p>}
    </div>
  );
}
