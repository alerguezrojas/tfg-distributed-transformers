import { useQuery } from "@tanstack/react-query";
import { useCallback } from "react";
import { useSearchParams } from "react-router-dom";
import { useT } from "../../i18n";
import { api } from "../../lib/api";
import { useLiveMs } from "../../lib/live";
import { clampInt, isLayer, type ModuleOrder } from "../../lib/xray";
import { Notice, queryStatus } from "./common";
import { XraySamplePanel, type XrayState } from "./XraySamplePanel";
import { XrayStepPanel } from "./XrayStepPanel";

/** The URL keys of this mode, so that leaving it can clean them up. */
export const XRAY_PARAMS = ["epoch", "sample", "block", "head", "layer", "stepEpoch", "order"] as const;

const num = (v: string | null): number | null => (v == null || v.trim() === "" || !Number.isFinite(Number(v)) ? null : Number(v));

/** The X-ray mode of "Inside the model": a sample block by block and a step module by module
 * (docs/diseno_radiografia.md). Epoch, image, block, head and map live in the URL so that a view
 * can be linked. */
export function XrayView({ runId, bestEpoch }: { runId: string; bestEpoch: number | null }) {
  const t = useT();
  const live = useLiveMs(runId);
  const [params, setParams] = useSearchParams();
  const index = useQuery({ queryKey: ["xray", runId], queryFn: () => api.xray(runId), retry: false, refetchInterval: live });

  const set = useCallback(
    (updates: Partial<Record<(typeof XRAY_PARAMS)[number], string | number | null>>) =>
      setParams(
        (prev) => {
          const next = new URLSearchParams(prev);
          for (const [k, v] of Object.entries(updates)) {
            if (v == null) next.delete(k);
            else next.set(k, String(v));
          }
          return next;
        },
        { replace: true },
      ),
    [setParams],
  );

  const status = queryStatus(index, t("xray.what"));
  if (status) return status;
  const x = index.data!;
  if (!x.available) return <Notice>{x.reason ?? t("xray.sample.none")}</Notice>;

  const layer = params.get("layer");
  const sampleState: XrayState = {
    epoch: num(params.get("epoch")),
    sample: clampInt(params.get("sample"), 0, 1_000_000, 0),
    block: clampInt(params.get("block"), 1, 1_000_000, x.blocks.length),
    head: clampInt(params.get("head"), 1, 1_000_000, 1),
    layer: isLayer(layer) ? layer : "token_norm",
  };
  const order: ModuleOrder = params.get("order") === "time" ? "time" : "depth";

  return (
    <div className="flex flex-col gap-14">
      {x.sample_epochs.length > 0 && <XraySamplePanel runId={runId} index={x} bestEpoch={bestEpoch} state={sampleState} set={set} />}
      {x.step_epochs.length > 0 && (
        <XrayStepPanel runId={runId} index={x} bestEpoch={bestEpoch} state={{ epoch: num(params.get("stepEpoch")), order }} set={set} />
      )}
    </div>
  );
}
