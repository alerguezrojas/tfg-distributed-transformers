import { ArrowLeft, ArrowRight } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { useT } from "../../i18n";
import type { FlowShape } from "../../lib/api";
import { fmtInt } from "../../lib/format";
import type { Cell } from "../../lib/net3d/block";
import type { Slab } from "../../lib/net3d/layout";
import { useViewer } from "../inside/netHooks";
import { blockSteps, matrixLabel } from "../inside/netText";
import { Notice } from "../inside/common";
import { Button } from "../ui/primitives";

/** A block of the network matrix by matrix, all at the same scale: the 3D figure of a run without its
 * values, because here there is no training. */
export function ModelBlock3D({ shape }: { shape: FlowShape }) {
  const t = useT();
  const { mount, viewer, broken } = useViewer(t("net.aria"));
  const [op, setOp] = useState<number | null>(null);
  const [slab, setSlab] = useState<Slab | null>(null);
  useEffect(() => {
    if (!viewer) return;
    viewer.showBlock({ shape, arrays: null, name: (s) => matrixLabel(s, shape.heads) });
    return () => viewer.clear();
  }, [viewer, shape]);
  useEffect(() => viewer?.setStep(op), [viewer, op]);
  const point = useCallback((c: Cell | null | undefined) => setSlab(c?.slab ?? null), []);

  if (broken) return <Notice>{t("net.noWebgl")}</Notice>;
  const steps = blockSteps(shape, t);
  const last = steps.length - 1;
  const here = op === null ? null : steps[op]!;
  return (
    <div className="on-slab overflow-hidden rounded-slab bg-page">
      <div
        ref={mount}
        className="relative h-[max(320px,46vh)] cursor-grab touch-pan-y overflow-hidden active:cursor-grabbing"
        onPointerMove={(e) => !e.buttons && point(viewer?.point(e.nativeEvent)?.cell)}
        onPointerLeave={() => point(null)}
      />
      <div className="grid gap-x-8 gap-y-4 border-t border-rule p-4 md:grid-cols-[auto_minmax(0,1fr)_minmax(0,15rem)]">
        <span className="flex gap-1">
          <Button aria-label={t("net.prev")} disabled={op === null} onClick={() => setOp(op ? op - 1 : null)}><ArrowLeft size={15} aria-hidden /></Button>
          <Button aria-label={t("net.next")} disabled={op === last} onClick={() => setOp(op === null ? 0 : op + 1)}><ArrowRight size={15} aria-hidden /></Button>
        </span>
        <div aria-live="polite" className="min-h-16 text-ui">
          <p className="m-0 font-semibold">{here ? here.name : t("net.allBlock")}</p>
          <p className="m-0 max-w-prose text-ink-2">{here ? here.text : t("net.model.note", { n: shape.blocks })}</p>
        </div>
        <div className="min-h-16 text-ui">{slab ? <Matrix slab={slab} shape={shape} /> : <p className="m-0 text-ink-2">{t("net.model.hint")}</p>}</div>
      </div>
    </div>
  );
}

function Matrix({ slab, shape }: { slab: Slab; shape: FlowShape }) {
  const t = useT();
  const { name, size } = matrixLabel(slab, shape.heads);
  const n = slab.rows * slab.cols * (slab.source === "attn" ? shape.heads : 1);
  return (
    <>
      <p className="m-0 font-semibold">{name}</p>
      <p className="tnum m-0 text-ink-2">{t(slab.weights ? "net.model.weights" : "net.model.values", { size, n: fmtInt(n) })}</p>
    </>
  );
}
