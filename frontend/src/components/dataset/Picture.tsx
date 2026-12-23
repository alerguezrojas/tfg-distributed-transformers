import { useState } from "react";
import { blankZoom } from "../../lib/blank";

/** One picture filling its cell. A mosaic with few tiles is blank under them: it is brought closer,
 * so that the card shows the tissue and not the blank. */
export function Picture({ src, onError }: { src: string; onError: () => void }) {
  const [zoom, setZoom] = useState(1);
  return (
    <span className="block h-full min-w-0 flex-1 overflow-hidden">
      <img
        src={src}
        alt=""
        loading="lazy"
        decoding="async"
        onError={onError}
        onLoad={(e) => setZoom(zoomOf(e.currentTarget))}
        className="h-full w-full origin-top-left object-cover"
        style={zoom > 1 ? { transform: `scale(${zoom})`, objectPosition: "0 0" } : undefined}
      />
    </span>
  );
}

const SAMPLE = 48;

/** How much closer to look: 1 unless the lower half (or more) of the picture is blank. */
function zoomOf(img: HTMLImageElement): number {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = SAMPLE;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) return 1;
  ctx.drawImage(img, 0, 0, SAMPLE, SAMPLE);
  return blankZoom(ctx.getImageData(0, 0, SAMPLE, SAMPLE).data, SAMPLE);
}
