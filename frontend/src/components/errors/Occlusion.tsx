import { useT } from "../../i18n";
import type { ClassMap, Explanation } from "../../lib/api";
import { Select } from "../ui/primitives";

/** As full_colour in src/explain.py: a map that points at something uses its own peak; in the rest,
 * a change this large (or a larger peak) takes the full colour, so a map of nothing stays pale. */
const FULL_COLOUR = 0.1;
const pct = (v: number) => `${(v * 100).toFixed(1)} %`;
/** A fall of 0.123 as "-12.3": what the probability does, in points. */
const points = (fall: number) => {
  const v = (fall * -100).toFixed(1);
  return Number(v) === 0 ? "0" : v.startsWith("-") ? v : `+${v}`;
};
const peak = (map: ClassMap) => Math.max(0, ...map.drops.flat().map(Math.abs));
const pointsAt = (e: Explanation, map: ClassMap) => map.name === e.target && e.clear;

/** The parts of an image tinted by what covering each one did to the class. */
export function OcclusionLayer({ explanation, map }: { explanation: Explanation; map: ClassMap }) {
  const t = useT();
  const full = pointsAt(explanation, map) && peak(map) > 0 ? peak(map) : Math.max(FULL_COLOUR, peak(map));
  const n = map.drops.length;
  const flat = map.drops.flat();
  const top = flat.reduce((best, v, i) => (Math.abs(v) > Math.abs(flat[best]!) ? i : best), 0);
  return (
    <div role="img" aria-label={t("occ.alt", { name: map.name, row: Math.floor(top / n) + 1, col: (top % n) + 1, v: points(flat[top]!) })} className="absolute inset-0 grid" style={{ gridTemplate: `repeat(${n}, 1fr) / repeat(${n}, 1fr)` }}>
      {flat.map((v, i) => (
        <span
          key={i}
          title={t("occ.part", { v: points(v) })}
          style={{ background: `color-mix(in srgb, ${v >= 0 ? "#d6541a" : "#2662a8"} ${Math.round((65 * Math.abs(v)) / full)}%, transparent)` }}
        />
      ))}
    </div>
  );
}

/** Whether the map of the explained class points at something, in a sentence. */
export function OcclusionVerdict({ explanation: e }: { explanation: Explanation }) {
  const t = useT();
  return (
    <>
      {e.under && <p className="m-0 max-w-[70ch]">{t("occ.under", { name: e.target })}</p>}
      <strong className="block max-w-[70ch] font-medium">{t(e.clear ? "occ.clear" : "occ.unclear", { name: e.target })}</strong>
    </>
  );
}

/** The map of a class: the one chosen or, with none, the one explained. */
export const mapOf = (e: Explanation | null | undefined, chosen: string) => e?.maps.find((m) => m.name === (chosen || e.target));

/** The class whose map is on the image, to change it, and how to read it. */
export function OcclusionDetails({ explanation, map, onChoose }: { explanation: Explanation; map: ClassMap; onChoose: (name: string) => void }) {
  const t = useT();
  return (
    <div className="flex flex-col items-start gap-2">
      <label className="flex flex-wrap items-center gap-2">
        <span className="text-ink-2">{t("occ.class")}</span>
        <Select value={map.name} onChange={(e) => onChoose(e.target.value)}>
          {explanation.maps.map((m) => (
            <option key={m.name}>{m.name}</option>
          ))}
        </Select>
      </label>
      <OcclusionText explanation={explanation} map={map} />
    </div>
  );
}

/** How to read the map and, for the explained class, the numbers of its check. */
function OcclusionText({ explanation: e, map }: { explanation: Explanation; map: ClassMap }) {
  const t = useT();
  const target = map.name === e.target;
  return (
    <div className="flex max-w-[70ch] flex-col gap-1.5">
      {target && (
        <p className="tnum m-0">
          {t("occ.check", { share: Math.round(e.covered * 100), name: e.target, before: pct(e.before), hot: pct(e.hot), moved: pct(e.moved) })}
        </p>
      )}
      <p className="m-0 text-ink-2">{t("occ.legend", { name: map.name, peak: (peak(map) * 100).toFixed(peak(map) < 0.01 ? 2 : 1) })}</p>
      {!target && <p className="m-0 text-ink-2">{t("occ.unchecked", { name: e.target })}</p>}
      <p className="m-0 text-ink-2">{t("occ.caveat")}</p>
    </div>
  );
}
