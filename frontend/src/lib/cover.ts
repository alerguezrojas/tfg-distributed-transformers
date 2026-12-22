// Geometry of the cover: pictures that go round the name of the app without ever crossing it. Pure;
// the canvas that draws them is in components/landing/Orbit.tsx.

/** Pictures in ``public/landing/pictures.webp``, side by side (sources in docs/web_v2.md, "Portada"). */
export const PICTURES = 12;
/** Seconds for a whole turn: slow enough to be a background. */
export const LAP_S = 110;
/** Patches on each side of a picture when it comes apart. */
export const PATCHES = 4;

export interface Scene {
  width: number;
  height: number;
  /** Half of the box of the name, which nothing may touch. */
  halfW: number;
  halfH: number;
}

export interface Track {
  rx: number;
  ry: number;
  /** Side of a picture at the ends of the ellipse, halfway between the front and the back. */
  size: number;
  /** How many pictures fit without touching each other. */
  n: number;
  /** Angles at equal distances along the ellipse, one turn (see :func:`evenAngles`). */
  angles: number[];
}

/** How much bigger a picture is in front, and smaller at the back. */
const DEPTH = 0.22;
/** Room its patches take when they come apart, as a share of its side. */
const SPREAD = 0.2;

const clamp = (x: number, lo: number, hi: number) => Math.min(Math.max(x, lo), hi);

const STEPS = 720;

/** Angles that are the same distance apart along the ellipse, not the same angle: with them the
 * pictures are evenly spread and move at one speed. Also its length. */
function evenAngles(rx: number, ry: number): { angles: number[]; length: number } {
  const upTo = [0];
  for (let i = 0; i < STEPS; i++) {
    const a = (2 * Math.PI * (i + 0.5)) / STEPS;
    upTo.push(upTo[i]! + (Math.hypot(rx * Math.sin(a), ry * Math.cos(a)) * 2 * Math.PI) / STEPS);
  }
  const length = upTo[STEPS]!;
  const angles: number[] = [];
  let i = 0;
  for (let k = 0; k < STEPS; k++) {
    const at = (length * k) / STEPS;
    while (upTo[i + 1]! < at) i++;
    angles.push((2 * Math.PI * (i + (at - upTo[i]!) / (upTo[i + 1]! - upTo[i]!))) / STEPS);
  }
  return { angles, length };
}

/** The angle at a share (0 to 1) of the way round. */
function angleAt(angles: number[], share: number): number {
  const at = (((share % 1) + 1) % 1) * STEPS;
  const i = Math.floor(at) % STEPS;
  const next = i + 1 < STEPS ? angles[i + 1]! : 2 * Math.PI;
  return angles[i]! + (next - angles[i]!) * (at - Math.floor(at));
}

/** The ellipse for a screen: as tall as it can be, and as wide as it takes for a picture level with
 * the name to be past its end. On a narrow screen that is out of sight: they leave and come back. */
export function track(s: Scene): Track {
  const size = clamp(Math.min(s.height * 0.125, s.width * 0.16), 44, 180);
  const reach = (size * (1 + DEPTH) * (1 + SPREAD)) / 2 + size * 0.12;
  const ry = Math.max(s.height * 0.325, s.halfH + reach);
  const level = Math.min((s.halfH + reach) / ry, 0.96);
  const rx = Math.max((s.halfW + reach) / Math.sqrt(1 - level * level), Math.min(s.width * 0.4, ry * 2.1));
  const along = evenAngles(rx, ry);
  // Two squares side by side on a diagonal are the ones that need the most room.
  const n = clamp(Math.floor(along.length / (size * 2.08)), 5, PICTURES);
  return { rx, ry, size, n, angles: along.angles };
}

export interface Place {
  picture: number;
  /** Centre, from the centre of the name. */
  x: number;
  y: number;
  size: number;
  /** Space between patches, as a share of the side of a patch: 0 is a whole picture. */
  gap: number;
}

/** Where every picture is when the ring has turned ``turn`` (0 to 1), from the back to the front. */
export function places(tr: Track, turn: number): Place[] {
  const n = tr.n;
  const all = Array.from({ length: n }, (_, picture) => {
    const a = angleAt(tr.angles, picture / n + turn);
    const near = Math.sin(a); // 1 in front (below the name), -1 at the back (above it)
    const open = clamp((near + 0.15) / 0.85, 0, 1);
    return {
      picture,
      x: tr.rx * Math.cos(a),
      y: tr.ry * near,
      size: tr.size * (1 + DEPTH * near),
      gap: (SPREAD * PATCHES * (open * open * (3 - 2 * open))) / (PATCHES - 1),
    };
  });
  return all.sort((p, q) => p.y - q.y);
}
