// Geometry of the cover: a ring of pictures around the name of the app, in space. One unit is one
// pixel at the name. Pure; three.js draws it in lib/coverScene.ts.

/** Pictures in ``public/landing/pictures.webp``, side by side (sources in docs/web_v2.md, "Portada"). */
export const PICTURES = 16;
/** Seconds for a whole turn: slow enough to be a background. */
export const LAP_S = 100;
/** Patches on each side of a picture when it comes apart. */
export const PATCHES = 4;
/** Room its patches take when they are apart, as a share of its side. */
export const SPREAD = 0.16;
/** How far the patches stand out of the picture, at most, as a share of its side. */
export const RELIEF = 0.11;

export interface Screen {
  width: number;
  height: number;
  /** From the top of the screen to the middle of the name. */
  middle: number;
  /** Half of the box of the name. */
  halfW: number;
  halfH: number;
}

export interface Ring {
  radius: number;
  /** How much of it is seen from above, and how much it leans to one side (radians). */
  tilt: number;
  roll: number;
  /** Side of a picture. */
  size: number;
  n: number;
  /** From the eye to the name. */
  eye: number;
}

export interface Place {
  picture: number;
  x: number;
  y: number;
  /** Towards the reader; negative is behind the name. */
  z: number;
  /** Turn on its vertical axis: at the sides it is seen at a slant. */
  yaw: number;
  /** 0 is a whole picture; 1, its patches fully apart. */
  open: number;
}

const clamp = (x: number, lo: number, hi: number) => Math.min(Math.max(x, lo), hi);

/** Where a picture is after ``share`` (0 to 1) of a turn. It is nearest at a quarter. */
export function placeAt(r: Ring, share: number, picture = 0): Place {
  const a = 2 * Math.PI * share;
  const side = r.radius * Math.cos(a);
  const near = Math.sin(a);
  const drop = -r.radius * near * Math.sin(r.tilt);
  const open = clamp((near + 0.1) / 0.8, 0, 1);
  return {
    picture,
    x: side * Math.cos(r.roll) - drop * Math.sin(r.roll),
    y: side * Math.sin(r.roll) + drop * Math.cos(r.roll),
    z: r.radius * near * Math.cos(r.tilt),
    yaw: 0.95 * Math.cos(a),
    open: open * open * (3 - 2 * open),
  };
}

export const places = (r: Ring, turn: number): Place[] => Array.from({ length: r.n }, (_, i) => placeAt(r, i / r.n + turn, i));

/** Its box on the screen, from the middle of the name and down, a little larger than it is. */
export function onScreen(r: Ring, p: Place): { x: number; y: number; half: number } {
  const scale = r.eye / (r.eye - p.z);
  return { x: p.x * scale, y: -p.y * scale, half: (r.size * (1 + SPREAD * p.open) * 1.08 * scale) / 2 };
}

/** Least room between the name and what passes in front of it. */
const GAP = 6;

/** Whether nothing in front of the name covers it. Behind it they may pass: it is on top. */
function clear(r: Ring, s: Screen): boolean {
  for (let i = 0; i <= 300; i++) {
    const p = onScreen(r, placeAt(r, i / 600));
    if (Math.abs(p.x) - p.half < s.halfW + GAP && Math.abs(p.y) - p.half < s.halfH + GAP) return false;
  }
  return true;
}

/** The ring for a screen: wide enough to go round the name and tilted so that its front goes by
 * under it. On a narrow screen its sides are out of sight: the pictures leave and come back. */
export function ringFor(s: Screen): Ring {
  const size = clamp(Math.min(s.height * 0.125, s.width * 0.15), 40, 175);
  let radius = Math.max(s.halfW + size * 0.7, s.width * 0.34);
  let roll = 0.1;
  for (let i = 0; ; i++) {
    const eye = radius * 3;
    // The front has to pass this far below the middle of the name.
    const drop = (s.height - s.middle) * 0.52;
    let lo = 0.08;
    let hi = 1.1;
    for (let k = 0; k < 24; k++) {
      const t = (lo + hi) / 2;
      if ((radius * Math.sin(t) * eye) / (eye - radius * Math.cos(t)) < drop) lo = t;
      else hi = t;
    }
    const n = clamp(Math.floor((2 * Math.PI * radius) / (size * 2.1)), 5, PICTURES);
    const ring = { radius, tilt: lo, roll, size, n, eye };
    if (i === 40 || clear(ring, s)) return ring;
    roll *= 0.94;
    radius *= 1.006;
  }
}
