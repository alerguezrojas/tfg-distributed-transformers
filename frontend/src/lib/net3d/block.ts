import * as THREE from "three";
import type { FlowShape } from "../api";
import { fullScale, transpose, type Matrix } from "./data";
import { blockLayout, boundsOf, type BlockLayout, type Ink, type Slab } from "./layout";
import { wire } from "./overview";
import type { Stage, Vec3, View } from "./stage";

/** Zero is dark in every ramp, so that an empty matrix looks empty. */
const RAMPS: Record<Ink, { neg: number[][]; pos: number[][] }> = {
  signed: { neg: [[24, 28, 33], [38, 128, 118], [176, 240, 228]], pos: [[24, 28, 33], [176, 62, 118], [255, 204, 226]] },
  attention: { neg: [[33, 24, 20], [33, 24, 20], [33, 24, 20]], pos: [[33, 24, 20], [230, 120, 61], [255, 238, 220]] },
  neurons: { neg: [[25, 37, 51], [25, 37, 51], [25, 37, 51]], pos: [[25, 37, 51], [79, 146, 230], [235, 245, 255]] },
};

/** A matrix without values: a dim tint of its kind. */
const EMPTY: Record<Ink, number> = { signed: 0x2a2430, attention: 0x4a2e1f, neurons: 0x1c334f };

export const rampCss = (ink: Ink): string => {
  const c = (v: number[]) => `rgb(${v.join(",")})`;
  const { neg, pos } = RAMPS[ink];
  return `linear-gradient(90deg, ${[...(ink === "signed" ? [...neg].reverse() : []), ...pos].map(c).join(", ")})`;
};

function lookup(ink: Ink): Uint8Array {
  const out = new Uint8Array(511 * 4);
  for (let i = 0; i < 511; i++) {
    const t = (i - 255) / 255;
    const stops = t < 0 ? RAMPS[ink].neg : RAMPS[ink].pos;
    const s = Math.min(1.9999, Math.abs(t) * 2);
    const k = Math.floor(s);
    for (let c = 0; c < 3; c++) out[i * 4 + c] = stops[k]![c]! + (stops[k + 1]![c]! - stops[k]![c]!) * (s - k);
    out[i * 4 + 3] = 255;
  }
  return out;
}

export interface Cell {
  slab: Slab;
  row: number;
  col: number;
  value: number | null;
}

export interface BlockOptions {
  shape: FlowShape;
  arrays: Record<string, Matrix> | null;
  /** Name and note of each matrix, for its label. */
  name: (slab: Slab) => { name: string; size: string };
}

/** One block, matrix by matrix, at one square per number. */
export class BlockScene {
  readonly layout: BlockLayout;
  private readonly meshes: THREE.Mesh[] = [];
  private readonly values = new Map<string, Matrix>();
  private readonly marks: THREE.Mesh[] = [];
  private readonly ray = new THREE.Raycaster();

  constructor(private readonly stage: Stage, private readonly o: BlockOptions) {
    this.layout = blockLayout(o.shape);
    for (const s of this.layout.slabs) this.slab(s);
    for (const a of this.layout.arrows) this.arrow(a.from, a.to, a.residual);
    for (let i = 0; i < 4; i++) {
      const m = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: i ? 0.3 : 0.9, depthTest: false, side: THREE.DoubleSide }));
      m.visible = false;
      m.renderOrder = 5;
      this.marks.push(m);
      stage.scene.add(m);
    }
  }

  private matrix(s: Slab): Matrix | null {
    const kept = this.values.get(s.key);
    if (kept) return kept;
    const src = this.o.arrays?.[s.source];
    if (!src) return null;
    let m: Matrix;
    if (s.source === "attn") {
      const size = s.rows * s.cols;
      m = { shape: [s.rows, s.cols], data: src.data.subarray(s.offset * size, (s.offset + 1) * size) };
    } else if (s.weights) {
      // Stored as output x input; drawn with its columns over the outputs they produce.
      const width = src.shape[1]!;
      m = transpose({ shape: [s.cols, width], data: src.data.subarray(s.offset * width, (s.offset + s.cols) * width) });
    } else m = src;
    this.values.set(s.key, m);
    return m;
  }

  private slab(s: Slab): void {
    const { cell } = this.layout;
    const [w, h] = [s.cols * cell, s.rows * cell];
    const m = this.matrix(s);
    const mid: Vec3 = [s.x + w / 2, s.y - h / 2, s.z];
    const face = new THREE.Mesh(new THREE.PlaneGeometry(w, h), m ? this.painted(s, m) : new THREE.MeshBasicMaterial({ color: s.weights ? 0x1d2228 : EMPTY[s.ink], side: THREE.DoubleSide }));
    face.position.set(...mid);
    face.userData.slab = s;
    this.stage.scene.add(face);
    this.meshes.push(face);
    const box = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(w + 0.06, h + 0.06, 0.35)),
      new THREE.LineBasicMaterial({ color: s.weights ? 0x6b7580 : 0x46505b }),
    );
    box.position.set(mid[0], mid[1], mid[2] - 0.18);
    this.stage.scene.add(box);
    if (s.source === "attn" && s.offset > 0) return;
    // Over the matrix, unless its weights are there; the residual sums start under theirs.
    const over = s.weights || !this.layout.slabs.some((q) => q.weights && q.x === s.x);
    const { name, size } = this.o.name(s);
    const el = this.stage.label(name, [mid[0], over ? s.y : s.y - h, s.z], { className: "net3d-slab", side: over ? "over" : "under", width: s.source === "attn" ? Math.max(w, 5) : w });
    const small = document.createElement("small");
    small.textContent = size;
    el.append(small);
  }

  private painted(s: Slab, m: Matrix): THREE.ShaderMaterial {
    const n = s.rows * s.cols;
    const px = new Uint8Array(n * 4);
    const lut = new Uint32Array(lookup(s.ink).buffer);
    const out = new Uint32Array(px.buffer);
    const top = fullScale(m.data);
    for (let i = 0; i < n; i++) out[i] = lut[255 + Math.max(-255, Math.min(255, Math.round((m.data[i]! / top) * 255)))]!;
    const map = new THREE.DataTexture(px, s.cols, s.rows, THREE.RGBAFormat);
    map.magFilter = THREE.NearestFilter;
    map.minFilter = THREE.LinearMipmapLinearFilter;
    map.anisotropy = this.stage.renderer.capabilities.getMaxAnisotropy();
    map.generateMipmaps = map.flipY = map.needsUpdate = true;
    map.flipY = false;
    // Up close every number is a separate square: the gap only appears once it is wide enough.
    return new THREE.ShaderMaterial({
      side: THREE.DoubleSide,
      uniforms: { map: { value: map }, size: { value: new THREE.Vector2(s.cols, s.rows) } },
      vertexShader: `varying vec2 at; void main(){ at = vec2(uv.x, 1. - uv.y); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }`,
      fragmentShader: `uniform sampler2D map; uniform vec2 size; varying vec2 at;
        void main(){ vec3 c = texture2D(map, at).rgb; vec2 g = at * size; vec2 w = fwidth(g); vec2 e = min(fract(g), 1. - fract(g)) / max(w, vec2(1e-5));
          float near = 1. - smoothstep(.10, .2, max(w.x, w.y)); gl_FragColor = vec4(mix(c, c * .25, near * (1. - smoothstep(.6, 1.4, min(e.x, e.y)))), 1.); }`,
    });
  }

  private find(key: string): Slab {
    return this.layout.slabs.find((s) => s.key === key)!;
  }

  private arrow(from: string, to: string, residual: boolean): void {
    const { cell } = this.layout;
    const [a, b] = [this.find(from), this.find(to)];
    const color = residual ? 0xeceff2 : 0x7b8690;
    const ax = a.x + a.cols * cell;
    const drop = a.rows * cell;
    const tip: Vec3 = residual ? [b.x + (b.cols * cell) / 2, -drop - 0.4, 0] : [b.x - 0.25, -drop / 2, 0];
    if (residual) {
      const x = a.x + (a.cols * cell) / 2;
      const low = -drop - 7.5;
      this.stage.scene.add(wire([[x, -drop - 0.4, 0], [x, low, 0], [tip[0], low, 0], tip], color));
    } else this.stage.scene.add(wire([[ax + 0.25, tip[1], 0], tip], color));
    const cone = new THREE.Mesh(new THREE.ConeGeometry(0.22, 0.6, 12), new THREE.MeshBasicMaterial({ color }));
    cone.position.set(tip[0] - (residual ? 0 : 0.3), tip[1] - (residual ? 0.3 : 0), 0);
    if (!residual) cone.rotation.z = -Math.PI / 2;
    this.stage.scene.add(cone);
  }

  /** Brings one attention head to the front of the pile. */
  setHead(head: number): void {
    this.meshes.forEach((m) => {
      const s = m.userData.slab as Slab;
      if (s.source === "attn") m.visible = s.offset >= head;
    });
    this.stage.draw();
  }

  view(step: number | null): View {
    const keys = step === null ? null : (this.layout.steps[step]?.focus ?? null);
    const { min, max } = boundsOf(this.layout, keys?.includes("attn0") ? [...keys, `attn${this.o.shape.heads - 1}`] : keys);
    const low = step === null ? min[1] - 7.9 : min[1] - 1.6;
    const pts: Vec3[] = [];
    for (const x of [min[0], max[0]]) for (const y of [low, max[1] + 1]) for (const z of [min[2], max[2]]) pts.push([x, y, z]);
    return this.stage.fit(pts, step === null ? [-0.34, 0.2, 1] : [-0.22, 0.14, 1], { bottom: 0.12 });
  }

  pick(x: number, y: number): Cell | null {
    const { clientWidth: w, clientHeight: h } = this.stage.host;
    this.ray.setFromCamera(new THREE.Vector2((x / w) * 2 - 1, 1 - (y / h) * 2), this.stage.camera);
    const hit = this.ray.intersectObjects(this.meshes.filter((m) => m.visible))[0];
    if (!hit?.uv) return null;
    const slab = hit.object.userData.slab as Slab;
    const col = Math.min(slab.cols - 1, Math.floor(hit.uv.x * slab.cols));
    const row = Math.min(slab.rows - 1, Math.floor((1 - hit.uv.y) * slab.rows));
    const m = this.matrix(slab);
    return { slab, row, col, value: m ? m.data[row * slab.cols + col]! : null };
  }

  /** Frames a value and what it is computed from: the row on its left and the column above. */
  mark(c: Cell | null): void {
    const { cell } = this.layout;
    const place = (i: number, s: Slab | undefined, r0: number, c0: number, rows: number, cols: number) => {
      const m = this.marks[i]!;
      m.visible = !!s;
      if (!s) return;
      m.position.set(s.x + (c0 + cols / 2) * cell, s.y - (r0 + rows / 2) * cell, s.z + 0.05);
      m.scale.set(cols * cell, rows * cell, 1);
    };
    place(0, c?.slab, c?.row ?? 0, c?.col ?? 0, 1, 1);
    const spans = c ? this.sources(c) : [];
    for (let i = 0; i < 3; i++) {
      const s = spans[i];
      place(i + 1, s?.slab, s?.row ?? 0, s?.col ?? 0, s?.rows ?? 0, s?.cols ?? 0);
    }
    this.stage.draw();
  }

  private sources({ slab, row, col }: Cell): { slab: Slab; row: number; col: number; rows: number; cols: number }[] {
    const { heads, dim } = this.o.shape;
    const size = dim / heads;
    if (slab.source === "attn")
      return [
        { slab: this.find("q"), row, col: slab.offset * size, rows: 1, cols: size },
        { slab: this.find("k"), row: col, col: slab.offset * size, rows: 1, cols: size },
      ];
    if (slab.key === "mixed") {
      const h = Math.floor(col / size);
      return [
        { slab: this.find(`attn${h}`), row, col: 0, rows: 1, cols: this.find("attn0").cols },
        { slab: this.find("v"), row: 0, col, rows: slab.rows, cols: 1 },
      ];
    }
    return slab.from.map((key) => {
      const s = this.find(key);
      if (s.weights) return { slab: s, row: 0, col, rows: s.rows, cols: 1 };
      return key === "x" && slab.key === "mid" || key === "mid" && slab.key === "out" || key === "attn_out" || key === "mlp_out"
        ? { slab: s, row, col, rows: 1, cols: 1 }
        : { slab: s, row, col: 0, rows: 1, cols: s.cols };
    });
  }
}
