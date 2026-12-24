import * as THREE from "three";
import type { FlowShape } from "../api";
import { fullScale, topIndices, type Matrix } from "./data";
import { BAR, CARD, boundsAt, figure, type Box, type Figure, type PieceKey, type StopKey } from "./figure";
import { inkPixels } from "./ramps";
import type { Stage, Vec3, View } from "./stage";

/** Strongest links of each kind drawn in the opened block. */
export const LINKS = 14;
/** The blocks of the stack are seen from one side, like the pages of an open book. */
const TURN = 1.02;
const LINE = 0x6d7883;
const BRIGHT = 0xeceff2;

export interface FrameValues {
  /** ``[block * neurons + j]``: brightness of each neuron, 0 to 1. */
  neurons: Float32Array;
  /** ``[block * patches + i]``: brightness of each patch, 0 to 1. */
  patches: Float32Array;
  /** The same for one block and each of its heads, ``[head * patches + i]``. */
  heads: (block: number) => Float32Array;
  /** Share of what each neuron adds to the class token, 0 to 1 (which links are drawn). */
  contrib: Float32Array;
  probs: number[];
}

/** Matrices of the tokens at three places, or ``null`` where the training did not store them. */
export interface TokenValues {
  first: Matrix | null;
  input: Matrix | null;
  /** The numbers the classifier reads, in one row. */
  final: Matrix | null;
}

export type Picked =
  | { kind: "neuron" | "patch"; block: number; index: number }
  | { kind: "head"; block: number; head: number; index: number }
  | { kind: "block"; block: number };

export interface NetworkText {
  name: (k: PieceKey) => { name: string; size?: string };
  frame: (block: number) => string;
}

export interface NetworkOptions {
  shape: FlowShape;
  classes: string[];
  text: NetworkText;
}

/** A plate of coloured cells: one texel per value. */
class Plate {
  readonly mesh: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  private readonly map: THREE.DataTexture;
  private readonly px: Uint8Array;

  constructor(w: number, h: number, private readonly rows: number, private readonly cols: number, private readonly ink: "signed" | "neurons") {
    this.px = new Uint8Array(rows * cols * 4);
    this.map = new THREE.DataTexture(this.px, cols, rows, THREE.RGBAFormat);
    this.map.magFilter = THREE.NearestFilter;
    this.map.minFilter = THREE.LinearFilter;
    this.mesh = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ map: this.map, side: THREE.DoubleSide }));
    upsideDown(this.mesh.geometry);
    this.set(null);
  }

  /** ``values`` from ``from`` on, at full colour at ``top``; without values, the empty colour. */
  set(values: ArrayLike<number> | null, top = 1, from = 0): void {
    inkPixels(this.px, this.rows * this.cols, this.ink, values, top, from);
    this.map.needsUpdate = true;
  }
}

/** The first row of a texture is drawn at the top. */
function upsideDown(g: THREE.BufferGeometry): void {
  const uv = g.getAttribute("uv") as THREE.BufferAttribute;
  for (let i = 0; i < uv.count; i++) uv.setY(i, 1 - uv.getY(i));
}

/** The image lit by the attention: what the class token looks at is seen, the rest stays dark. */
class Looks {
  readonly mesh: THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial>;
  private readonly map: THREE.DataTexture;
  private readonly px: Uint8Array;

  constructor(w: number, h: number, rows: number, cols: number, image: { value: THREE.Texture | null }, has: { value: number }) {
    this.px = new Uint8Array(rows * cols * 4).fill(255);
    this.map = new THREE.DataTexture(this.px, cols, rows, THREE.RGBAFormat);
    this.map.magFilter = this.map.minFilter = THREE.NearestFilter;
    this.map.needsUpdate = true;
    this.mesh = new THREE.Mesh(
      new THREE.PlaneGeometry(w, h),
      new THREE.ShaderMaterial({
        side: THREE.DoubleSide,
        uniforms: { map: { value: this.map }, image, has, size: { value: new THREE.Vector2(cols, rows) } },
        vertexShader: `varying vec2 at; void main(){ at = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }`,
        fragmentShader: `uniform sampler2D map, image; uniform float has; uniform vec2 size; varying vec2 at;
          void main(){ float v = texture2D(map, at).r; vec3 warm = vec3(.96, .55, .28);
            vec3 pic = has > .5 ? texture2D(image, vec2(at.x, 1. - at.y)).rgb : vec3(.75);
            vec3 c = mix(pic * .32 + vec3(.03), mix(pic, warm, .42), v);
            vec2 g = at * size; vec2 w = fwidth(g); vec2 e = min(fract(g), 1. - fract(g)) / max(w, vec2(1e-5));
            float line = (1. - smoothstep(.08, .22, max(w.x, w.y))) * (1. - smoothstep(.4, 1.2, min(e.x, e.y)));
            gl_FragColor = vec4(mix(c, c * .45, line), 1.); }`,
      }),
    );
    upsideDown(this.mesh.geometry);
  }

  set(values: ArrayLike<number>, from: number): void {
    for (let i = 0; i < this.px.length / 4; i++) this.px[i * 4] = Math.round(255 * Math.max(0, Math.min(1, values[from + i]!)));
    this.map.needsUpdate = true;
  }
}

/** The whole network as one figure (figure.ts): the model above and one of its blocks opened below. */
export class NetworkScene {
  readonly figure: Figure;
  private readonly image: { value: THREE.Texture | null } = { value: null };
  private readonly has = { value: 0 };
  private readonly plain: THREE.MeshBasicMaterial;
  private readonly cards: { group: THREE.Group; looks: Looks; neurons: Plate; edge: THREE.LineSegments<THREE.EdgesGeometry, THREE.LineBasicMaterial>; label: HTMLElement }[] = [];
  private readonly heads: Looks[] = [];
  private readonly looks: Looks;
  private readonly neurons: Plate;
  private readonly tokens: { first: Plate; input: Plate; final: Plate };
  private readonly bars: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>[] = [];
  private readonly names: HTMLElement[] = [];
  private readonly links: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  private readonly callout: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>;
  private readonly ring: THREE.LineLoop;
  private readonly title: HTMLElement;
  private readonly ray = new THREE.Raycaster();
  private readonly patches: number;
  private values: FrameValues | null = null;
  private block = 0;
  private neuron: { block: number; index: number } | null = null;

  constructor(private readonly stage: Stage, private readonly o: NetworkOptions) {
    const { shape: s } = o;
    const [gh = 1, gw = 1] = s.grid;
    this.patches = gh * gw;
    const f = (this.figure = figure(s, o.classes.length));
    const { scene } = stage;
    const add = (m: THREE.Object3D, b: Box, z = 0) => {
      m.position.set(b.x, b.y, z);
      scene.add(m);
    };

    // The image and its patches: the same picture, whole and cut.
    this.plain = new THREE.MeshBasicMaterial({ color: 0x222a33, side: THREE.DoubleSide });
    add(new THREE.Mesh(new THREE.PlaneGeometry(f.boxes.image.w, f.boxes.image.h), this.plain), f.boxes.image);
    add(new THREE.Mesh(cutPlane(f.boxes.patches, gh, gw), this.plain), f.boxes.patches);

    // The tokens: at the start, into the opened block and the one the answer is read from.
    const n = this.patches + s.n_prefix;
    const plate = (k: PieceKey, rows: number, cols: number) => {
      const p = new Plate(f.boxes[k].w, f.boxes[k].h, rows, cols, "signed");
      add(p.mesh, f.boxes[k]);
      this.outline(f.boxes[k]);
      return p;
    };
    this.tokens = { first: plate("tokens", n, s.dim), input: plate("input", n, s.dim), final: plate("final", f.final.rows, f.final.cols) };

    // The stack of blocks: what each one looks at, and all its neurons under it.
    const map = fitted(CARD.map, gh, gw);
    f.cards.forEach((x, b) => {
      const group = new THREE.Group();
      const looks = new Looks(map.w, map.h, gh, gw, this.image, this.has);
      const neurons = new Plate(CARD.map, CARD.neurons, f.neurons.rows, f.neurons.cols, "neurons");
      const high = CARD.map + CARD.gap + CARD.neurons;
      looks.mesh.position.y = (high - CARD.map) / 2;
      neurons.mesh.position.y = -(high - CARD.neurons) / 2;
      const back = new THREE.Mesh(new THREE.PlaneGeometry(CARD.w, high + 1), new THREE.MeshBasicMaterial({ color: 0x141a21, side: THREE.DoubleSide }));
      back.position.z = -0.04;
      const edge = new THREE.LineSegments(new THREE.EdgesGeometry(back.geometry), new THREE.LineBasicMaterial({ color: LINE }));
      for (const m of [looks.mesh, neurons.mesh, back]) m.userData.pick = { kind: "block", block: b };
      group.add(looks.mesh, neurons.mesh, back, edge);
      group.position.set(x, f.boxes.stack.y, 0);
      group.rotation.y = TURN;
      scene.add(group);
      const label = stage.label(String(b + 1), [x, f.boxes.stack.y + high / 2 + 1.8, 0], {
        className: `net3d-num${b % 2 ? " net3d-even" : ""}`, width: (32 / Math.max(1, s.blocks - 1)) * 3,
        shown: () => b % Math.ceil(s.blocks / 12) === 0 || b === this.block,
      });
      this.cards.push({ group, looks, neurons, edge, label });
    });

    // The opened block.
    const small = fitted(f.heads.side, gh, gw);
    const h0 = f.boxes.heads;
    for (let h = 0; h < s.heads; h++) {
      const looks = new Looks(small.w, small.h, gh, gw, this.image, this.has);
      const [r, c] = [Math.floor(h / f.heads.cols), h % f.heads.cols];
      add(looks.mesh, { ...h0, x: h0.x + (c - (f.heads.cols - 1) / 2) * f.heads.pitch, y: h0.y + ((f.heads.rows - 1) / 2 - r) * f.heads.pitch });
      this.heads.push(looks);
    }
    this.looks = new Looks(f.boxes.looks.w, f.boxes.looks.h, gh, gw, this.image, this.has);
    add(this.looks.mesh, f.boxes.looks);
    this.neurons = new Plate(f.boxes.neurons.w, f.boxes.neurons.h, f.neurons.rows, f.neurons.cols, "neurons");
    add(this.neurons.mesh, f.boxes.neurons);
    for (const k of ["looks", "neurons"] as const) this.outline(f.boxes[k]);
    for (const k of ["norm1", "norm2"] as const) {
      const b = f.boxes[k];
      add(new THREE.Mesh(new THREE.BoxGeometry(b.w, b.h, 3), new THREE.MeshBasicMaterial({ color: 0x2b343e })), b, -1);
      this.outline(b, LINE, 0.55);
    }
    for (const k of ["sum1", "sum2"] as const) this.plus(f.boxes[k]);
    this.outline(f.frame, 0x3b4550, -0.6);
    this.title = stage.label("", [f.frame.x - f.frame.w / 2, f.frame.y + f.frame.h / 2, 0], { side: "corner", className: "net3d-title", room: "yields" });
    this.wires();

    // The answer: one bar per class.
    const left = f.boxes.answer.x - f.boxes.answer.w / 2;
    const thick = f.pitch * 0.5;
    f.classes.forEach((y, i) => {
      const bar = new THREE.Mesh(new THREE.PlaneGeometry(1, thick), new THREE.MeshBasicMaterial({ color: BRIGHT, side: THREE.DoubleSide }));
      bar.geometry.translate(0.5, 0, 0);
      bar.position.set(left, y, 0);
      scene.add(bar);
      this.bars.push(bar);
      this.names.push(stage.label(o.classes[i]!, [left + BAR, y, 0], { side: "right", className: "net3d-class", width: f.pitch * 4.6, shown: () => o.classes.length <= 10 || this.rank(i) < 5 }));
    });

    const line = (count: number, opacity: number) => {
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(count * 6), 3));
      g.setAttribute("color", new THREE.BufferAttribute(new Float32Array(count * 6), 3));
      const l = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity }));
      l.frustumCulled = false;
      scene.add(l);
      return l;
    };
    this.links = line(LINKS * 2, 0.8);
    this.callout = line(2, 1);
    this.ring = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints([[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([x, y]) => new THREE.Vector3(x! * 0.5, y! * 0.5, 0))), new THREE.LineBasicMaterial({ color: 0xffffff }));
    this.ring.visible = false;
    scene.add(this.ring);
    this.titles();
    this.setBlock(0);
  }

  private titles(): void {
    const { boxes } = this.figure;
    for (const k of Object.keys(boxes) as PieceKey[]) {
      const b = boxes[k];
      const { name, size } = this.o.text.name(k);
      if (!name) continue;
      const sum = k === "sum1" || k === "sum2";
      const el = this.stage.label(name, [b.x, b.y + (k === "stack" ? -b.h / 2 - 0.8 : sum ? -b.h / 2 - 0.4 : -b.h / 2 - 0.6), 0], { className: "net3d-piece", side: "under", width: Math.max(b.w, 6), room: "moves" });
      if (!size) continue;
      const small = document.createElement("small");
      small.textContent = size;
      el.append(small);
    }
  }

  /** The arrows: the way of the tokens in the model, and in the block the two branches that leave the
   * residual line and come back to it as a sum. */
  private wires(): void {
    const { boxes: b, stream, frame } = this.figure;
    const l = (k: PieceKey) => b[k].x - b[k].w / 2;
    const r = (k: PieceKey) => b[k].x + b[k].w / 2;
    const flat = (from: number, to: number, y: number) => this.arrow([[from, y, 0], [to, y, 0]]);
    const up = b.image.y;
    flat(r("image") + 0.7, l("patches") - 0.7, up);
    flat(r("patches") + 0.7, l("tokens") - 0.7, up);
    flat(r("tokens") + 0.7, l("stack") - 0.2, up);
    flat(r("stack") - 0.4, l("final") - 0.7, up);
    flat(r("final") + 0.7, l("answer") - 0.7, up);
    const low = b.input.y;
    flat(r("input") + 0.6, l("norm1") - 0.6, low);
    flat(r("norm1") + 0.6, l("heads") - 0.6, low);
    flat(r("heads") + 0.4, l("looks") - 0.6, low);
    flat(r("norm2") + 0.6, l("neurons") - 0.6, low);
    // The residual line: what comes in goes on unchanged, and each branch is added to it.
    const start = r("input") + 2;
    const rad = b.sum1.w / 2;
    this.arrow([[start, low, 0], [start, stream, 0], [b.sum1.x - rad - 0.2, stream, 0]], BRIGHT);
    this.arrow([[b.sum1.x + rad, stream, 0], [b.sum2.x - rad - 0.2, stream, 0]], BRIGHT);
    this.arrow([[b.sum2.x + rad, stream, 0], [frame.x + frame.w / 2 - 0.6, stream, 0]], BRIGHT);
    this.arrow([[r("looks") + 0.6, low, 0], [b.sum1.x, low, 0], [b.sum1.x, stream + rad + 0.2, 0]]);
    this.arrow([[r("neurons") + 0.6, low, 0], [b.sum2.x, low, 0], [b.sum2.x, stream + rad + 0.2, 0]]);
    const turn = b.norm2.x - 4;
    this.arrow([[turn, stream, 0], [turn, low, 0], [l("norm2") - 0.6, low, 0]]);
  }

  private arrow(points: Vec3[], color = LINE): void {
    this.stage.scene.add(wire(points, color));
    const [a, tip] = [new THREE.Vector3(...points.at(-2)!), new THREE.Vector3(...points.at(-1)!)];
    const cone = new THREE.Mesh(new THREE.ConeGeometry(0.34, 0.95, 14), new THREE.MeshBasicMaterial({ color }));
    const way = tip.clone().sub(a).normalize();
    cone.position.copy(tip).addScaledVector(way, -0.45);
    cone.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), way);
    this.stage.scene.add(cone);
  }

  private outline(b: Box, color = 0x4a5560, z = 0.02): void {
    const [w, h] = [b.w / 2 + 0.08, b.h / 2 + 0.08];
    this.stage.scene.add(wire([[b.x - w, b.y - h, z], [b.x + w, b.y - h, z], [b.x + w, b.y + h, z], [b.x - w, b.y + h, z], [b.x - w, b.y - h, z]], color));
  }

  private plus(b: Box): void {
    const r = b.w / 2;
    const disc = new THREE.Mesh(new THREE.CircleGeometry(r, 40), new THREE.MeshBasicMaterial({ color: 0x0b0e12, side: THREE.DoubleSide }));
    disc.position.set(b.x, b.y, 0.05);
    this.stage.scene.add(disc);
    this.stage.scene.add(wire(Array.from({ length: 41 }, (_, i): Vec3 => [b.x + r * Math.cos((i * Math.PI) / 20), b.y + r * Math.sin((i * Math.PI) / 20), 0.06]), BRIGHT));
    this.stage.scene.add(wire([[b.x - r * 0.5, b.y, 0.06], [b.x + r * 0.5, b.y, 0.06]], BRIGHT), wire([[b.x, b.y - r * 0.5, 0.06], [b.x, b.y + r * 0.5, 0.06]], BRIGHT));
  }

  private rank(i: number): number {
    const p = this.values?.probs ?? [];
    return p.filter((v, j) => v > (p[i] ?? 0) || (v === p[i] && j < i)).length;
  }

  setImage(src: string | null): void {
    this.image.value?.dispose();
    this.image.value = null;
    this.has.value = 0;
    this.plain.map = null;
    this.plain.color.set(0x222a33);
    this.plain.needsUpdate = true;
    if (!src) return;
    new THREE.TextureLoader().load(src, (t) => {
      t.magFilter = THREE.NearestFilter;
      this.image.value = this.plain.map = t;
      this.has.value = 1;
      this.plain.color.set(0xffffff);
      this.plain.needsUpdate = true;
      this.stage.draw();
    });
  }

  /** Opens a block: the stack marks it and its values go to the figure below. */
  setBlock(block: number): void {
    this.block = block;
    const { cards, frame, boxes } = this.figure;
    this.stage.rename(this.title, this.o.text.frame(block));
    this.cards.forEach((c, b) => {
      const on = b === block;
      c.edge.material.color.set(on ? 0xffffff : LINE);
      c.group.position.z = on ? 1.4 : 0;
      c.label.classList.toggle("net3d-here", on);
    });
    const half = (CARD.w / 2) * Math.cos(TURN);
    const foot = boxes.stack.y - (CARD.map + CARD.gap + CARD.neurons + 1) / 2;
    const top = frame.y + frame.h / 2;
    const x = cards[block]!;
    const at = this.callout.geometry.getAttribute("position") as THREE.BufferAttribute;
    [[x - half, foot], [frame.x - frame.w / 2, top], [x + half, foot], [frame.x + frame.w / 2, top]].forEach(([px, py], i) => at.setXYZ(i, px!, py!, -0.6));
    at.needsUpdate = true;
    const colour = this.callout.geometry.getAttribute("color") as THREE.BufferAttribute;
    for (let i = 0; i < 4; i++) colour.setXYZ(i, 0.27, 0.32, 0.37);
    colour.needsUpdate = true;
    this.paintBlock();
    this.placeRing();
    this.stage.draw();
  }

  setTokens(t: TokenValues): void {
    for (const k of ["first", "input", "final"] as const) this.tokens[k].set(t[k]?.data ?? null, t[k] ? fullScale(t[k].data) : 1);
    this.stage.draw();
  }

  setFrame(f: FrameValues): void {
    this.values = f;
    const { units } = this.o.shape;
    this.cards.forEach((c, b) => {
      c.looks.set(f.patches, b * this.patches);
      c.neurons.set(f.neurons, 1, b * units);
    });
    f.probs.forEach((p, i) => {
      const bar = this.bars[i];
      if (!bar) return;
      bar.scale.x = Math.max(0.05, p * BAR);
      const g = 0.4 + 0.6 * p;
      bar.material.color.setRGB(g, g, g);
    });
    this.paintBlock();
    this.stage.draw();
  }

  /** Text after the bar of each class, dimmed by how unlikely it is. */
  setAnswers(text: string[]): void {
    this.names.forEach((el, i) => {
      el.textContent = text[i] ?? "";
      el.style.opacity = String(0.55 + 0.45 * (this.values?.probs[i] ?? 0));
      el.classList.toggle("net3d-best", this.rank(i) === 0);
    });
  }

  setPicked(neuron: { block: number; index: number } | null): void {
    this.neuron = neuron;
    this.placeRing();
    this.stage.draw();
  }

  private paintBlock(): void {
    const f = this.values;
    if (!f) return;
    const { units } = this.o.shape;
    const b = this.block;
    const heads = f.heads(b);
    this.heads.forEach((h, i) => h.set(heads, i * this.patches));
    this.looks.set(f.patches, b * this.patches);
    this.neurons.set(f.neurons, 1, b * units);
    const at = this.links.geometry.getAttribute("position") as THREE.BufferAttribute;
    const colour = this.links.geometry.getAttribute("color") as THREE.BufferAttribute;
    (at.array as Float32Array).fill(0);
    const { looks, neurons } = this.figure.boxes;
    const link = (n: number, from: Vec3, to: Vec3, v: number, rgb: Vec3) => {
      at.setXYZ(2 * n, ...from);
      at.setXYZ(2 * n + 1, ...to);
      for (const k of [2 * n, 2 * n + 1]) colour.setXYZ(k, rgb[0] * v, rgb[1] * v, rgb[2] * v);
    };
    // From the patches it looks at most, and the neurons that write most, to where they are added.
    topIndices(f.patches, b * this.patches, this.patches, LINKS).forEach((i, n) => {
      const v = f.patches[b * this.patches + i]!;
      if (v > 0) link(n, this.patchPlace(i), [looks.x + looks.w / 2 + 0.6, looks.y, 0.4], 0.2 + 0.8 * v, [0.96, 0.55, 0.28]);
    });
    topIndices(f.contrib, b * units, units, LINKS).forEach((j, n) => {
      const v = f.contrib[b * units + j]!;
      if (v > 0) link(LINKS + n, this.neuronPlace(j), [neurons.x + neurons.w / 2 + 0.6, neurons.y, 0.4], 0.2 + 0.8 * v, [0.42, 0.66, 0.94]);
    });
    at.needsUpdate = colour.needsUpdate = true;
  }

  private patchPlace(i: number): Vec3 {
    const [gh = 1, gw = 1] = this.o.shape.grid;
    const b = this.figure.boxes.looks;
    return [b.x + (((i % gw) + 0.5) / gw - 0.5) * b.w, b.y + (0.5 - (Math.floor(i / gw) + 0.5) / gh) * b.h, 0.1];
  }

  private neuronPlace(j: number): Vec3 {
    const { rows, cols } = this.figure.neurons;
    const b = this.figure.boxes.neurons;
    return [b.x + (((j % cols) + 0.5) / cols - 0.5) * b.w, b.y + (0.5 - (Math.floor(j / cols) + 0.5) / rows) * b.h, 0.1];
  }

  private placeRing(): void {
    this.ring.visible = this.neuron?.block === this.block;
    if (!this.neuron || !this.ring.visible) return;
    this.ring.position.set(...this.neuronPlace(this.neuron.index));
    this.ring.scale.setScalar((this.figure.boxes.neurons.w / this.figure.neurons.cols) * 1.5);
  }

  view(stop: StopKey | null): View {
    const b = boundsAt(this.figure, stop);
    // Room for the labels under each piece and, at the end, for the names of the classes.
    const low = b.y - b.h / 2 - (stop ? 3 : 1);
    const pts: Vec3[] = [];
    for (const x of [b.x - b.w / 2, b.x + b.w / 2]) for (const y of [low, b.y + b.h / 2 + (stop === "final" || !stop ? 2.5 : 0.5)]) pts.push([x, y, 0]);
    return this.stage.fit(pts, stop ? [-0.1, 0.06, 1] : [-0.13, 0.09, 1], { top: 0.05, bottom: 0.05, left: 0.04, right: 0.04 });
  }

  pick(x: number, y: number): Picked | null {
    const { clientWidth: w, clientHeight: h } = this.stage.host;
    this.ray.setFromCamera(new THREE.Vector2((x / w) * 2 - 1, 1 - (y / h) * 2), this.stage.camera);
    const [gh = 1, gw = 1] = this.o.shape.grid;
    const { rows, cols } = this.figure.neurons;
    const all = [this.looks.mesh, this.neurons.mesh, ...this.heads.map((q) => q.mesh), ...this.cards.map((c) => c.group)];
    const hit = this.ray.intersectObjects(all, true).find((q) => (q.object as THREE.Mesh).isMesh);
    if (!hit) return null;
    const card = hit.object.userData.pick as Picked | undefined;
    if (card) return card;
    if (!hit.uv) return null;
    const cell = (r: number, c: number) => Math.min(r - 1, Math.floor(hit.uv!.y * r)) * c + Math.min(c - 1, Math.floor(hit.uv!.x * c));
    if (hit.object === this.neurons.mesh) {
      const index = cell(rows, cols);
      return index < this.o.shape.units ? { kind: "neuron", block: this.block, index } : null;
    }
    const head = this.heads.findIndex((q) => q.mesh === hit.object);
    const index = cell(gh, gw);
    return head < 0 ? { kind: "patch", block: this.block, index } : { kind: "head", block: this.block, head, index };
  }
}

function fitted(side: number, rows: number, cols: number): { w: number; h: number } {
  const k = side / Math.max(rows, cols);
  return { w: cols * k, h: rows * k };
}

/** A picture cut in ``rows x cols`` pieces with a gap between them. */
function cutPlane(b: Box, rows: number, cols: number): THREE.BufferGeometry {
  const [pos, uv, index]: [number[], number[], number[]] = [[], [], []];
  const [pw, ph] = [b.w / cols, b.h / rows];
  for (let r = 0; r < rows; r++)
    for (let c = 0; c < cols; c++) {
      const [x, y] = [-b.w / 2 + (c + 0.5) * pw, b.h / 2 - (r + 0.5) * ph];
      const k = pos.length / 3;
      for (const [dx, dy] of [[-1, -1], [1, -1], [1, 1], [-1, 1]] as const) {
        pos.push(x + dx * pw * 0.42, y + dy * ph * 0.42, 0);
        uv.push((c + 0.5 + dx / 2) / cols, 1 - (r + 0.5 - dy / 2) / rows);
      }
      index.push(k, k + 1, k + 2, k, k + 2, k + 3);
    }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(index);
  return g;
}

export function wire(points: Vec3[], color: number): THREE.Line {
  return new THREE.Line(new THREE.BufferGeometry().setFromPoints(points.map((p) => new THREE.Vector3(...p))), new THREE.LineBasicMaterial({ color }));
}
