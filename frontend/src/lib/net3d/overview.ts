import * as THREE from "three";
import type { FlowShape } from "../api";
import { neuronPlate } from "./layout";
import { topIndices } from "./data";
import type { Stage, Vec3 } from "./stage";

/** Strongest links of each kind drawn per block. */
export const LINKS = 24;
const SPACING = 7.2;
/** Where things are inside that space: the token after attending, the neurons, the token after them. */
const AT = { attended: 2.6, neurons: 3.3, written: 6.4 };
const SEG = 10;
/** Side of a plate of patches or neurons. */
const PLATE = 9.8;
const OFF = 1e5;
/** Pixels kept free on the right for the names of the classes (``.net3d-class`` in index.css). */
const NAMES = 230;

export interface FrameValues {
  /** ``[block * neurons + j]``: brightness of each neuron, 0 to 1. */
  neurons: Float32Array;
  /** ``[block * patches + i]``: brightness of each patch, 0 to 1. */
  patches: Float32Array;
  /** Share of what each neuron adds to the class token, 0 to 1 (which links are drawn). */
  contrib: Float32Array;
  probs: number[];
}

export type Picked = { kind: "neuron" | "patch"; block: number; index: number };

export interface OverviewOptions {
  shape: FlowShape;
  classes: string[];
  imageLabel: string;
  blockTitle: (n: number) => string;
  onBlock: (block: number) => void;
}

const LIT = `float lit(float x){ float d = uWave - x; return d < 0. ? .10 : 1. + 1.6 * exp(-d * .45); }`;

/** The whole network: per block, the patches the class token looks at (above) and every MLP neuron
 * (below), joined by the class token, which is the thread that ends in the answer. */
export class Overview {
  private readonly uniforms: { uWave: { value: number }; uPx: { value: number }; uPicked: { value: number } };
  private readonly neuronAt: Float32Array;
  private readonly neuronValue: THREE.BufferAttribute;
  private readonly patchAt: Float32Array;
  private readonly patchValue: THREE.InstancedBufferAttribute;
  private readonly links: { at: THREE.BufferAttribute; value: THREE.BufferAttribute; kind: THREE.BufferAttribute };
  private readonly outputs: THREE.Mesh<THREE.SphereGeometry, THREE.MeshBasicMaterial>[];
  private readonly outputLabels: HTMLElement[];
  private readonly image: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  private readonly end: number;
  private readonly cols: number;
  private readonly patches: number;
  private target: FrameValues | null = null;
  private running = false;

  constructor(private readonly stage: Stage, private readonly o: OverviewOptions) {
    const { shape: s } = o;
    const { blocks: B, units: U } = s;
    const [gh = 1, gw = 1] = s.grid;
    this.end = B * SPACING + 3;
    this.patches = gh * gw;
    this.cols = neuronPlate(U).cols;
    this.uniforms = { uWave: { value: OFF }, uPx: stage.pixels, uPicked: { value: -1 } };
    const scene = stage.scene;

    // Neurons: one round point each, additive so that the active ones glow.
    this.neuronAt = new Float32Array(B * U * 3);
    const ids = new Float32Array(B * U);
    for (let b = 0; b < B; b++)
      for (let j = 0; j < U; j++) {
        this.neuronAt.set(this.neuronPlace(b, j), (b * U + j) * 3);
        ids[b * U + j] = b * U + j;
      }
    const ng = new THREE.BufferGeometry();
    this.neuronValue = new THREE.BufferAttribute(new Float32Array(B * U), 1);
    ng.setAttribute("position", new THREE.BufferAttribute(this.neuronAt, 3));
    ng.setAttribute("value", this.neuronValue);
    ng.setAttribute("id", new THREE.BufferAttribute(ids, 1));
    const pitch = (PLATE * 1.18) / this.cols;
    scene.add(
      new THREE.Points(
        ng,
        new THREE.ShaderMaterial({
          uniforms: this.uniforms,
          transparent: true,
          depthWrite: false,
          blending: THREE.AdditiveBlending,
          vertexShader: `attribute float value, id; uniform float uWave, uPx, uPicked; varying float v, l, k, size; ${LIT}
            void main(){ v = value; l = lit(position.x); k = abs(id - uPicked) < .5 ? 1. : 0.;
              vec4 p = modelViewMatrix * vec4(position, 1.); gl_Position = projectionMatrix * p;
              size = .84 + 3. * v + k * 3.4; gl_PointSize = max(1.5, uPx * ${pitch.toFixed(4)} * size / -p.z); }`,
          fragmentShader: `varying float v, l, k, size;
            void main(){ float r = length(gl_PointCoord - .5) * 2.; if (r > 1.) discard;
              float R = .76 / size; float core = 1. - smoothstep(R * .8, R * 1.15, r); float halo = v * pow(1. - r, 2.4) * .55;
              vec3 c = v < .5 ? mix(vec3(.10,.145,.20), vec3(.31,.57,.90), v * 2.) : mix(vec3(.31,.57,.90), vec3(.92,.96,1.), v * 2. - 1.);
              float ring = k * smoothstep(.72, .8, r) * (1. - smoothstep(.9, 1., r));
              gl_FragColor = vec4(c * (core + halo) * l + ring, 1.); }`,
        }),
      ),
    );

    // Patches: one tile each, where they are in the image.
    this.patchAt = new Float32Array(B * this.patches * 3);
    for (let b = 0; b < B; b++) for (let i = 0; i < this.patches; i++) this.patchAt.set(this.patchPlace(b, i), (b * this.patches + i) * 3);
    const side = (PLATE / Math.max(gh, gw)) * 0.89;
    const tile = new THREE.PlaneGeometry(side, side).rotateY(-Math.PI / 2);
    const pg = new THREE.InstancedBufferGeometry();
    pg.index = tile.index;
    pg.setAttribute("position", tile.getAttribute("position"));
    pg.setAttribute("place", new THREE.InstancedBufferAttribute(this.patchAt, 3));
    this.patchValue = new THREE.InstancedBufferAttribute(new Float32Array(B * this.patches), 1);
    pg.setAttribute("value", this.patchValue);
    pg.instanceCount = B * this.patches;
    const tiles = new THREE.Mesh(
      pg,
      new THREE.ShaderMaterial({
        uniforms: this.uniforms,
        side: THREE.DoubleSide,
        transparent: true,
        vertexShader: `attribute vec3 place; attribute float value; uniform float uWave; varying float v, l; ${LIT}
          void main(){ v = value; l = lit(place.x); gl_Position = projectionMatrix * modelViewMatrix * vec4(position + place, 1.); }`,
        fragmentShader: `varying float v, l;
          void main(){ vec3 c = v < .5 ? mix(vec3(.13,.095,.08), vec3(.90,.47,.24), v * 2.) : mix(vec3(.90,.47,.24), vec3(1.,.93,.86), v * 2. - 1.);
            gl_FragColor = vec4(c * min(l, 1.5), .55 + .45 * v); }`,
      }),
    );
    tiles.frustumCulled = false;
    scene.add(tiles);

    // Links into the class token, and from it to the classes.
    const n = (B * LINKS * 2 + o.classes.length) * SEG * 2;
    const lg = new THREE.BufferGeometry();
    this.links = {
      at: new THREE.BufferAttribute(new Float32Array(n * 3), 3),
      value: new THREE.BufferAttribute(new Float32Array(n), 1),
      kind: new THREE.BufferAttribute(new Float32Array(n), 1),
    };
    lg.setAttribute("position", this.links.at);
    lg.setAttribute("value", this.links.value);
    lg.setAttribute("kind", this.links.kind);
    const lines = new THREE.LineSegments(
      lg,
      new THREE.ShaderMaterial({
        uniforms: this.uniforms,
        transparent: true,
        depthWrite: false,
        depthTest: false,
        blending: THREE.AdditiveBlending,
        vertexShader: `attribute float value, kind; uniform float uWave; varying float v, k, l;
          void main(){ v = value; k = kind; float d = uWave - position.x; l = d < 0. ? 0. : .55 + 2. * exp(-d * .5);
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }`,
        fragmentShader: `varying float v, k, l;
          void main(){ vec3 c = k < .5 ? vec3(.94,.54,.31) : k < 1.5 ? vec3(.42,.66,.94) : vec3(.9); gl_FragColor = vec4(c * v * l, 1.); }`,
      }),
    );
    lines.frustumCulled = false;
    scene.add(lines);

    // The class token between the operations, and the residual thread it travels on.
    const beads: number[] = [];
    for (let b = 0; b < B; b++) beads.push(...this.bead(b, 0), ...this.bead(b, 1));
    const bg = new THREE.BufferGeometry();
    bg.setAttribute("position", new THREE.Float32BufferAttribute(beads, 3));
    scene.add(
      new THREE.Points(
        bg,
        new THREE.ShaderMaterial({
          uniforms: this.uniforms,
          transparent: true,
          depthWrite: false,
          blending: THREE.AdditiveBlending,
          vertexShader: `uniform float uWave, uPx; varying float l; ${LIT}
            void main(){ l = lit(position.x); vec4 p = modelViewMatrix * vec4(position, 1.); gl_Position = projectionMatrix * p; gl_PointSize = uPx * .85 / -p.z; }`,
          fragmentShader: `varying float l;
            void main(){ float r = length(gl_PointCoord - .5) * 2.; gl_FragColor = vec4(vec3(.95) * (1. - smoothstep(.45, .6, r) + .25 * max(0., 1. - r)) * min(l, 1.6), 1.); }`,
        }),
      ),
    );
    scene.add(wire([[0, 0.1, 0], [this.end - 3, 0.1, 0]], 0x5a6672));

    // The image and how it is cut.
    this.image = new THREE.Mesh(new THREE.PlaneGeometry(11, 11), new THREE.MeshBasicMaterial({ color: 0x222a33, side: THREE.DoubleSide }));
    this.image.rotation.y = -Math.PI / 2;
    this.image.position.set(-13, 6.3, 0);
    scene.add(this.image);
    const half = PLATE / 2;
    for (const [y, z] of [[1, -1], [1, 1], [-1, -1], [-1, 1]] as const)
      scene.add(wire([[-13, 6.3 + y * 5.5, z * 5.5], [0, 6.3 + y * half, z * half]], 0x3d4650));
    stage.label(o.imageLabel, [-13, 0.6, 0], { side: "under" });
    for (let b = 0; b < B; b++)
      stage.label(String(b + 1), [b * SPACING + 2, 12.8, 0], { button: () => o.onBlock(b), title: o.blockTitle(b + 1) });

    const C = o.classes.length;
    this.outputs = o.classes.map((_, i) => {
      const m = new THREE.Mesh(new THREE.SphereGeometry(1, 20, 14), new THREE.MeshBasicMaterial());
      m.position.set(...this.classPlace(i));
      scene.add(m);
      return m;
    });
    this.outputLabels = o.classes.map((c, i) =>
      stage.label(c, this.classPlace(i), {
        side: "right",
        className: "net3d-class",
        // With many classes only the likely ones are named, so that the names do not overlap.
        shown: () => stage.camera.aspect > 1.1 && (C <= 10 || this.rank(i) < 4),
      }),
    );
  }

  private rank(i: number): number {
    const p = this.target?.probs ?? [];
    return p.filter((v) => v > (p[i] ?? 0)).length;
  }

  private bead(b: number, half: 0 | 1): Vec3 {
    return [b * SPACING + (half ? AT.written : AT.attended), 0.1, 0];
  }

  private neuronPlace(b: number, j: number): Vec3 {
    const pitch = (PLATE * 1.18) / this.cols;
    return [b * SPACING + AT.neurons, -1.9 - Math.floor(j / this.cols) * pitch, ((j % this.cols) - (this.cols - 1) / 2) * pitch];
  }

  private patchPlace(b: number, i: number): Vec3 {
    const [gh = 1, gw = 1] = this.o.shape.grid;
    const pitch = PLATE / Math.max(gh, gw);
    return [b * SPACING, 6.3 + ((gh - 1) / 2 - Math.floor(i / gw)) * pitch, ((i % gw) - (gw - 1) / 2) * pitch];
  }

  private classPlace(i: number): Vec3 {
    const n = this.o.classes.length;
    const gap = Math.min(2.5, 17 / Math.max(1, n - 1));
    return [this.end + 7, ((n - 1) / 2 - i) * gap, 0];
  }

  setImage(src: string | null): void {
    const mat = this.image.material;
    mat.map?.dispose();
    mat.map = null;
    if (src) {
      mat.map = new THREE.TextureLoader().load(src, () => this.stage.draw());
      mat.map.magFilter = THREE.NearestFilter;
    }
    mat.color.set(src ? 0xffffff : 0x222a33);
    mat.needsUpdate = true;
  }

  setPicked(neuron: { block: number; index: number } | null): void {
    this.uniforms.uPicked.value = neuron ? neuron.block * this.o.shape.units + neuron.index : -1;
    this.stage.draw();
  }

  setFrame(f: FrameValues): void {
    this.target = f;
    const { blocks: B, units: U } = this.o.shape;
    let n = 0;
    for (let b = 0; b < B; b++) {
      for (const i of topIndices(f.patches, b * this.patches, this.patches, LINKS))
        this.link(n++, this.patchPlace(b, i), this.bead(b, 0), 0.7 * f.patches[b * this.patches + i]! ** 1.3, 0);
      for (const j of topIndices(f.contrib, b * U, U, LINKS))
        this.link(n++, this.neuronPlace(b, j), this.bead(b, 1), 0.7 * f.contrib[b * U + j]! ** 1.3, 1);
      n = (b + 1) * LINKS * 2;                             // a grid with fewer than LINKS patches
    }
    f.probs.forEach((p, i) => {
      this.link(n++, [this.end - 3, 0.1, 0], this.classPlace(i), p, 2);
      const g = 0.16 + 0.84 * p;
      const ball = this.outputs[i];
      if (!ball) return;
      ball.material.color.setRGB(g, g, g);
      ball.scale.setScalar((0.42 + 0.75 * p) * Math.min(1, 9 / this.o.classes.length));
    });
    for (const a of Object.values(this.links)) a.needsUpdate = true;
    this.stage.draw();
  }

  /** Text next to each class (its probability), dimmed by how unlikely it is. */
  setAnswers(text: string[]): void {
    this.outputLabels.forEach((el, i) => {
      el.textContent = text[i] ?? "";
      el.style.opacity = String(0.45 + 0.55 * (this.target?.probs[i] ?? 0));
    });
  }

  private link(n: number, a: Vec3, b: Vec3, value: number, kind: number): void {
    const at = (t: number): Vec3 => {
      const e = t * t * (3 - 2 * t);
      return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * e, a[2] + (b[2] - a[2]) * e];
    };
    for (let i = 0; i < SEG; i++) {
      const k = (n * SEG + i) * 2;
      this.links.at.setXYZ(k, ...at(i / SEG));
      this.links.at.setXYZ(k + 1, ...at((i + 1) / SEG));
      for (const q of [k, k + 1]) {
        this.links.value.setX(q, value);
        this.links.kind.setX(q, kind);
      }
    }
  }

  /** Sends the image through the network once (nothing with reduced motion). */
  signal(): void {
    if (this.stage.still) return;
    this.uniforms.uWave.value = -14;
    this.running = true;
  }

  lightAll(): void {
    this.running = false;
    this.uniforms.uWave.value = OFF;
    this.stage.draw();
  }

  tick(dt: number): boolean {
    let moved = false;
    if (this.running) {
      this.uniforms.uWave.value += dt * 24;
      if (this.uniforms.uWave.value > this.end + 30) this.lightAll();
      moved = true;
    }
    if (!this.target) return moved;
    // A short fade between two snapshots; the values in between are only the transition.
    const k = this.stage.still ? 1 : Math.min(1, dt * 10);
    for (const [attr, to] of [[this.neuronValue, this.target.neurons], [this.patchValue, this.target.patches]] as const) {
      const now = attr.array as Float32Array;
      let changed = false;
      for (let i = 0; i < now.length; i++) {
        const d = to[i]! - now[i]!;
        if (d === 0) continue;
        now[i] = Math.abs(d) < 0.004 ? to[i]! : now[i]! + d * k;
        changed = true;
      }
      if (changed) attr.needsUpdate = moved = true;
    }
    return moved;
  }

  view(): { eye: Vec3; target: Vec3 } {
    const wide = this.stage.camera.aspect > 1.1;
    const last = wide ? this.end : Math.min(this.end, 58);
    const pts: Vec3[] = [[-13, 12, 6], [-13, -0.8, 6], [-13, 12, -6], [-13, -0.8, -6], [4, -11, 6], [4, 13, 5], [last, -11, 6], [last, -11, -6], [last, 13, -5]];
    if (wide) pts.push(this.classPlace(0), this.classPlace(this.o.classes.length - 1));
    return this.stage.fit(pts, wide ? [-0.62, 0.26, 0.76] : [-0.86, 0.42, 0.6], { bottom: 0.05, top: 0.05, right: wide ? NAMES / this.stage.host.clientWidth : 0 });
  }

  /** The neuron or patch nearest to the pointer (within a few pixels). */
  pick(x: number, y: number): Picked | null {
    const { clientWidth: w, clientHeight: h } = this.stage.host;
    const m = new THREE.Matrix4().multiplyMatrices(this.stage.camera.projectionMatrix, this.stage.camera.matrixWorldInverse);
    const p = new THREE.Vector4();
    let best: Picked | null = null;
    let near = 81;
    for (const [at, kind, size] of [[this.neuronAt, "neuron", this.o.shape.units], [this.patchAt, "patch", this.patches]] as const)
      for (let k = 0; k < at.length / 3; k++) {
        p.set(at[3 * k]!, at[3 * k + 1]!, at[3 * k + 2]!, 1).applyMatrix4(m);
        if (p.w <= 0) continue;
        const d = (((p.x / p.w + 1) * w) / 2 - x) ** 2 + (((1 - p.y / p.w) * h) / 2 - y) ** 2;
        if (d < near) {
          near = d;
          best = { kind, block: Math.floor(k / size), index: k % size };
        }
      }
    return best;
  }
}

export function wire(points: Vec3[], color: number): THREE.Line {
  return new THREE.Line(new THREE.BufferGeometry().setFromPoints(points.map((p) => new THREE.Vector3(...p))), new THREE.LineBasicMaterial({ color }));
}
