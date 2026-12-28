import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { crowded, over, stagger, type Tag } from "./layout";

export type Vec3 = [number, number, number];
export interface View {
  eye: Vec3;
  target: Vec3;
}

type Side = "centre" | "right" | "over" | "under" | "corner";
const SHIFT: Record<Side, string> = {
  centre: "translate(-50%, -50%)",
  right: "translate(14px, -50%)",
  over: "translate(-50%, calc(-100% - 4px))",
  under: "translate(-50%, 4px)",
  corner: "translate(0, calc(-100% - 6px))",
};

interface Label {
  el: HTMLElement;
  at: THREE.Vector3;
  /** Where the text goes: centred on the point, to its right, over it or under it. */
  side: Side;
  /** World width of what it names: with little room on the screen only the name stays. */
  width: number;
  shown: () => boolean;
  /** ``moves``: before touching another it loses its note, goes further down or is not shown.
   * ``yields``: it is not shown if one of those still touches it. */
  room?: "moves" | "yields";
  /** Its size in pixels with the note and without it, once measured. */
  sizes?: [number, number][];
}

const TIGHT = "net3d-tight";
/** Longest label to the right of its point, in pixels; near the edge it is cut with an ellipsis. */
const RIGHT = 158;
const FOV = 24;
export const BACKGROUND = 0x0b0e12;

/** A three.js canvas with orbit controls, HTML labels stuck to points of the scene, camera flights
 * and a loop that only draws when something changed. */
export class Stage {
  readonly renderer: THREE.WebGLRenderer;
  readonly camera = new THREE.PerspectiveCamera(FOV, 1, 0.5, 4000);
  readonly controls: OrbitControls;
  readonly still: boolean;
  scene = new THREE.Scene();
  /** Called on every frame with the seconds since the last one; returns whether to keep drawing. */
  onTick: (dt: number) => boolean = () => false;
  /** Pixels per world unit at distance 1: turns world sizes into point sizes. */
  readonly pixels = { value: 1 };
  onResize: () => void = () => {};
  private labels: Label[] = [];
  private flight: { a: THREE.Vector3; b: THREE.Vector3; c: THREE.Vector3; d: THREE.Vector3; t: number } | null = null;
  private dirty = true;
  private frame = 0;
  private last = 0;
  private observer: ResizeObserver;

  constructor(readonly host: HTMLElement, label: string) {
    THREE.ColorManagement.enabled = false;
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
    this.renderer.setClearColor(BACKGROUND);
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    const canvas = this.renderer.domElement;
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", label);
    canvas.style.display = "block";
    host.prepend(canvas);
    this.still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.zoomToCursor = true;
    this.controls.addEventListener("change", () => this.draw());
    canvas.addEventListener("pointerdown", () => (this.flight = null));
    canvas.addEventListener("wheel", () => (this.flight = null), { passive: true });
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(host);
    void document.fonts?.ready.then(this.forgetSizes);
    this.resize();
    this.frame = requestAnimationFrame(this.tick);
  }

  draw(): void {
    this.dirty = true;
  }

  /** The text may wrap another way: after a change of size or when the font of the page arrives. */
  private forgetSizes = (): void => {
    this.labels.forEach((l) => delete l.sizes);
    this.draw();
  };

  private resize(): void {
    const { clientWidth: w, clientHeight: h } = this.host;
    if (!w || !h) return;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.pixels.value = (h * this.renderer.getPixelRatio()) / (2 * Math.tan((FOV * Math.PI) / 360));
    this.forgetSizes();
    this.onResize();
    this.draw();
  }

  label(text: string, at: Vec3, opts: { side?: Side; width?: number; button?: () => void; title?: string; className?: string; shown?: () => boolean; room?: "moves" | "yields" } = {}): HTMLElement {
    const el = document.createElement(opts.button ? "button" : "span");
    el.className = `net3d-label ${opts.className ?? ""}`;
    el.textContent = text;
    if (opts.title) el.title = opts.title;
    if (opts.button) {
      (el as HTMLButtonElement).type = "button";
      el.setAttribute("aria-label", opts.title ?? text);
      el.addEventListener("click", opts.button);
    }
    this.host.append(el);
    this.labels.push({ el, at: new THREE.Vector3(...at), side: opts.side ?? "centre", width: opts.width ?? 0, shown: opts.shown ?? (() => true), room: opts.room });
    return el;
  }

  /** Changes the text of a label, whose size has to be measured again. ``note``: a smaller line under it, that goes
   * when there is no room. */
  rename(el: HTMLElement, text: string, note?: string): void {
    el.textContent = text;
    if (note) {
      const small = document.createElement("small");
      small.textContent = note;
      el.append(small);
    }
    delete this.labels.find((l) => l.el === el)?.sizes;
    this.draw();
  }

  /** Empties the scene (and frees its GPU memory) to build another one. */
  clear(): void {
    this.labels.forEach((l) => l.el.remove());
    this.labels = [];
    this.scene.traverse((o) => {
      const m = o as THREE.Mesh;
      m.geometry?.dispose();
      for (const mat of m.material ? [m.material].flat() : []) {
        const maps = [(mat as THREE.MeshBasicMaterial).map, (mat as THREE.ShaderMaterial).uniforms?.map?.value as THREE.Texture | undefined];
        maps.forEach((t) => t?.dispose());
        mat.dispose();
      }
    });
    this.scene = new THREE.Scene();
    this.draw();
  }

  dispose(): void {
    cancelAnimationFrame(this.frame);
    this.observer.disconnect();
    this.clear();
    this.controls.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }

  /** The closest view along ``direction`` in which every point fits, leaving free the fractions of
   * the width and height in ``pad``. */
  fit(points: Vec3[], direction: Vec3, pad: { left?: number; right?: number; top?: number; bottom?: number } = {}): View {
    const d = new THREE.Vector3(...direction).normalize();
    const pts = points.map((p) => new THREE.Vector3(...p));
    const target = pts.reduce((a, p) => a.add(p), new THREE.Vector3()).divideScalar(pts.length);
    const cam = new THREE.PerspectiveCamera(FOV, this.camera.aspect, 0.5, 8000);
    const { left = 0.04, right = 0.04, top = 0.08, bottom = 0.1 } = pad;
    let dist = 60;
    for (let i = 0; i < 80; i++) {
      cam.position.copy(target).addScaledVector(d, dist);
      cam.lookAt(target);
      cam.updateMatrixWorld();
      let [l, r, b, t] = [Infinity, -Infinity, Infinity, -Infinity];
      for (const p of pts) {
        const q = p.clone().project(cam);
        [l, r, b, t] = [Math.min(l, q.x), Math.max(r, q.x), Math.min(b, q.y), Math.max(t, q.y)];
      }
      const need = Math.max((r - l) / (2 - 2 * (left + right)), (t - b) / (2 - 2 * (top + bottom)));
      const half = dist * Math.tan((FOV * Math.PI) / 360);
      const dx = (l + r) / 2 - (left - right);
      const dy = (b + t) / 2 - (bottom - top);
      target.addScaledVector(new THREE.Vector3().setFromMatrixColumn(cam.matrixWorld, 0), dx * half * cam.aspect * 0.6);
      target.addScaledVector(new THREE.Vector3().setFromMatrixColumn(cam.matrixWorld, 1), dy * half * 0.6);
      dist = Math.max(0.6, dist * (1 + (need - 1) * 0.5));
    }
    return { eye: target.clone().addScaledVector(d, dist).toArray() as Vec3, target: target.toArray() as Vec3 };
  }

  go(v: View, jump = false): void {
    if (jump || this.still) {
      this.flight = null;
      this.camera.position.set(...v.eye);
      this.controls.target.set(...v.target);
      this.controls.update();
      this.draw();
      return;
    }
    this.flight = { a: this.camera.position.clone(), b: new THREE.Vector3(...v.eye), c: this.controls.target.clone(), d: new THREE.Vector3(...v.target), t: 0 };
  }

  /** Pointer position in pixels of the canvas. */
  at(e: PointerEvent): { x: number; y: number } {
    const r = this.renderer.domElement.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  }

  private tick = (now: number): void => {
    this.frame = requestAnimationFrame(this.tick);
    const dt = Math.min(0.05, (now - this.last) / 1000);
    this.last = now;
    if (this.flight) {
      const f = this.flight;
      f.t = Math.min(1, f.t + dt / 0.9);
      const e = f.t * f.t * (3 - 2 * f.t);
      this.camera.position.lerpVectors(f.a, f.b, e);
      this.controls.target.lerpVectors(f.c, f.d, e);
      this.controls.update();
      if (f.t === 1) this.flight = null;
      this.dirty = true;
    }
    if (this.onTick(dt)) this.dirty = true;
    if (!this.dirty) return;
    this.dirty = false;
    this.renderer.render(this.scene, this.camera);
    this.place();
  };

  private place(): void {
    const { clientWidth: w, clientHeight: h } = this.host;
    const p = new THREE.Vector3();
    const moving: { l: Label; x: number; y: number; tight: boolean }[] = [];
    const yielding: { l: Label; tag: Tag }[] = [];
    for (const l of this.labels) {
      p.copy(l.at).project(this.camera);
      const on = p.z < 1 && Math.abs(p.x) < 1.02 && p.y > -1.02 && p.y < (l.side === "over" ? 0.92 : 1.02) && l.shown();
      l.el.style.visibility = on ? "visible" : "hidden";
      if (!on) continue;
      const [x, y] = [((p.x + 1) * w) / 2, ((1 - p.y) * h) / 2];
      const tight = !!l.width && (l.width * this.pixels.value) / this.renderer.getPixelRatio() / this.camera.position.distanceTo(l.at) < 58;
      if (l.room === "moves") {
        moving.push({ l, x, y, tight });
        continue;
      }
      this.put(l, x, y, tight, w);
      if (l.room === "yields") {
        const [width, height] = this.sizes(l)[0]!;
        yielding.push({ l, tag: { x: x + width / 2, y: y - height - 6, w: width, h: height } });    // "corner": over the point
      }
    }
    const tag = (q: (typeof moving)[number]): Tag => {
      const [width, height] = this.sizes(q.l)[q.tight ? 1 : 0]!;
      return { x: q.x, y: q.y + 4, w: width, h: height };       // "under": 4 px below the point
    };
    crowded(moving.map(tag), yielding.map((q) => q.tag)).forEach((hit, i) => (moving[i]!.tight ||= hit));
    stagger(moving.map(tag)).forEach((down, i) => {
      const q = moving[i]!;
      if (down === null) {
        q.l.el.style.visibility = "hidden";
        return;
      }
      this.put(q.l, q.x, q.y + down, q.tight, w);
      const at = tag(q);
      for (const y of yielding) if (over({ ...at, y: at.y + down }, y.tag)) y.l.el.style.visibility = "hidden";
    });
  }

  /** ``w``: width of the canvas, already read: asking the page again here would lay it out per label. */
  private put(l: Label, x: number, y: number, tight: boolean, w: number): void {
    if (l.width) l.el.classList.toggle(TIGHT, tight);
    if (l.side === "right") l.el.style.maxWidth = `${Math.min(RIGHT, Math.max(0, Math.round(w - x - 20)))}px`;
    l.el.style.transform = `translate(${x}px, ${y}px) ${SHIFT[l.side]}`;
  }

  /** Measured once: reading a size on every frame would lay the page out again each time. */
  private sizes(l: Label): [number, number][] {
    l.sizes ??= [false, true].map((tight) => {
      l.el.classList.toggle(TIGHT, tight);
      return [l.el.offsetWidth, l.el.offsetHeight];
    });
    return l.sizes;
  }
}
