import * as THREE from "three";
import { Stage, type Vec3 } from "../net3d/stage";
import { outside, reach } from "./data";

/** Half the side of the box the cloud is scaled to. */
const HALF = 10;
const TRAVEL = 0.75;                                     // seconds from one epoch to the next
const BOX = 0x23282f;

/** The images of a run as points in a box. An epoch is a set of positions: going to another moves the points
 * there. Knows nothing of React nor of what the colours mean. */
export class CloudScene {
  private readonly stage: Stage;
  private frames: Float32Array[] = [];
  private n = 0;
  private points: THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial> | null = null;
  private trail: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial> | null = null;
  private ring: THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial> | null = null;
  private from: Float32Array = new Float32Array(0);
  private to: Float32Array = new Float32Array(0);
  private t = 1;
  private selected: number | null = null;
  private spinning = false;

  /** Throws when the browser has no WebGL. */
  constructor(host: HTMLElement, label: string) {
    this.stage = new Stage(host, label);
    this.stage.onTick = (dt) => this.tick(dt);
    this.stage.onResize = () => this.recenter(true);
  }

  dispose(): void {
    this.stage.dispose();
  }

  /** Every epoch, in order. With the same number of points the camera stays where it is. */
  setFrames(xyz: Float32Array[]): void {
    const scale = HALF / reach(xyz.map((f) => ({ xyz: f })));
    this.frames = xyz.map((f) => f.map((v) => v * scale));
    const n = (xyz[0]?.length ?? 0) / 3;
    if (n !== this.n) this.build(n);
    this.follow();
  }

  private build(n: number): void {
    this.n = n;
    this.stage.clear();
    const box = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(2 * HALF, 2 * HALF, 2 * HALF)), new THREE.LineBasicMaterial({ color: BOX }));
    const dots = new THREE.BufferGeometry();
    dots.setAttribute("position", new THREE.BufferAttribute(new Float32Array(n * 3), 3));
    dots.setAttribute("tint", new THREE.BufferAttribute(new Float32Array(n * 3).fill(0.7), 3));
    dots.setAttribute("lit", new THREE.BufferAttribute(new Float32Array(n).fill(1), 1));
    this.points = new THREE.Points(dots, this.disc(false));
    const one = new THREE.BufferGeometry();
    one.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3), 3));
    one.setAttribute("tint", new THREE.BufferAttribute(new Float32Array([1, 1, 1]), 3));
    one.setAttribute("lit", new THREE.BufferAttribute(new Float32Array([1]), 1));
    this.ring = new THREE.Points(one, this.disc(true));
    this.trail = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0xffffff }));
    this.ring.visible = this.trail.visible = false;
    for (const o of [this.points, this.ring, this.trail]) o.frustumCulled = false;
    this.stage.scene.add(box, this.points, this.trail, this.ring);
    this.to = new Float32Array(0);
    this.recenter(true);
  }

  /** Round points whose size follows the distance; the ones that do not stand out sink into the ground. */
  private disc(ring: boolean): THREE.ShaderMaterial {
    return new THREE.ShaderMaterial({
      uniforms: { pixels: this.stage.pixels },
      vertexShader: `attribute vec3 tint; attribute float lit; uniform float pixels; varying vec3 c;
        void main(){ vec4 p = modelViewMatrix * vec4(position, 1.);
          float far = clamp((-p.z - length(cameraPosition)) / 22. + .5, 0., 1.);
          c = mix(vec3(.12, .14, .17), tint, lit > .5 ? mix(1., .6, far) : .16);
          gl_PointSize = max(${ring ? "14." : "3."}, pixels * ${ring ? "1.0" : "(lit > .5 ? .46 : .3)"} / -p.z);
          gl_Position = projectionMatrix * p;
          if (lit < .5) gl_Position.z = gl_Position.w * .9999; }`,      // the dim ones never cover the others
      fragmentShader: `varying vec3 c; void main(){ float d = length(gl_PointCoord - .5) * 2.;
          if (d > 1. ${ring ? "|| d < .78" : ""}) discard;
          gl_FragColor = vec4(${ring ? "c" : "c * (1. - .35 * smoothstep(.75, 1., d))"}, 1.); }`,
    });
  }

  setLook(colours: Float32Array, lit: Uint8Array): void {
    const g = this.points?.geometry;
    if (!g || lit.length !== this.n) return;
    (g.getAttribute("tint") as THREE.BufferAttribute).copyArray(colours).needsUpdate = true;
    (g.getAttribute("lit") as THREE.BufferAttribute).copyArray(lit).needsUpdate = true;
    this.stage.draw();
  }

  /** Takes the points to an epoch, from wherever they are now. */
  setEpoch(i: number): void {
    const next = this.frames[i];
    if (!next || !this.points) return;
    const first = !this.to.length;
    this.from = Float32Array.from(this.points.geometry.getAttribute("position").array);
    this.to = next;
    this.t = first || this.stage.still ? 1 : 0;
    if (this.t === 1) this.put(1);
    this.stage.draw();
  }

  /** The image that is followed: a ring around it and its way through the epochs. */
  setSelected(i: number | null): void {
    this.selected = i;
    this.follow();
  }

  /** A slow turn while the training plays: with a still camera the depth is not seen. */
  spin(on: boolean): void {
    this.spinning = on && !this.stage.still;
  }

  private follow(): void {
    if (!this.trail || !this.ring) return;
    const i = this.selected;
    this.trail.visible = this.ring.visible = i !== null && i < this.n;
    if (i !== null && i < this.n) {
      this.trail.geometry.dispose();
      this.trail.geometry = new THREE.BufferGeometry().setFromPoints(this.frames.map((f) => new THREE.Vector3(...f.subarray(i * 3, i * 3 + 3))));
      this.mark();
    }
    this.stage.draw();
  }

  private mark(): void {
    if (this.selected === null || !this.ring || !this.points) return;
    const at = this.points.geometry.getAttribute("position").array.slice(this.selected * 3, this.selected * 3 + 3);
    (this.ring.geometry.getAttribute("position") as THREE.BufferAttribute).copyArray(at).needsUpdate = true;
  }

  private put(e: number): void {
    const at = this.points!.geometry.getAttribute("position") as THREE.BufferAttribute;
    for (let k = 0; k < this.to.length; k++) at.array[k] = this.from[k]! + (this.to[k]! - this.from[k]!) * e;
    at.needsUpdate = true;
    this.mark();
  }

  private tick(dt: number): boolean {
    let busy = false;
    if (this.t < 1 && this.points) {
      this.t = Math.min(1, this.t + dt / TRAVEL);
      this.put(this.t * this.t * (3 - 2 * this.t));
      busy = true;
    }
    if (this.spinning) {
      this.stage.camera.position.sub(this.stage.controls.target).applyAxisAngle(new THREE.Vector3(0, 1, 0), dt * 0.16).add(this.stage.controls.target);
      this.stage.controls.update();
      busy = true;
    }
    return busy;
  }

  recenter(jump = false): void {
    if (!this.points) return;
    const s = HALF * 0.86;
    const corners = [-s, s].flatMap((x) => [-s, s].flatMap((y) => [-s, s].map((z): Vec3 => [x, y, z])));
    this.stage.go(this.stage.fit([...corners, ...outside(this.frames, s, HALF)], [0.55, 0.32, 1], { top: 0.03, bottom: 0.03, left: 0.02, right: 0.02 }), jump);
  }

  /** The image under the pointer, or the nearest within a few pixels. */
  pick(e: PointerEvent): { index: number; x: number; y: number; left: boolean } | null {
    if (!this.points || e.target !== this.stage.renderer.domElement) return null;
    const { x, y } = this.stage.at(e);
    const { clientWidth: w, clientHeight: h } = this.stage.host;
    const at = this.points.geometry.getAttribute("position");
    const lit = this.points.geometry.getAttribute("lit");
    const p = new THREE.Vector3();
    let best: { index: number; d: number } | null = null;
    for (let i = 0; i < this.n; i++) {
      if (!lit.getX(i)) continue;
      p.fromBufferAttribute(at, i).project(this.stage.camera);
      const d = Math.hypot(((p.x + 1) * w) / 2 - x, ((1 - p.y) * h) / 2 - y) + p.z;     // of two together, the one in front
      if (p.z < 1 && d < (best?.d ?? (e.pointerType === "touch" ? 20 : 11))) best = { index: i, d };
    }
    return best && { index: best.index, x, y, left: x > w - 260 };
  }
}
