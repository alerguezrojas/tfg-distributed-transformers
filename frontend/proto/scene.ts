import * as THREE from "three";
import { Stage, type Vec3 } from "../src/lib/net3d/stage";

export interface Data {
  classes: string[]; cls: number[]; epochs: number[]; blocks: number; chance: number;
  pos: Record<string, Float32Array>; order: Record<string, number[]>; drift: Record<string, number[]>; ok: Record<string, boolean[]>;
}
const GAP = 9, SIDE = 6.2, CLIP = 2, TRAVEL = 0.9;

/** One sheet per block, one behind the other along x; the images of the run on each of them. */
export class SheetsScene {
  readonly stage: Stage;
  private points!: THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial>;
  private tubes: THREE.Mesh[] = [];
  private frames: THREE.LineSegments[] = [];
  private glass: THREE.Mesh[] = [];
  private notes: HTMLElement[] = [];
  private thread: THREE.Line | null = null;
  private now = new Float32Array(0); private from = new Float32Array(0); private to = new Float32Array(0);
  private t = 1; private only: number | null = null; private pick: number | null = null; spinning = false;
  constructor(host: HTMLElement, private d: Data, private colour: (c: number) => string) {
    this.stage = new Stage(host, "La red, lámina a lámina");
    this.stage.onTick = (dt) => this.tick(dt);
    this.stage.onResize = () => this.recenter(true);
    this.build();
    this.recenter(true);
  }
  private x(b: number) { return (b - (this.d.blocks - 1) / 2) * GAP; }
  private at(e: number): Float32Array {
    const p = this.d.pos[e]!, n = this.d.cls.length, out = new Float32Array(this.d.blocks * n * 3);
    for (let b = 0; b < this.d.blocks; b++) for (let i = 0; i < n; i++) {
      const k = (b * n + i), u = p[k * 2]!, v = p[k * 2 + 1]!, r = Math.max(1, Math.hypot(u, v) / CLIP);
      out.set([this.x(b), (v / r / CLIP) * SIDE, (-u / r / CLIP) * SIDE], k * 3);
    }
    return out;
  }
  private build() {
    const { blocks, cls } = this.d, n = cls.length, S = this.stage.scene;
    for (let b = 0; b < blocks; b++) {
      const plane = new THREE.PlaneGeometry(2 * SIDE + 1, 2 * SIDE + 1).rotateY(Math.PI / 2);
      const g = new THREE.Mesh(plane, new THREE.MeshBasicMaterial({ color: 0x6f8cff, transparent: true, opacity: 0.05, side: THREE.DoubleSide, depthWrite: false }));
      const f = new THREE.LineSegments(new THREE.EdgesGeometry(plane), new THREE.LineBasicMaterial({ color: 0x23282f }));
      for (const o of [g, f]) o.position.x = this.x(b);
      S.add(g, f); this.glass.push(g); this.frames.push(f);
      this.notes.push(this.stage.label("", [this.x(b), -SIDE - 0.9, SIDE + 0.5], { side: "under" }));
    }
    const g = new THREE.BufferGeometry(), N = blocks * n;
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(N * 3), 3));
    const tint = new Float32Array(N * 3), c = new THREE.Color();
    for (let k = 0; k < N; k++) { c.set(this.colour(cls[k % n]!)); tint.set([c.r, c.g, c.b], k * 3); }
    g.setAttribute("tint", new THREE.BufferAttribute(tint, 3));
    g.setAttribute("lit", new THREE.BufferAttribute(new Float32Array(N).fill(1), 1));
    this.points = new THREE.Points(g, new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, uniforms: { pixels: this.stage.pixels },
      vertexShader: `attribute vec3 tint; attribute float lit; uniform float pixels; varying vec4 c;
        void main(){ vec4 p = modelViewMatrix * vec4(position,1.); c = vec4(tint, lit > .5 ? .9 : .05);
        gl_PointSize = max(2.5, pixels * .36 / -p.z); gl_Position = projectionMatrix * p; }`,
      fragmentShader: `varying vec4 c; void main(){ float d = length(gl_PointCoord - .5) * 2.; if (d > 1.) discard; gl_FragColor = vec4(c.rgb * (1. - .3 * smoothstep(.7, 1., d)), c.a); }`,
    }));
    this.points.frustumCulled = false; S.add(this.points);
    this.tubes = this.d.classes.map((_, k) => {
      const m = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({ color: this.colour(k), transparent: true, opacity: 0.95 }));
      m.frustumCulled = false; S.add(m); return m;
    });
    this.thread = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0xffffff }));
    this.thread.frustumCulled = false; S.add(this.thread);
  }
  setEpoch(i: number) {
    const e = this.d.epochs[i]!; const first = !this.to.length;
    this.from = first ? this.at(e) : this.now.slice(); this.to = this.at(e); this.t = first ? 1 : 0;
    if (first) this.put(1);
    const drift = this.d.drift[e], top = Math.max(...Object.values(this.d.drift).flat());
    this.frames.forEach((f, b) => {
      const q = drift ? Math.sqrt(drift[b]! / top) : 0;
      (f.material as THREE.LineBasicMaterial).color.set(0x2a3038).lerp(new THREE.Color(0x9db2ff), q);
      (this.glass[b]!.material as THREE.MeshBasicMaterial).opacity = 0.03 + 0.2 * q;
      this.stage.rename(this.notes[b]!, `${b + 1}\n${Math.round(this.d.order[e]![b]! * 100)} %`);
    });
    this.stage.draw();
  }
  setOnly(k: number | null) {
    this.only = k; const lit = this.points.geometry.getAttribute("lit") as THREE.BufferAttribute, n = this.d.cls.length;
    for (let i = 0; i < lit.count; i++) lit.setX(i, k === null || this.d.cls[i % n] === k ? 1 : 0);
    lit.needsUpdate = true;
    this.tubes.forEach((m, j) => (m.visible = k === null || j === k)); this.stage.draw();
  }
  setPick(i: number | null) { this.pick = i; this.put(1); this.stage.draw(); }
  /** The middle of each class, sheet by sheet, joined. */
  private put(e: number) {
    const n = this.d.cls.length, B = this.d.blocks, m = this.to.length;
    if (this.now.length !== m) this.now = new Float32Array(m);
    for (let k = 0; k < m; k++) this.now[k] = this.from[k]! + (this.to[k]! - this.from[k]!) * e;
    const p = this.points.geometry.getAttribute("position") as THREE.BufferAttribute; p.copyArray(this.now).needsUpdate = true;
    this.tubes.forEach((mesh, c) => {
      const way: THREE.Vector3[] = [];
      for (let b = 0; b < B; b++) {
        const s = [0, 0]; let q = 0;
        for (let i = 0; i < n; i++) if (this.d.cls[i] === c) { const k = (b * n + i) * 3; s[0]! += this.now[k + 1]!; s[1]! += this.now[k + 2]!; q++; }
        way.push(new THREE.Vector3(this.x(b), s[0]! / q, s[1]! / q));
      }
      mesh.geometry.dispose(); mesh.geometry = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(way, false, "centripetal"), B * 8, 0.11, 8);
    });
    if (this.thread) {
      this.thread.visible = this.pick !== null;
      if (this.pick !== null) { this.thread.geometry.dispose(); this.thread.geometry = new THREE.BufferGeometry().setFromPoints(Array.from({ length: B }, (_, b) => new THREE.Vector3(...this.now.subarray((b * n + this.pick!) * 3, (b * n + this.pick!) * 3 + 3)))); }
    }
  }
  private tick(dt: number) {
    let busy = false;
    if (this.t < 1) { this.t = Math.min(1, this.t + dt / TRAVEL); this.put(this.t * this.t * (3 - 2 * this.t)); busy = true; }
    return busy;
  }
  recenter(jump = false) {
    const X = this.x(this.d.blocks - 1) + 1, s = SIDE + 1;
    const c = [-X, X].flatMap((x) => [-s - 0.6, s].flatMap((y) => [-s, s].map((z): Vec3 => [x, y, z])));
    const tall = this.stage.host.clientHeight > this.stage.host.clientWidth;
    this.stage.go(this.stage.fit(c, tall ? [1.5, 0.45, 0.8] : [1.25, 0.42, 1], { top: 0.04, bottom: 0.06, left: 0.02, right: 0.02 }), jump);
  }
}
