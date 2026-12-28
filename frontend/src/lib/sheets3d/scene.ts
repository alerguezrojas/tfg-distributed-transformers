import * as THREE from "three";
import { Dots, Travel } from "../cloud3d/dots";
import { Stage, type Vec3 } from "../net3d/stage";
import type { Line, Sheets } from "./data";

const GAP = 9;                                           // from one sheet to the next
const SIDE = 6.2;                                        // half a sheet
const CLIP = 2;                                          // mean distances to the centre that fit in it
const DARK = 0x2a3038;
const LIGHT = 0x9db2ff;
const FULL = 0.5;                                        // a change that lights the whole sheet

const per100 = (v: number): string => `${Math.round(100 * v)} %`;

/** One sheet per block, one behind the other, with the images of the run on each. A tube joins the middle of
 * every class; a sheet is lit by how much training has changed it. Knows nothing of React. */
export class SheetsScene {
  private readonly stage: Stage;
  private data: Sheets | null = null;
  private dots: Dots | null = null;
  private rings: Dots | null = null;
  private thread: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial> | null = null;
  private glass: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>[] = [];
  private frames: THREE.LineSegments<THREE.EdgesGeometry, THREE.LineBasicMaterial>[] = [];
  private notes: HTMLElement[] = [];
  private tubes = new THREE.Group();
  private lines: Line[] = [];
  private readonly travel = new Travel(0.9);
  private selected: number | null = null;
  private layer: number | null = null;

  /** Throws when the browser has no WebGL. */
  constructor(host: HTMLElement, label: string) {
    this.stage = new Stage(host, label);
    this.stage.onTick = (dt) => {
      const busy = this.travel.step(dt);
      if (busy) this.put();
      return busy;
    };
    this.stage.onResize = () => this.recenter(true);
  }

  dispose(): void {
    this.stage.dispose();
  }

  /** The run. With the same images and blocks the camera stays where it is. */
  setData(d: Sheets): void {
    const same = this.data?.n === d.n && this.data.blocks.length === d.blocks.length;
    this.data = d;
    if (!same) this.build(d);
  }

  private x(b: number): number {
    return (b - (this.data!.blocks.length - 1) / 2) * GAP;
  }

  private build(d: Sheets): void {
    this.stage.clear();
    this.glass = [];
    this.frames = [];
    this.notes = d.blocks.map((n, b) => {
      const plane = new THREE.PlaneGeometry(2 * SIDE + 1, 2 * SIDE + 1).rotateY(Math.PI / 2);
      const glass = new THREE.Mesh(plane, new THREE.MeshBasicMaterial({ color: 0x6f8cff, transparent: true, opacity: 0.03, side: THREE.DoubleSide, depthWrite: false }));
      const frame = new THREE.LineSegments(new THREE.EdgesGeometry(plane), new THREE.LineBasicMaterial({ color: DARK }));
      glass.position.x = frame.position.x = this.x(b);
      this.stage.scene.add(glass, frame);
      this.glass.push(glass);
      this.frames.push(frame);
      return this.stage.label(String(n), [this.x(b), -SIDE - 0.8, SIDE + 0.5], {
        side: "under", className: "net3d-piece net3d-num", width: GAP * 0.8, room: "moves", shown: () => this.layer === null || this.layer === b,
      });
    });
    this.dots = new Dots(this.stage, d.n * d.blocks.length, { size: [0.36, 0.2] });
    this.rings = new Dots(this.stage, d.blocks.length, { size: [0.9, 0.9], ring: true });
    this.thread = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0xffffff }));
    this.thread.frustumCulled = false;
    this.tubes = new THREE.Group();
    this.stage.scene.add(this.dots.points, this.tubes, this.thread, this.rings.points);
    this.travel.forget();
    this.recenter(true);
  }

  /** Where the images of an epoch go. One beyond the edge stays on it. */
  private places(i: number): Float32Array {
    const { xy } = this.data!.frames[i]!;
    const { n } = this.data!;
    const out = new Float32Array((xy.length / 2) * 3);
    for (let k = 0; k < xy.length / 2; k++) {
      const [u, v] = [xy[2 * k]!, xy[2 * k + 1]!];
      const s = SIDE / CLIP / Math.max(1, Math.hypot(u, v) / CLIP);
      out.set([this.x(Math.floor(k / n)), v * s, -u * s], 3 * k);
    }
    return out;
  }

  setEpoch(i: number): void {
    const frame = this.data?.frames[i];
    if (!frame) return;
    this.travel.go(this.places(i), this.stage.still);
    this.data!.blocks.forEach((n, b) => {
      const q = Math.sqrt(Math.min(1, (frame.change?.[b] ?? 0) / FULL));
      this.frames[b]!.material.color.set(DARK).lerp(new THREE.Color(LIGHT), q);
      this.glass[b]!.material.opacity = 0.03 + 0.17 * q;
      this.stage.rename(this.notes[b]!, String(n), per100(frame.score[b]!));
    });
    this.put();
  }

  setLook(colours: Float32Array, lit: Uint8Array, lines: Line[]): void {
    if (!this.dots || lit.length !== this.data!.n) return;
    this.dots.look(colours, lit);
    this.lines = lines;
    this.join();
    this.stage.draw();
  }

  /** The image that is followed: a ring on every sheet and the thread through them. */
  setSelected(i: number | null): void {
    this.selected = i;
    this.follow();
    this.stage.draw();
  }

  /** One sheet alone, seen from the front, or all of them. */
  setLayer(b: number | null): void {
    if (b === this.layer || !this.dots) return;
    this.layer = b;
    const { n } = this.data!;
    this.dots.points.geometry.setDrawRange(b === null ? 0 : b * n, b === null ? Infinity : n);
    this.rings!.points.geometry.setDrawRange(b ?? 0, b === null ? Infinity : 1);
    [this.glass, this.frames].forEach((all) => all.forEach((o, k) => (o.visible = b === null || k === b)));
    this.tubes.visible = b === null;
    this.follow();
    this.recenter();
  }

  private follow(): void {
    if (!this.thread || !this.rings || !this.travel.now.length) return;
    const i = this.selected;
    const on = i !== null && i < this.data!.n;
    this.rings.points.visible = on;
    this.thread.visible = on && this.layer === null;
    if (!on) return;
    const way = this.data!.blocks.map((_, b) => (b * this.data!.n + i) * 3).flatMap((k) => [...this.travel.now.subarray(k, k + 3)]);
    this.rings.move(way);
    this.thread.geometry.dispose();
    this.thread.geometry = new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(way, 3));
  }

  /** The middle of each class, joined from sheet to sheet. */
  private join(): void {
    if (!this.travel.now.length) return;
    const { n, blocks } = this.data!;
    while (this.tubes.children.length > this.lines.length) this.drop(this.tubes.children.at(-1) as THREE.Mesh);
    this.lines.forEach((l, k) => {
      const way = blocks.map((_, b) => {
        let [y, z] = [0, 0];
        for (const i of l.of) {
          y += this.travel.now[(b * n + i) * 3 + 1]!;
          z += this.travel.now[(b * n + i) * 3 + 2]!;
        }
        return new THREE.Vector3(this.x(b), y / l.of.length, z / l.of.length);
      });
      let mesh = this.tubes.children[k] as THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicMaterial> | undefined;
      if (!mesh) {
        mesh = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial());
        mesh.frustumCulled = false;
        this.tubes.add(mesh);
      }
      mesh.material.color.set(l.colour);
      mesh.geometry.dispose();
      if (way.length > 1) mesh.geometry = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(way, false, "centripetal"), way.length * 6, 0.11, 6);
    });
  }

  private drop(mesh: THREE.Mesh): void {
    mesh.geometry.dispose();
    (mesh.material as THREE.Material).dispose();
    this.tubes.remove(mesh);
  }

  private put(): void {
    this.dots!.move(this.travel.now);
    this.join();
    this.follow();
    this.stage.draw();
  }

  recenter(jump = false): void {
    if (!this.data) return;
    const s = SIDE + 1;
    const box = (from: number, to: number) => [from, to].flatMap((x) => [-s - 0.8, s].flatMap((y) => [-s, s].map((z): Vec3 => [x, y, z])));
    if (this.layer !== null) {
      const x = this.x(this.layer);
      this.stage.go(this.stage.fit(box(x, x), [1, 0.001, 0], { top: 0.04, bottom: 0.08 }), jump);
      return;
    }
    const tall = this.stage.host.clientHeight > this.stage.host.clientWidth;
    const end = this.x(this.data.blocks.length - 1) + 1;
    this.stage.go(this.stage.fit(box(-end, end), tall ? [1.5, 0.45, 0.8] : [1.25, 0.42, 1], { top: 0.04, bottom: 0.07, left: 0.02, right: 0.02 }), jump);
  }

  pick(e: PointerEvent): ReturnType<Dots["pick"]> {
    const hit = this.dots?.pick(e) ?? null;
    return hit && { ...hit, index: hit.index % this.data!.n };
  }
}
