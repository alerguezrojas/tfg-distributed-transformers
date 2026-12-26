import * as THREE from "three";
import { Stage, type Vec3 } from "../net3d/stage";
import { outside, reach } from "./data";
import { Dots, Travel } from "./dots";

/** Half the side of the box the cloud is scaled to. */
const HALF = 10;
const BOX = 0x23282f;

/** The images of a run as points in a box. An epoch is a set of positions: going to another moves the points
 * there. Knows nothing of React nor of what the colours mean. */
export class CloudScene {
  private readonly stage: Stage;
  private frames: Float32Array[] = [];
  private n = 0;
  private dots: Dots | null = null;
  private ring: Dots | null = null;
  private trail: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial> | null = null;
  private readonly travel = new Travel(0.75);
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
    this.dots = new Dots(this.stage, n, { fade: 22 });
    this.ring = new Dots(this.stage, 1, { size: [1, 1], ring: true });
    this.trail = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0xffffff }));
    this.trail.frustumCulled = false;
    this.ring.points.visible = this.trail.visible = false;
    this.stage.scene.add(box, this.dots.points, this.trail, this.ring.points);
    this.travel.forget();
    this.recenter(true);
  }

  setLook(colours: Float32Array, lit: Uint8Array): void {
    if (!this.dots || lit.length !== this.n) return;
    this.dots.look(colours, lit);
    this.stage.draw();
  }

  /** Takes the points to an epoch, from wherever they are now. */
  setEpoch(i: number): void {
    const next = this.frames[i];
    if (!next || !this.dots) return;
    this.travel.go(next, this.stage.still);
    this.put();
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
    this.trail.visible = this.ring.points.visible = i !== null && i < this.n;
    if (i !== null && i < this.n) {
      this.trail.geometry.dispose();
      this.trail.geometry = new THREE.BufferGeometry().setFromPoints(this.frames.map((f) => new THREE.Vector3(...f.subarray(i * 3, i * 3 + 3))));
      this.mark();
    }
    this.stage.draw();
  }

  private mark(): void {
    if (this.selected !== null) this.ring?.move(this.travel.now.slice(this.selected * 3, this.selected * 3 + 3));
  }

  private put(): void {
    this.dots!.move(this.travel.now);
    this.mark();
    this.stage.draw();
  }

  private tick(dt: number): boolean {
    const busy = this.travel.step(dt);
    if (busy) this.put();
    if (!this.spinning) return busy;
    this.stage.camera.position.sub(this.stage.controls.target).applyAxisAngle(new THREE.Vector3(0, 1, 0), dt * 0.16).add(this.stage.controls.target);
    this.stage.controls.update();
    return true;
  }

  recenter(jump = false): void {
    if (!this.dots) return;
    const s = HALF * 0.86;
    const corners = [-s, s].flatMap((x) => [-s, s].flatMap((y) => [-s, s].map((z): Vec3 => [x, y, z])));
    this.stage.go(this.stage.fit([...corners, ...outside(this.frames, s, HALF)], [0.55, 0.32, 1], { top: 0.03, bottom: 0.03, left: 0.02, right: 0.02 }), jump);
  }

  pick(e: PointerEvent): ReturnType<Dots["pick"]> {
    return this.dots?.pick(e) ?? null;
  }
}
