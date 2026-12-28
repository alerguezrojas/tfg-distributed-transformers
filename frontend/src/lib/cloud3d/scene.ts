import * as THREE from "three";
import { Stage, type Vec3 } from "../net3d/stage";
import { outside, reach } from "./data";
import { Dots, Travel } from "./dots";
import { turnTo, turned, type Turn } from "./turn";

/** Half the side of the box the cloud is scaled to. */
const HALF = 10;
const BOX = 0x23282f;
/** With more points than these they are drawn smaller, so as not to hide one another. */
const CROWD = 1500;

/** An image that is not one of the run's: only at one epoch, that of the weights it was read with. */
export interface Guest {
  frame: number;
  xyz: number[];
  /** The images most alike to it. */
  near: number[];
}

type Ties = THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial>;

/** Seen through the points: what has been chosen may be in the middle of the crowd. */
function inFront<T extends THREE.Points<THREE.BufferGeometry, THREE.Material> | Ties>(o: T): T {
  o.material.depthTest = false;
  o.renderOrder = 1;
  return o;
}

function makeTies(): Ties {
  const ties = inFront(new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.55 })));
  ties.frustumCulled = false;
  return ties;
}

/** The images of a run as points in a box. An epoch is a set of positions: going to another moves the points
 * there. Knows nothing of React nor of what the colours mean. */
export class CloudScene {
  private readonly stage: Stage;
  private frames: Float32Array[] = [];
  private n = 0;
  private dots: Dots | null = null;
  private ring: Dots | null = null;
  private trail: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial> | null = null;
  private guest: { at: Guest; dot: Dots; ties: Ties } | null = null;
  private near: { list: number[]; ties: Ties } | null = null;
  private scale = 1;
  private turn: Turn | null = null;
  private epoch = -1;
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

  /** Every epoch, in order. With the same number of points the camera stays where it is, and an epoch that arrives does not
   * turn the cloud: its new axes are taken to the ones on screen. */
  setFrames(xyz: Float32Array[]): void {
    const last = Math.min(this.frames.length, xyz.length) - 1;
    this.scale = HALF / reach(xyz.map((f) => ({ xyz: f })));
    this.turn = last < 0 ? null : turnTo(xyz[last]!, this.frames[last]!, 3);
    this.frames = xyz.map((f) => this.placed(f));
    const n = (xyz[0]?.length ?? 0) / 3;
    if (n !== this.n) this.build(n);
    this.follow();
    this.draw(this.guest?.at ?? null);
  }

  private placed(xyz: ArrayLike<number>): Float32Array {
    return turned(xyz, this.turn, 3).map((v) => v * this.scale);
  }

  private build(n: number): void {
    this.n = n;
    this.stage.clear();
    this.guest = this.near = null;
    const box = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(2 * HALF, 2 * HALF, 2 * HALF)), new THREE.LineBasicMaterial({ color: BOX }));
    const small = Math.min(1, Math.sqrt(CROWD / n));
    this.dots = new Dots(this.stage, n, { size: [0.46 * small, 0.3 * small], fade: 22 });
    this.ring = new Dots(this.stage, 1, { size: [1, 1], ring: true });
    inFront(this.ring.points);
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
    this.epoch = i;
    this.travel.go(next, this.stage.still);
    this.put();
  }

  /** The image that is followed: a ring around it and its way through the epochs. */
  setSelected(i: number | null): void {
    this.selected = i;
    this.follow();
  }

  /** An image of the user, tied to the ones it is most like. The camera only moves if it is another one. */
  setGuest(at: Guest | null): void {
    const same = String(at?.xyz) === String(this.guest?.at.xyz);
    this.draw(at);
    if (!same) this.recenter();
  }

  private draw(at: Guest | null): void {
    if (!this.dots) return;
    if (this.guest) {
      for (const o of [this.guest.dot.points, this.guest.ties]) {
        this.stage.scene.remove(o);
        o.geometry.dispose();
        o.material.dispose();
      }
      this.guest = null;
    }
    if (at) {
      const dot = new Dots(this.stage, 1, { size: [0.95, 0.95] });
      dot.look(new Float32Array([1, 1, 1]), new Uint8Array([1]));
      dot.move(this.placed(at.xyz));
      const ties = makeTies();
      this.stage.scene.add(ties, dot.points);
      this.guest = { at, dot, ties };
    }
    this.tie();
    this.stage.draw();
  }

  private tie(): void {
    if (!this.guest) return;
    const { at, dot, ties } = this.guest;
    dot.points.visible = ties.visible = at.frame === this.epoch;
    if (!ties.visible) return;
    this.join(ties, this.placed(at.xyz), at.near);
  }

  private join(ties: Ties, from: Float32Array, to: number[]): void {
    const ends = to.flatMap((i) => [...from, ...this.travel.now.subarray(i * 3, i * 3 + 3)]);
    ties.geometry.dispose();
    ties.geometry = new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(ends, 3));
  }

  /** The images that the selected one is tied to. */
  setNear(list: number[]): void {
    if (!this.dots) return;
    if (!this.near) {
      this.near = { list, ties: makeTies() };
      this.stage.scene.add(this.near.ties);
    }
    this.near.list = list;
    this.tieNear();
    this.stage.draw();
  }

  private tieNear(): void {
    if (!this.near) return;
    const i = this.selected;
    this.near.ties.visible = i !== null && this.near.list.length > 0;
    if (i !== null) this.join(this.near.ties, this.travel.now.slice(i * 3, i * 3 + 3), this.near.list);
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
    this.tieNear();
    this.tie();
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
    const guest = this.guest ? [[...this.placed(this.guest.at.xyz)] as Vec3] : [];
    this.stage.go(this.stage.fit([...corners, ...outside(this.frames, s, HALF), ...guest], [0.55, 0.32, 1], { top: 0.03, bottom: 0.03, left: 0.02, right: 0.02 }), jump);
  }

  pick(e: PointerEvent): ReturnType<Dots["pick"]> {
    return this.dots?.pick(e) ?? null;
  }
}
