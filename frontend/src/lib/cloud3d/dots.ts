import * as THREE from "three";
import type { Stage } from "../net3d/stage";

interface Look {
  /** Width of a dot in the world, lit and not. */
  size?: [number, number];
  /** Depth over which the far ones lose light; 0: all alike. */
  fade?: number;
  /** They are in front of whatever is less than this behind them: a surface they lie on does not bury half of each. */
  lift?: number;
  ring?: boolean;
}

/** Round points whose size follows the distance; the ones that do not stand out sink into the ground. */
export class Dots {
  readonly points: THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial>;

  constructor(private readonly stage: Stage, readonly n: number, { size = [0.46, 0.3], fade = 0, lift = 0, ring = false }: Look = {}) {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(n * 3), 3));
    g.setAttribute("tint", new THREE.BufferAttribute(new Float32Array(n * 3).fill(ring ? 1 : 0.7), 3));
    g.setAttribute("lit", new THREE.BufferAttribute(new Float32Array(n).fill(1), 1));
    const far = fade ? `mix(1., .6, clamp((-p.z - length(cameraPosition)) / ${fade.toFixed(1)} + .5, 0., 1.))` : "1.";
    this.points = new THREE.Points(g, new THREE.ShaderMaterial({
      uniforms: { pixels: stage.pixels },
      vertexShader: `attribute vec3 tint; attribute float lit; uniform float pixels; varying vec3 c;
        void main(){ vec4 p = modelViewMatrix * vec4(position, 1.);
          c = mix(vec3(.12, .14, .17), tint, lit > .5 ? ${far} : .16);
          gl_PointSize = max(${ring ? "14." : "3."}, pixels * (lit > .5 ? ${size[0].toFixed(2)} : ${size[1].toFixed(2)}) / -p.z);
          gl_Position = projectionMatrix * p;${lift ? `
          vec4 q = projectionMatrix * (p + vec4(0., 0., ${lift.toFixed(2)}, 0.)); gl_Position.z = q.z / q.w * gl_Position.w;` : ""}
          if (lit < .5) gl_Position.z = gl_Position.w * .9999; }`,      // the dim ones never cover the others
      fragmentShader: `varying vec3 c; void main(){ float d = length(gl_PointCoord - .5) * 2.;
          if (d > 1. ${ring ? "|| d < .78" : ""}) discard;
          gl_FragColor = vec4(${ring ? "c" : "c * (1. - .35 * smoothstep(.75, 1., d))"}, 1.); }`,
    }));
    this.points.frustumCulled = false;
  }

  get at(): THREE.BufferAttribute {
    return this.points.geometry.getAttribute("position") as THREE.BufferAttribute;
  }

  move(xyz: ArrayLike<number>): void {
    this.at.copyArray(xyz as Float32Array).needsUpdate = true;
  }

  /** The same look for every ``colours.length / 3`` points, as many times as it takes. */
  look(colours: Float32Array, lit: Uint8Array): void {
    const g = this.points.geometry;
    const tint = g.getAttribute("tint") as THREE.BufferAttribute;
    const on = g.getAttribute("lit") as THREE.BufferAttribute;
    for (let from = 0; from < this.n; from += lit.length) {
      tint.set(colours, from * 3);
      on.set(lit, from);
    }
    tint.needsUpdate = on.needsUpdate = true;
  }

  /** The point under the pointer, or the nearest within a few pixels, among the ones that stand out and are drawn. */
  pick(e: PointerEvent): { index: number; x: number; y: number; left: boolean } | null {
    if (e.target !== this.stage.renderer.domElement) return null;
    const { x, y } = this.stage.at(e);
    const { clientWidth: w, clientHeight: h } = this.stage.host;
    const lit = this.points.geometry.getAttribute("lit");
    const { start, count } = this.points.geometry.drawRange;
    const p = new THREE.Vector3();
    let best: { index: number; d: number } | null = null;
    for (let i = start; i < Math.min(this.n, start + count); i++) {
      if (!lit.getX(i)) continue;
      p.fromBufferAttribute(this.at, i).project(this.stage.camera);
      const d = Math.hypot(((p.x + 1) * w) / 2 - x, ((1 - p.y) * h) / 2 - y) + p.z;     // of two together, the one in front
      if (p.z < 1 && d < (best?.d ?? (e.pointerType === "touch" ? 20 : 11))) best = { index: i, d };
    }
    return best && { index: best.index, x, y, left: x > w - 260 };
  }
}

/** Positions on their way from one epoch to the next. */
export class Travel {
  now: Float32Array = new Float32Array(0);
  private from: Float32Array = new Float32Array(0);
  private to: Float32Array = new Float32Array(0);
  private t = 1;

  constructor(private readonly seconds: number) {}

  /** ``jump``: there at once. The first time there is nowhere to come from. */
  go(to: Float32Array, jump: boolean): void {
    const first = this.now.length !== to.length;
    this.from = first ? to : this.now.slice();
    this.to = to;
    this.t = first || jump ? 1 : 0;
    if (this.t === 1) this.now = to.slice();
  }

  /** Moves on; false if it had already arrived. */
  step(dt: number): boolean {
    if (this.t >= 1) return false;
    this.t = Math.min(1, this.t + dt / this.seconds);
    const e = this.t * this.t * (3 - 2 * this.t);
    for (let k = 0; k < this.to.length; k++) this.now[k] = this.from[k]! + (this.to[k]! - this.from[k]!) * e;
    return true;
  }

  forget(): void {
    this.now = new Float32Array(0);
    this.t = 1;
  }
}
