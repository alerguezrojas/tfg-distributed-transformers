import * as THREE from "three";
import { Dots, Travel } from "../cloud3d/dots";
import { turnTo, turned } from "../cloud3d/turn";
import { Stage, type Vec3 } from "../net3d/stage";
import { groundOf, raise, spread, type Ground, type Heights } from "./data";

const HALF = 10;                                         // half the side of the map
const TOP = 7;                                           // a height of 1
const SIDE = 72;                                         // cells of the ground on each side
const REACH = 0.075;                                     // width of what an image counts for, of the map
const SCALE = 46;                                        // px the figures of the scale take, at its left
const HIGH = 0.5;                                        // from here on an image has a post under it

/** The followed images on a map that does not change, each at the height of its error, and the ground between
 * them. Going to another epoch only changes heights. Knows nothing of React. */
export class ReliefScene {
  /** Heights shown at the scale. */
  protected readonly ticks: number[] = [0, 0.5, 1];
  /** Heights the first view has to take in. */
  protected readonly sight: number[] = [0, 0.8];
  private readonly stage: Stage;
  private data: Heights | null = null;
  private floor: Float32Array = new Float32Array(0);
  private at: Float32Array = new Float32Array(0);
  private ground: Ground | null = null;
  private mesh: THREE.Mesh<THREE.BufferGeometry, THREE.ShaderMaterial> | null = null;
  private dots: Dots | null = null;
  private ring: Dots | null = null;
  private stem: THREE.Line<THREE.BufferGeometry, THREE.LineBasicMaterial> | null = null;
  private posts: THREE.LineSegments<THREE.BufferGeometry, THREE.LineBasicMaterial> | null = null;
  private readonly travel = new Travel(0.9);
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

  /** The run. With as many images the camera stays where it is, and another map of them is turned to the one on screen. */
  setData(d: Heights): void {
    const same = this.data?.n === d.n;
    this.data = d;
    this.floor = turned(d.floor, same ? turnTo(d.floor, this.floor, 2) : null, 2);
    this.at = spread(this.floor);
    this.ground = groundOf(this.at, SIDE, REACH);
    if (!same) this.build(d);
    const solid = this.mesh!.geometry.getAttribute("solid") as THREE.BufferAttribute;
    solid.copyArray(this.ground.solid).needsUpdate = true;
  }

  private build(d: Heights): void {
    this.stage.clear();
    const { scene } = this.stage;
    const grid = new THREE.BufferGeometry();
    const xyz = new Float32Array(SIDE * SIDE * 3);
    const cells: number[] = [];
    for (let c = 0; c < SIDE * SIDE; c++) {
      const [i, j] = [c % SIDE, Math.floor(c / SIDE)];
      xyz.set([((2 * i) / (SIDE - 1) - 1) * HALF, 0, ((2 * j) / (SIDE - 1) - 1) * HALF], c * 3);
      if (i < SIDE - 1 && j < SIDE - 1) cells.push(c, c + SIDE, c + 1, c + 1, c + SIDE, c + SIDE + 1);
    }
    grid.setAttribute("position", new THREE.BufferAttribute(xyz, 3));
    grid.setAttribute("solid", new THREE.BufferAttribute(new Float32Array(SIDE * SIDE), 1));
    grid.setIndex(cells);
    this.mesh = new THREE.Mesh(grid, this.material());
    this.mesh.frustumCulled = false;
    const edge = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.PlaneGeometry(2 * HALF, 2 * HALF).rotateX(-Math.PI / 2)), new THREE.LineBasicMaterial({ color: 0x2a3038 }));
    scene.add(this.mesh, edge, this.scale());
    this.dots = new Dots(this.stage, d.n, { size: [0.34, 0.2], lift: 0.6 });
    this.ring = new Dots(this.stage, 1, { size: [0.9, 0.9], lift: 0.6, ring: true });
    this.stem = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0xffffff }));
    this.posts = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0x4a525c }));
    this.stem.frustumCulled = this.posts.frustumCulled = false;
    this.ring.points.visible = this.stem.visible = false;
    scene.add(this.dots.points, this.posts, this.stem, this.ring.points);
    this.travel.forget();
    this.recenter(true);
  }

  protected material(): THREE.ShaderMaterial {
    return ground();
  }

  /** The post with the heights, at the left corner. */
  private scale(): THREE.LineSegments {
    const [x, z] = [-HALF, HALF];
    const ends: number[] = [x, this.ticks[0]! * TOP, z, x, TOP, z];
    for (const v of this.ticks) {
      ends.push(x - 0.35, v * TOP, z, x, v * TOP, z);
      this.stage.label(`${100 * Math.abs(v)} %`, [x - 0.5, v * TOP, z], { className: "net3d-num net3d-tick" });
    }
    return new THREE.LineSegments(
      new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(ends, 3)),
      new THREE.LineBasicMaterial({ color: 0x69717a }),
    );
  }

  setLook(colours: Float32Array, lit: Uint8Array): void {
    if (!this.dots || lit.length !== this.data!.n) return;
    this.dots.look(colours, lit);
    this.stage.draw();
  }

  setEpoch(i: number): void {
    const frame = this.data?.frames[i];
    if (!frame) return;
    this.travel.go(frame.height, this.stage.still);
    this.put();
  }

  setSelected(i: number | null): void {
    this.selected = i;
    this.follow();
    this.stage.draw();
  }

  spin(on: boolean): void {
    this.spinning = on && !this.stage.still;
  }

  private place(i: number): Vec3 {
    return [this.at[2 * i]! * HALF, this.travel.now[i]! * TOP, this.at[2 * i + 1]! * HALF];
  }

  private follow(): void {
    if (!this.ring || !this.stem || !this.travel.now.length) return;
    const i = this.selected;
    const on = i !== null && i < this.data!.n;
    this.ring.points.visible = this.stem.visible = on;
    if (!on) return;
    const [x, y, z] = this.place(i);
    this.ring.move([x, y, z]);
    this.stem.geometry.dispose();
    this.stem.geometry = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(x, 0, z), new THREE.Vector3(x, y, z)]);
  }

  private put(): void {
    const { n } = this.data!;
    const xyz = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) xyz.set(this.place(i), 3 * i);
    this.dots!.move(xyz);
    const posts: number[] = [];
    for (let i = 0; i < n; i++) if (Math.abs(this.travel.now[i]!) >= HIGH) posts.push(xyz[3 * i]!, 0, xyz[3 * i + 2]!, ...xyz.subarray(3 * i, 3 * i + 3));
    this.posts!.geometry.dispose();
    this.posts!.geometry = new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(posts, 3));
    const at = this.mesh!.geometry.getAttribute("position") as THREE.BufferAttribute;
    const cells = raise(this.ground!, this.travel.now, new Float32Array(SIDE * SIDE));
    for (let c = 0; c < cells.length; c++) at.setY(c, cells[c]! * TOP);
    at.needsUpdate = true;
    this.follow();
    this.stage.draw();
  }

  private tick(dt: number): boolean {
    const busy = this.travel.step(dt);
    if (busy) this.put();
    if (!this.spinning) return busy;
    this.stage.camera.position.sub(this.stage.controls.target).applyAxisAngle(new THREE.Vector3(0, 1, 0), dt * 0.1).add(this.stage.controls.target);
    this.stage.controls.update();
    return true;
  }

  recenter(jump = false): void {
    if (!this.data) return;
    const s = HALF + 0.6;
    const corners = [-s, s].flatMap((x) => this.sight.map((v) => v * TOP).flatMap((y) => [-s, s].map((z): Vec3 => [x, y, z])));
    const left = Math.max(0.05, SCALE / this.stage.host.clientWidth);
    this.stage.go(this.stage.fit(corners, [0.45, 0.62, 1], { top: 0.03, bottom: 0.04, left, right: 0.02 }), jump);
  }

  pick(e: PointerEvent): ReturnType<Dots["pick"]> {
    return this.dots?.pick(e) ?? null;
  }
}

/** The same map with two directions: up where one network does better, down where the other does. */
export class DuelScene extends ReliefScene {
  protected override readonly ticks = [-1, 0, 1];
  protected override readonly sight = [-0.5, 0.5];
  private readonly up = { value: new THREE.Color() };
  private readonly down = { value: new THREE.Color() };

  /** The colours of the two. */
  setSides(up: string, down: string): void {
    this.up.value.set(up).convertLinearToSRGB();
    this.down.value.set(down).convertLinearToSRGB();
  }

  protected override material(): THREE.ShaderMaterial {
    return new THREE.ShaderMaterial({
      side: THREE.DoubleSide, transparent: true, depthWrite: false, uniforms: { up: this.up, down: this.down },
      vertexShader: VERTEX,
      fragmentShader: `varying vec3 at; varying float on; uniform vec3 up; uniform vec3 down;
        void main(){ if (on < .12) discard;
          float h = at.y / ${TOP.toFixed(1)};
          vec3 n = normalize(cross(dFdx(at), dFdy(at))); n *= sign(n.y);
          vec3 c = mix(vec3(.11, .13, .16), h > 0. ? up : down, clamp(abs(h) * 3., 0., 1.));
          c *= .62 + .5 * max(0., dot(n, normalize(vec3(-.4, .8, .45))));
          gl_FragColor = vec4(c, .82 * smoothstep(.12, .5, on)); }`,
    });
  }
}

const VERTEX = `attribute float solid; varying vec3 at; varying float on;
      void main(){ at = position; on = solid; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }`;

/** Dark where it is low and warm where it is high, with a contour line every tenth and nothing where there are no images. */
function ground(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    side: THREE.DoubleSide, transparent: true,
    vertexShader: VERTEX,
    fragmentShader: `varying vec3 at; varying float on;
      void main(){ if (on < .12) discard;
        float h = at.y / ${TOP.toFixed(1)};
        vec3 n = normalize(cross(dFdx(at), dFdy(at))); n *= sign(n.y);
        vec3 c = h < .5 ? mix(vec3(.10, .17, .25), vec3(.55, .27, .30), h * 2.) : mix(vec3(.55, .27, .30), vec3(1., .72, .35), h * 2. - 1.);
        c *= .62 + .5 * max(0., dot(n, normalize(vec3(-.4, .8, .45))));
        float k = h * 10., near = abs(fract(k - .5) - .5) / max(fwidth(k), 1e-4);
        c = mix(c, c * 1.5 + .06, (1. - clamp(near, 0., 1.)) * step(.05, h) * .7);
        gl_FragColor = vec4(c, smoothstep(.12, .5, on)); }`,
  });
}
