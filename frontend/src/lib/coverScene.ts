import * as THREE from "three";
import { PATCHES, PICTURES, places, RELIEF, ringFor, SPREAD, type Ring, type Screen } from "./cover";

const THICK = 0.07;
/** Light on each face of a patch: right, left, top, bottom, front, back. */
const SHADE = [0.62, 0.72, 0.9, 0.5, 1, 0.8];
/** How far each patch stands out, from 0 to 1: uneven on purpose, the same for every picture. */
const HEIGHTS = [0.15, 0.7, 0.35, 0.9, 0.6, 0, 0.8, 0.25, 0.3, 1, 0.1, 0.55, 0.85, 0.4, 0.65, 0.05];

/** One patch of a picture: a tile with its part of the image in front and its edges on the sides. */
function tile(picture: number, row: number, col: number): THREE.BufferGeometry {
  const g = new THREE.BoxGeometry(1 / PATCHES, 1 / PATCHES, THICK);
  const uv = g.getAttribute("uv") as THREE.BufferAttribute;
  const inset = 0.004; // half a texel: no neighbour shows at the seams
  const at = (u: number, v: number): [number, number] => [
    (picture + clampTo((col + u) / PATCHES, inset)) / PICTURES,
    clampTo((PATCHES - 1 - row + v) / PATCHES, inset),
  ];
  const colors: number[] = [];
  for (let i = 0; i < uv.count; i++) {
    const face = Math.floor(i / 4);
    const u = uv.getX(i);
    const v = uv.getY(i);
    const [a, b] = face === 0 ? at(0.98, v) : face === 1 ? at(0.02, v) : face === 2 ? at(u, 0.98) : face === 3 ? at(u, 0.02) : at(u, v);
    uv.setXY(i, a, b);
    colors.push(SHADE[face]!, SHADE[face]!, SHADE[face]!);
  }
  g.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
  return g;
}

const clampTo = (x: number, inset: number) => Math.min(Math.max(x, inset), 1 - inset);

/** The ring of pictures of the cover, drawn on a transparent canvas behind the name. */
export class CoverScene {
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera();
  private pivot = new THREE.Group();
  private pictures: THREE.Group[] = [];
  private material = new THREE.MeshBasicMaterial({ vertexColors: true });
  private ring: Ring | null = null;
  private fog = new THREE.Fog(0xffffff);

  /** ``onReady`` when the pictures can be drawn. Throws without WebGL. */
  constructor(canvas: HTMLCanvasElement, source: string, onReady: () => void) {
    THREE.ColorManagement.enabled = false;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    this.renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
    this.renderer.setClearColor(0, 0);
    this.scene.fog = this.fog;
    this.scene.add(this.pivot);
    this.material.map = new THREE.TextureLoader().load(source, onReady);
    this.material.map.anisotropy = Math.min(8, this.renderer.capabilities.getMaxAnisotropy());
    for (let k = 0; k < PICTURES; k++) {
      const g = new THREE.Group();
      for (let i = 0; i < PATCHES * PATCHES; i++) g.add(new THREE.Mesh(tile(k, Math.floor(i / PATCHES), i % PATCHES), this.material));
      this.pictures.push(g);
      this.pivot.add(g);
    }
  }

  /** The screen and where the name is on it; ``page`` is what the far side fades into. */
  fit(s: Screen & { centre: number }, page: string): void {
    const r = ringFor(s);
    this.ring = r;
    this.renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
    this.renderer.setSize(s.width, s.height, false);
    this.camera.fov = (2 * Math.atan(s.height / 2 / r.eye) * 180) / Math.PI;
    this.camera.aspect = s.width / s.height;
    this.camera.near = r.eye * 0.1;
    this.camera.far = r.eye * 3;
    this.camera.position.z = r.eye;
    // The name is the centre of the ring, wherever it is on the screen.
    this.camera.setViewOffset(s.width, s.height, s.width / 2 - s.centre, s.height / 2 - s.middle, s.width, s.height);
    this.fog.color.set(page);
    this.fog.near = r.eye - r.radius * 0.6;
    this.fog.far = r.eye + r.radius * 2.1;
    this.pictures.forEach((g, i) => (g.visible = i < r.n));
  }

  /** ``lean`` follows the pointer (-1 to 1 each way) and ``away`` the scroll (0 to 1). */
  draw(turn: number, lean: { x: number; y: number }, away: number): void {
    const r = this.ring;
    if (!r) return;
    this.pivot.rotation.set(lean.y * 0.045 + away * 0.3, lean.x * 0.07, 0);
    this.pivot.scale.setScalar(1 + away * 0.35);
    for (const p of places(r, turn)) {
      const g = this.pictures[p.picture]!;
      g.position.set(p.x, p.y, p.z);
      g.rotation.y = p.yaw;
      g.scale.setScalar(r.size);
      const step = (1 + (SPREAD * p.open * PATCHES) / (PATCHES - 1)) / PATCHES;
      g.children.forEach((tile, i) => {
        const row = Math.floor(i / PATCHES);
        const col = i % PATCHES;
        const half = (PATCHES - 1) / 2;
        tile.position.set((col - half) * step, (half - row) * step, HEIGHTS[i]! * RELIEF * p.open);
      });
    }
    this.renderer.render(this.scene, this.camera);
  }

  dispose(): void {
    for (const g of this.pictures) for (const m of g.children) (m as THREE.Mesh).geometry.dispose();
    this.material.map?.dispose();
    this.material.dispose();
    this.renderer.dispose();
  }
}
