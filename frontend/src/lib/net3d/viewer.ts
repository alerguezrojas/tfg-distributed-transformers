import { BlockScene, type BlockOptions, type Cell } from "./block";
import { Overview, type FrameValues, type OverviewOptions, type Picked } from "./overview";
import { Stage } from "./stage";

export interface Pointed {
  x: number;
  y: number;
  /** Close to the right edge: the tooltip goes to the left. */
  left: boolean;
  hit: Picked | null;
  cell: Cell | null;
}

/** The 3D view as the page uses it: one canvas that shows either the whole network or one block. What
 * was last asked for (image, values, followed neuron, head, operation) is kept, so that a scene built
 * later starts with it. */
export class Viewer {
  private readonly stage: Stage;
  private overview: Overview | null = null;
  private block: BlockScene | null = null;
  private image: string | null = null;
  private frame: { values: FrameValues; answers: string[] } | null = null;
  private picked: { block: number; index: number } | null = null;
  private head = 0;
  private step: number | null = null;

  /** Throws when the browser has no WebGL. */
  constructor(host: HTMLElement, label: string) {
    this.stage = new Stage(host, label);
    this.stage.onTick = (dt) => this.overview?.tick(dt) ?? false;
    this.stage.onResize = () => this.look(true);
  }

  showNetwork(o: OverviewOptions): void {
    this.clear();
    this.overview = new Overview(this.stage, o);
    this.overview.setImage(this.image);
    this.overview.setPicked(this.picked);
    if (this.frame) this.setFrame(this.frame.values, this.frame.answers);
    this.look(true);
  }

  showBlock(o: BlockOptions): void {
    this.clear();
    this.block = new BlockScene(this.stage, o);
    this.block.setHead(this.head);
    this.look(true);
  }

  clear(): void {
    this.overview = this.block = null;
    this.stage.clear();
  }

  dispose(): void {
    this.overview = this.block = null;
    this.stage.dispose();
  }

  setImage(src: string | null): void {
    this.image = src;
    this.overview?.setImage(src);
  }

  setFrame(values: FrameValues, answers: string[]): void {
    this.frame = { values, answers };
    this.overview?.setFrame(values);
    this.overview?.setAnswers(answers);
  }

  setPicked(neuron: { block: number; index: number } | null): void {
    this.picked = neuron;
    this.overview?.setPicked(neuron);
  }

  setHead(head: number): void {
    this.head = head;
    this.block?.setHead(head);
  }

  /** Flies to one operation of the block (``null``: all of it). */
  setStep(step: number | null): void {
    this.step = step;
    if (this.block) this.look();
  }

  signal(): void {
    this.overview?.signal();
  }

  recenter(): void {
    this.look();
  }

  /** What is under the pointer, or ``null`` outside the canvas (the labels are over it). */
  point(e: PointerEvent): Pointed | null {
    if (e.target !== this.stage.renderer.domElement) return null;
    const { x, y } = this.stage.at(e);
    const cell = this.block?.pick(x, y) ?? null;
    this.block?.mark(cell);
    return { x, y, left: x > this.stage.host.clientWidth - 260, hit: this.overview?.pick(x, y) ?? null, cell };
  }

  leave(): void {
    this.block?.mark(null);
  }

  private look(jump = false): void {
    const view = this.block ? this.block.view(this.step) : this.overview?.view();
    if (view) this.stage.go(view, jump);
  }
}
