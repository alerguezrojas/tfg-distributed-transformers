import "@testing-library/jest-dom/vitest";
import { cleanup, configure } from "@testing-library/react";
import { afterEach, vi } from "vitest";

// jsdom has no layout and does not implement scrolling: the layout asks for it on every navigation.
window.scrollTo = vi.fn() as unknown as typeof window.scrollTo;

// Nor server-sent events: a source that never says anything. The tests of the console bring their own.
class SilentSource extends EventTarget {
  static readonly CONNECTING = 0;
  static readonly OPEN = 1;
  static readonly CLOSED = 2;
  readyState = 0;
  onopen = null;
  onerror = null;
  onmessage = null;
  close() {
    this.readyState = 2;
  }
}
globalThis.EventSource ??= SilentSource as unknown as typeof EventSource;

// Nor the modal methods of <dialog>.
HTMLDialogElement.prototype.showModal ??= function (this: HTMLDialogElement) {
  this.open = true;
};
HTMLDialogElement.prototype.close ??= function (this: HTMLDialogElement) {
  this.open = false;
};

// The default second is short for a page that loads its chunks while the machine is also training.
configure({ asyncUtilTimeout: 4000 });

afterEach(() => cleanup());
