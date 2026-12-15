import "@testing-library/jest-dom/vitest";
import { cleanup, configure } from "@testing-library/react";
import { afterEach, vi } from "vitest";

// jsdom has no layout and does not implement scrolling: the layout asks for it on every navigation.
window.scrollTo = vi.fn() as unknown as typeof window.scrollTo;

// The default second is short for a page that loads its chunks while the machine is also training.
configure({ asyncUtilTimeout: 4000 });

afterEach(() => cleanup());
