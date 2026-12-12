import { act, renderHook } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";
import { readFlag, useStoredFlag, writeFlag } from "./storedFlag";

beforeEach(() => localStorage.clear());

describe("stored flag", () => {
  it("falls back when nothing is saved, the value is odd or there is no storage", () => {
    expect(readFlag(localStorage, "x", true)).toBe(true);
    expect(readFlag(localStorage, "x", false)).toBe(false);
    localStorage.setItem("paravit.ui.x", "maybe");
    expect(readFlag(localStorage, "x", true)).toBe(true);
    expect(readFlag(null, "x", false)).toBe(false);
  });

  it("round-trips", () => {
    writeFlag(localStorage, "x", false);
    expect(readFlag(localStorage, "x", true)).toBe(false);
    writeFlag(localStorage, "x", true);
    expect(readFlag(localStorage, "x", false)).toBe(true);
  });

  it("the hook starts from the saved value and saves each change", () => {
    writeFlag(localStorage, "open", false);
    const { result, unmount } = renderHook(() => useStoredFlag("open", true));
    expect(result.current[0]).toBe(false);
    act(() => result.current[1](true));
    expect(result.current[0]).toBe(true);
    expect(localStorage.getItem("paravit.ui.open")).toBe("1");
    unmount();
    expect(renderHook(() => useStoredFlag("open", false)).result.current[0]).toBe(true);
  });
});
