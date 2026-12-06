import { afterEach, describe, expect, it } from "vitest";
import { setCurrentLang } from "../i18n";
import { fmtDateTime, fmtInt, group } from "./format";

afterEach(() => setCurrentLang("en"));

// A thin no-break space (U+202F) between the thousands in Spanish (docs/web_idiomas.md, section 1).
const THIN = " ";

describe("number formats", () => {
  it("keep the English output as it was: comma between the thousands, point for the decimals", () => {
    expect(fmtInt(15807)).toBe("15,807");
    expect(fmtInt(1234567.891, 1)).toBe("1,234,567.9");
    expect(fmtInt(42)).toBe("42");
    expect(group("1,234")).toBe("1,234");
  });

  it("write the thousands of Spanish with a thin space, never with a dot or a comma", () => {
    setCurrentLang("es");
    expect(fmtInt(15807)).toBe(`15${THIN}807`);
    expect(fmtInt(1234567)).toBe(`1${THIN}234${THIN}567`);
    expect(group("2,000")).toBe(`2${THIN}000`);
  });

  it("keep the decimal point in Spanish", () => {
    setCurrentLang("es");
    expect(fmtInt(1234.56, 2)).toBe(`1${THIN}234.56`);
    expect(fmtInt(7.5, 1)).toBe("7.5");
  });

  it("leave a short number alone in both languages", () => {
    expect(fmtInt(999)).toBe("999");
    setCurrentLang("es");
    expect(fmtInt(999)).toBe("999");
  });
});

describe("dates", () => {
  const d = new Date(2026, 11, 5, 10, 0);

  it("name the month in the language of the page", () => {
    expect(fmtDateTime(d)).toMatch(/^5 Dec/);
    setCurrentLang("es");
    expect(fmtDateTime(d)).toMatch(/^5 dic/);
  });
});
