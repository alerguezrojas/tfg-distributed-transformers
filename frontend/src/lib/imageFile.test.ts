import { describe, expect, it } from "vitest";
import { imageOf, medicalNote } from "./imageFile";

describe("an image chosen by the user", () => {
  it.each([
    ["a.png", "", "image/png"], ["b.JPG", "image/jpeg", "image/jpeg"], ["c.tif", "", "image/tiff"], ["photo", "image/bmp", "image/bmp"],
  ])("%s goes with its type", (name, type, sent) => {
    const file = new File(["x"], name, { type });
    expect(imageOf(file, 10)).toEqual({ file, type: sent });
  });

  it("says why it cannot be sent", () => {
    expect(imageOf(new File(["x"], "notes.pdf", { type: "application/pdf" }), 10)).toHaveProperty("why");
    expect(imageOf(new File(["xxxx"], "a.png"), 3)).toHaveProperty("why");
  });

  it("speaks of diagnosis only if the images are medical or may be", () => {
    expect(medicalNote({ medical: "no" })).toBe("");
    expect(medicalNote({ medical: "yes" })).toBe(" It is not valid for diagnosis.");
    expect(medicalNote({ medical: "unknown" })).toMatch(/^ If /);
  });
});
