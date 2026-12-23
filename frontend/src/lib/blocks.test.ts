import { describe, expect, it } from "vitest";
import { blockName, namedBlocks } from "./blocks";

describe("blockName", () => {
  it("shortens blocks.N and keeps any other layer", () => {
    expect(blockName("blocks.11")).toBe("Block 12");
    expect(blockName("layers.0")).toBe("layers.0");
  });
});

describe("blocks named by the server", () => {
  it("counts them from one and leaves the path of a module alone", () => {
    expect(namedBlocks("0.34 of the maximum in blocks.0.")).toBe("0.34 of the maximum in block 1.");
    expect(namedBlocks("blocks.11.attn.qkv is dead")).toBe("blocks.11.attn.qkv is dead");
    expect(namedBlocks("0.55 in layers.2.blocks.5.")).toBe("0.55 in layers.2.blocks.5."); // Swin: by stage
    expect(namedBlocks("backbone.blocks.0 exploded")).toBe("block 1 exploded");
    expect(blockName("cls_attn_blocks.1")).toBe("Class attention 2");
    expect(namedBlocks("nothing to name")).toBe("nothing to name");
  });
});
