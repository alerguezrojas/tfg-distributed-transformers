import { describe, expect, it } from "vitest";
import { datasetName, modelName, runHeading } from "./names";

describe("modelName", () => {
  it.each([
    ["vit_base_patch16_224.augreg2_in21k_ft_in1k", "ViT-B/16"],
    ["vit_base_patch16_224", "ViT-B/16"],
    ["vit_small_patch16_224", "ViT-S/16"],
    ["vit_tiny_patch16_224", "ViT-Ti/16"],
    ["vit_large_patch16_224", "ViT-L/16"],
    ["deit3_small_patch16_224.fb_in22k_ft_in1k", "DeiT III-S/16"],
    ["eva02_small_patch14_224.mim_in22k", "EVA-02-S/14"],
    ["swin_tiny_patch4_window7_224", "Swin-T"],
    ["swin_tiny_patch4_window7_224.ms_in22k_ft_in1k", "Swin-T"],
    ["swinv2_tiny_window8_256", "SwinV2-T"],
    ["convnext_tiny.fb_in22k", "ConvNeXt-T"],
    ["convnext_small.fb_in22k", "ConvNeXt-S"],
    ["maxvit_tiny_tf_512.in1k", "MaxViT-T"],
    ["resnet50", "ResNet-50"],
    ["efficientnet_b0", "EfficientNet-B0"],
    ["efficientnet_b3", "EfficientNet-B3"],
    ["tf_efficientnetv2_s", "EfficientNetV2-S"],
    ["xcit_small_12_p16_224.fb_in1k", "XCiT-S12/16"],
    ["histoencoder_prostate_s", "HistoEncoder-S"],
    ["matvit_small_patch16_224", "MatViT-S/16"],
    ["matvit_small_patch16_224.ffn12", "MatViT-S/16 FFN 12.5 %"],
    ["matvit_small_patch16_224.ffn50", "MatViT-S/16 FFN 50 %"],
  ])("%s -> %s", (id, name) => expect(modelName(id)).toBe(name));

  it("keeps an unknown id, without its pretrained tag", () => {
    expect(modelName("mystery_net.v1")).toBe("mystery_net");
  });
});

describe("datasetName", () => {
  it.each([
    ["panda", "PANDA"],
    ["hf_marmal88_skin_cancer__dx", "marmal88 skin cancer: dx"],
    ["bigearthnet", "BigEarthNet"],
    ["medmnist_derma", "DermaMNIST"],
    ["medmnist_breast", "BreastMNIST"],
    ["medmnist_chest", "ChestMNIST"],
    ["sicapv2", "SICAPv2"],
    ["arvaniti", "Arvaniti"],
    ["medmnist_organa", "OrganAMNIST"],
    ["medmnist_nueva", "NuevaMNIST"],
    ["something_else", "something_else"],
  ])("%s -> %s", (name, shown) => expect(datasetName(name)).toBe(shown));
});

describe("runHeading", () => {
  it("joins the model and the dataset", () => {
    expect(runHeading("vit_base_patch16_224.augreg2_in21k_ft_in1k", "panda")).toBe("ViT-B/16 on PANDA");
  });
  it("is the dataset alone when the run did not record its model", () => {
    expect(runHeading("", "bigearthnet")).toBe("BigEarthNet");
  });
});
