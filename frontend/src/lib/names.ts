import { t } from "../i18n";

// Readable names for the models and datasets of a run. The backend has no display names (the
// DatasetSpec and BackboneSpec cards carry a description, not a title), so the table lives here:
// a pure function with a fallback, so an unknown id is shown as it is, never hidden.

const DATASETS: Record<string, string> = {
  panda: "PANDA",
  bigearthnet: "BigEarthNet",
  sicapv2: "SICAPv2",
  arvaniti: "Arvaniti",
  arvaniti_tma: "Arvaniti",
  medmnist_derma: "DermaMNIST",
  medmnist_breast: "BreastMNIST",
  medmnist_chest: "ChestMNIST",
  medmnist_path: "PathMNIST",
};

/** 'panda' -> 'PANDA', 'medmnist_derma' -> 'DermaMNIST'; an unknown name is returned as it is. */
export function datasetName(name: string): string {
  const key = name.toLowerCase();
  const known = DATASETS[key];
  if (known) return known;
  const part = /^medmnist_([a-z0-9]+)$/.exec(key)?.[1];
  return part ? `${part.charAt(0).toUpperCase()}${part.slice(1)}MNIST` : name;
}

const SIZES: Record<string, string | undefined> = { tiny: "Ti", small: "S", base: "B", large: "L", huge: "H" };
const SHORT_SIZES: Record<string, string | undefined> = { tiny: "T", small: "S", base: "B", large: "L" };

/** The timm id of a backbone as the papers write it: 'vit_base_patch16_224.augreg2_in21k_ft_in1k'
 * -> 'ViT-B/16', 'swin_tiny_patch4_window7_224' -> 'Swin-T', 'resnet50' -> 'ResNet-50'. The
 * pretrained tag after the dot is not part of the name (the details keep the full id). An id
 * that matches no family is returned without its tag. */
export function modelName(id: string): string {
  const base = id.split(".")[0] ?? id;
  let m = /^vit_(tiny|small|base|large|huge)_patch(\d+)_/.exec(base);
  if (m) return `ViT-${SIZES[m[1] ?? ""]}/${m[2]}`;
  m = /^deit3_(tiny|small|base|large)_patch(\d+)_/.exec(base);
  if (m) return `DeiT III-${SHORT_SIZES[m[1] ?? ""]}/${m[2]}`;
  m = /^eva02_(tiny|small|base|large)_patch(\d+)_/.exec(base);
  if (m) return `EVA-02-${SHORT_SIZES[m[1] ?? ""]}/${m[2]}`;
  m = /^swinv2_(tiny|small|base|large)_/.exec(base);
  if (m) return `SwinV2-${SHORT_SIZES[m[1] ?? ""]}`;
  m = /^swin_(tiny|small|base|large)_/.exec(base);
  if (m) return `Swin-${SHORT_SIZES[m[1] ?? ""]}`;
  m = /^convnext_(tiny|small|base|large)$/.exec(base);
  if (m) return `ConvNeXt-${SHORT_SIZES[m[1] ?? ""]}`;
  m = /^maxvit_(tiny|small|base|large)_/.exec(base);
  if (m) return `MaxViT-${SHORT_SIZES[m[1] ?? ""]}`;
  m = /^resnet(\d+)$/.exec(base);
  if (m) return `ResNet-${m[1]}`;
  m = /^tf_efficientnetv2_([a-z])$/.exec(base);
  if (m) return `EfficientNetV2-${(m[1] ?? "").toUpperCase()}`;
  m = /^efficientnet_(b\d)$/.exec(base);
  if (m) return `EfficientNet-${(m[1] ?? "").toUpperCase()}`;
  m = /^xcit_(tiny|small|medium|large)_(\d+)_p(\d+)_/.exec(base);
  if (m) return `XCiT-${{ tiny: "T", small: "S", medium: "M", large: "L" }[m[1] ?? ""] ?? ""}${m[2]}/${m[3]}`;
  m = /^matvit_(tiny|small|base)_patch(\d+)_/.exec(base);
  if (m) return `MatViT-${SIZES[m[1] ?? ""]}/${m[2]}`;
  m = /^ijepa_vit([a-z])(\d+)_(\w+)$/.exec(base);
  if (m) return `I-JEPA ViT-${(m[1] ?? "").toUpperCase()}/${m[2]}`;
  m = /^histoencoder_prostate_([sm])$/.exec(base);
  if (m) return `HistoEncoder-${(m[1] ?? "").toUpperCase()}`;
  return base;
}

/** The heading of a run: '{model} on {dataset}'; a run whose model was not recorded (the oldest
 * ones) is just its dataset. */
export function runHeading(model: string, dataset: string): string {
  return model ? t("run.heading", { model: modelName(model), dataset: datasetName(dataset) }) : datasetName(dataset);
}


/** The settings that tell apart runs with the same heading: the title minus its model and date
 * ("vit_base, AMP, 512 px (29 Nov 22:35)" gives "AMP, 512 px"). */
export function runTags(title: string): string {
  const body = title.replace(/\s*\([^)]*\)\s*$/, "");
  const comma = body.indexOf(", ");
  return comma < 0 ? "" : body.slice(comma + 2);
}
