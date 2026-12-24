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
  medmnist_oct: "OCTMNIST",
  medmnist_organa: "OrganAMNIST",
  medmnist_organc: "OrganCMNIST",
  medmnist_organs: "OrganSMNIST",
};

/** 'panda' -> 'PANDA', 'medmnist_derma' -> 'DermaMNIST'; an unknown name is returned as it is. */
export function datasetName(name: string): string {
  const key = name.toLowerCase();
  const known = DATASETS[key];
  if (known) return known;
  // One brought from Hugging Face: hf_<author>_<name>, and the column that is the class if it is not the usual one.
  if (key.startsWith("hf_")) return key.slice(3).replace("__", ": ").replaceAll("_", " ");
  const part = /^medmnist_([a-z0-9]+)$/.exec(key)?.[1];
  return part ? `${part.charAt(0).toUpperCase()}${part.slice(1)}MNIST` : name;
}

// Names of the other timm families as their papers write them; the longest prefix wins.
const BRANDS: [string, string][] = Object.entries({
  beit: "BEiT", beitv2: "BEiTv2", caformer: "CAFormer", cait: "CaiT", coat: "CoaT", coatnet: "CoAtNet", convformer: "ConvFormer", convit: "ConViT",
  convmixer: "ConvMixer", convnext: "ConvNeXt", convnextv2: "ConvNeXtV2", davit: "DaViT", deit: "DeiT", densenet: "DenseNet", edgenext: "EdgeNeXt",
  efficientformer: "EfficientFormer", efficientformerv2: "EfficientFormerV2", efficientvim: "EfficientViM", efficientvit: "EfficientViT", eva: "EVA",
  fastvit: "FastViT", focalnet: "FocalNet", ghostnet: "GhostNet", ghostnetv2: "GhostNetV2", hgnet: "HGNet", hgnetv2: "HGNetV2", hiera: "Hiera", hrnet: "HRNet",
  iformer: "iFormer", inception_next: "InceptionNeXt", levit: "LeViT", lowformer: "LowFormer", mambaout: "MambaOut", maxvit: "MaxViT", maxxvit: "MaxxViT",
  mixer: "Mixer", mobilenetv3: "MobileNetV3", mobilenetv4: "MobileNetV4", mobilevit: "MobileViT", mobilevitv2: "MobileViTv2", mvitv2: "MViTv2", nextvit: "Next-ViT",
  nfnet: "NFNet", poolformer: "PoolFormer", poolformerv2: "PoolFormerV2", pvt_v2: "PVTv2", qwen3_vit: "Qwen3 ViT", regnetx: "RegNetX", regnety: "RegNetY",
  regnetz: "RegNetZ", regnetv: "RegNetV", repvit: "RepViT", resnet: "ResNet", resnetv2: "ResNetV2", resnext50: "ResNeXt-50", resnext101: "ResNeXt-101", rexnet: "ReXNet",
  sequencer2d: "Sequencer", swinv2: "SwinV2", tiny_vit: "TinyViT", tinynext: "TinyNeXt", volo: "VOLO", wide_resnet50: "WideResNet-50", xcit: "XCiT",
});

/** 'coatnet_2_rw_224' -> 'CoAtNet-2 RW', 'repvit_m2_3' -> 'RepViT-M2.3'; ``null`` if no family fits.
 * The size of the image is left out (the full id is always beside it). */
function branded(base: string): string | null {
  const [prefix, brand] = BRANDS.filter(([p]) => base === p || base.startsWith(`${p}_`)).sort((a, b) => b[0].length - a[0].length)[0] ?? [];
  if (prefix == null || !brand) return null;
  const parts = base.slice(prefix.length + 1).split("_").filter((x) => x && !/^(224|240|256|288|320|384|448|512)$/.test(x));
  const rest = parts.reduce((text, x, i) => {
    const word = x.length <= 3 || /^[a-z]{1,3}\d+$/.test(x) ? x.toUpperCase() : x.charAt(0).toUpperCase() + x.slice(1);
    // A version split by the underscore: m2_3 is M2.3.
    return i > 0 && /^\d$/.test(x) && /^[a-z]+\d$/.test(parts[i - 1] ?? "") ? `${text}.${x}` : text ? `${text} ${word}` : word;
  }, "");
  return rest ? `${brand}-${rest}` : brand;
}

/** The recipe that tells apart ViTs of the same size. */
const LESSONS: [string, string][] = [["dinov2", "DINOv2"], ["dinov3", "DINOv3"], ["siglip", "SigLIP"], ["clip", "CLIP"], ["radio", "RADIO"], ["sam", "SAM"]];

const SIZES: Record<string, string | undefined> = { tiny: "Ti", small: "S", base: "B", large: "L", huge: "H", giant: "g" };
const SHORT_SIZES: Record<string, string | undefined> = { tiny: "T", small: "S", base: "B", large: "L" };

/** The timm id of a backbone as the papers write it: 'vit_base_patch16_224.augreg2_in21k_ft_in1k'
 * -> 'ViT-B/16', 'swin_tiny_patch4_window7_224' -> 'Swin-T', 'resnet50' -> 'ResNet-50'. The
 * pretrained tag after the dot is not part of the name (the details keep the full id). An id
 * that matches no family is returned without its tag. */
export function modelName(id: string): string {
  const base = id.split(".")[0] ?? id;
  let m = /^vit_(tiny|small|base|large|huge|giant)_patch(\d+)_(.*)/.exec(base);
  if (m) {
    const lesson = LESSONS.find(([key]) => m![3]?.includes(key))?.[1];
    return `ViT-${SIZES[m[1] ?? ""]}/${m[2]}${lesson ? ` ${lesson}` : ""}`;
  }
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
  if (m) {
    // The tag of an elastic network is its FFN width: another network, not other weights.
    const width = /\.ffn(\d+)$/.exec(id)?.[1];
    return `MatViT-${SIZES[m[1] ?? ""]}/${m[2]}${width ? ` FFN ${width === "12" ? "12.5" : width} %` : ""}`;
  }
  m = /^ijepa_vit([a-z])(\d+)_(\w+)$/.exec(base);
  if (m) return `I-JEPA ViT-${(m[1] ?? "").toUpperCase()}/${m[2]}`;
  m = /^histoencoder_prostate_([sm])$/.exec(base);
  if (m) return `HistoEncoder-${(m[1] ?? "").toUpperCase()}`;
  return branded(base) ?? base;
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
