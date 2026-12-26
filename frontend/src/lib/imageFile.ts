import { t } from "../i18n";
import type { ClassifyInfo } from "./api";
import { fmtBytes } from "./explore";

/** By extension: a browser may give no type to a TIFF. */
const TYPES: Record<string, string> = { png: "image/png", jpg: "image/jpeg", jpeg: "image/jpeg", tif: "image/tiff", tiff: "image/tiff", bmp: "image/bmp" };
export const IMAGE_TYPES = [...new Set(Object.values(TYPES))].join(",");

/** An image chosen by the user with the type the server expects, or why it cannot be sent. */
export function imageOf(file: File, maxBytes: number): { file: File; type: string } | { why: string } {
  const type = TYPES[file.name.split(".").pop()!.toLowerCase()] ?? (Object.values(TYPES).includes(file.type) ? file.type : "");
  if (!type) return { why: t("try.badType") };
  if (file.size > maxBytes) return { why: t("try.tooBig", { size: fmtBytes(maxBytes) }) };
  return { file, type };
}

/** What has to be said when the images are medical, or may be. */
export function medicalNote({ medical }: Pick<ClassifyInfo, "medical">): string {
  if (medical === "no") return "";
  return ` ${t(medical === "unknown" ? "try.medicalMaybe" : "try.medical")}`;
}
