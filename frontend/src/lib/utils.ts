import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]): string {
  return twMerge(clsx(inputs));
}

export const NO_VALUE = "-";

export function fmtMetric(value: number | null | undefined): string {
  return value == null ? NO_VALUE : value.toFixed(3);
}

/** '45 s', '32 min', '1 h 05 min'; '-' when unknown. */
export function fmtDuration(seconds: number | null | undefined): string {
  if (seconds == null) return NO_VALUE;
  if (seconds < 60) return `${Math.round(seconds)} s`;
  const total = Math.round(seconds / 60);
  if (total < 60) return `${total} min`;
  return `${Math.floor(total / 60)} h ${String(total % 60).padStart(2, "0")} min`;
}

export function fmtDate(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString("en-GB", {
    day: "numeric",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
  });
}
