import type { TableData } from "../components/ValueTable";

/** One CSV field: quoted when it holds a comma, a quote or a line break. */
function field(value: string): string {
  return /[",\n\r]/.test(value) ? `"${value.replace(/"/g, '""')}"` : value;
}

/** A table as CSV text (header first, one line per row, CRLF as RFC 4180 asks). */
export function toCsv(data: TableData): string {
  return [data.header, ...data.rows].map((r) => r.map(field).join(",")).join("\r\n") + "\r\n";
}

/** Save ``text`` as a file of the browser (generated here, nothing is sent to the server). */
export function saveText(filename: string, text: string, mime = "text/plain"): void {
  const url = URL.createObjectURL(new Blob([text], { type: `${mime};charset=utf-8` }));
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

/** A file name from a chart title: ``Seconds per epoch`` becomes ``seconds-per-epoch``. */
export function slug(text: string): string {
  return text.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
}
