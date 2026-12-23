/** Plain text for searching: no case and no accents ("Próstata" is found with "prostata"). */
function plain(text: string): string {
  return text.normalize("NFD").replace(/\p{M}/gu, "").toLowerCase();
}

/** Whether every word of ``query`` is in some of the ``fields``; an empty query finds everything. */
export function matches(query: string, fields: string[]): boolean {
  const text = plain(fields.join(" "));
  return plain(query)
    .split(/\s+/)
    .every((word) => text.includes(word));
}
