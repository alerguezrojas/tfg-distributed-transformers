import { useSearchParams } from "react-router-dom";
import { useT } from "../../i18n";
import { Segmented } from "../ui/primitives";

/** The state of the Datasets and Models pages, kept in the address: which of the two views, the
 * search and whatever else the page adds. */
export function useCatalogView() {
  const [search, setSearch] = useSearchParams();
  /** Several at once; ``push`` leaves the previous state one step back in the browser. */
  const patch = (values: Record<string, string>, push = false) => {
    const next = new URLSearchParams(search);
    for (const [key, value] of Object.entries(values)) {
      if (value) next.set(key, value);
      else next.delete(key);
    }
    setSearch(next, { replace: !push });
  };
  // A search belongs to the view it was written in.
  const set = (key: string, value: string) => (key === "view" ? patch({ view: value, q: "", hub: "", ds: "", family: "", show: "" }, true) : patch({ [key]: value }));
  return { explore: search.get("view") === "explore", text: search.get("q") ?? "", search, set, patch };
}

/** What the project already has, or what there is to try. */
export function CatalogTabs({ explore, set }: { explore: boolean; set: (key: string, value: string) => void }) {
  const t = useT();
  return (
    <Segmented
      label={t("ex.view")}
      look="tabs"
      options={[
        { value: "project", label: t("ex.view.project") },
        { value: "explore", label: t("ex.view.explore") },
      ]}
      value={explore ? "explore" : "project"}
      onChange={(v) => set("view", v === "explore" ? v : "")}
    />
  );
}
