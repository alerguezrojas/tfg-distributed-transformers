import { useEffect } from "react";
import { useBlocker } from "react-router-dom";

/** Holds a change of page while there is something unsaved, and has the browser ask before the tab
 * is closed or reloaded. Changing only the query (a filter, an epoch) does not leave the page. */
export function useUnsaved(dirty: boolean) {
  useEffect(() => {
    if (!dirty) return;
    const ask = (e: BeforeUnloadEvent) => e.preventDefault();
    window.addEventListener("beforeunload", ask);
    return () => window.removeEventListener("beforeunload", ask);
  }, [dirty]);
  return useBlocker(({ currentLocation, nextLocation }) => dirty && currentLocation.pathname !== nextLocation.pathname);
}
