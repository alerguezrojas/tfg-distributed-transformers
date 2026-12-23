import { useCallback, useState } from "react";
import { Viewer } from "../../lib/net3d/viewer";

/** A 3D canvas inside the element that gets ``mount`` as its ref, for as long as it is on the page.
 * ``broken``: this browser has no WebGL. */
export function useViewer(label: string) {
  const [viewer, setViewer] = useState<Viewer | null>(null);
  const [broken, setBroken] = useState(false);
  const mount = useCallback(
    (el: HTMLDivElement | null) => {
      if (!el) return;
      let v: Viewer;
      try {
        v = new Viewer(el, label);
      } catch {
        setBroken(true);
        return;
      }
      setViewer(v);
      return () => v.dispose();
    },
    [label],
  );
  return { mount, viewer, broken };
}
