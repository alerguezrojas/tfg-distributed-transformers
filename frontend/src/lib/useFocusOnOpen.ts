import { useEffect, useRef } from "react";

/** What replaces a list when something in it is opened: the focus goes to its way back, not to the start of the page. */
export function useFocusOnOpen() {
  const ref = useRef<HTMLButtonElement>(null);
  useEffect(() => ref.current?.focus({ preventScroll: true }), []);
  return ref;
}
