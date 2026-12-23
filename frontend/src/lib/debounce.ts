import { useEffect, useState } from "react";

/** The value after it has stayed the same for ``ms``: for what asks the server at every change. */
export function useDebounced<T>(value: T, ms: number): T {
  const [seen, setSeen] = useState(value);
  useEffect(() => {
    const id = setTimeout(() => setSeen(value), ms);
    return () => clearTimeout(id);
  }, [value, ms]);
  return seen;
}
