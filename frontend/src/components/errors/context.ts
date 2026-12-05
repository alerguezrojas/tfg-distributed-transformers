import { createContext, useContext } from "react";
import type { DataChoice, ErrorsOverview, Scope } from "../../lib/errorsApi";

/** What every view of the Errors tab shares: the run, what the tab can show, where the numbers
 * come from (source, epoch, data, threshold; all of them live in the URL) and how to change them. */
export interface ErrorsContext {
  id: string;
  ov: ErrorsOverview;
  scope: Scope;
  /** ``refetchInterval`` of the queries: 5 s while the run trains. */
  live: number | false;
  setData: (d: DataChoice | null) => void;
  setThreshold: (t: number | null) => void;
  /** Open the view ``key`` (used by the Confusion view to link to the lists of samples). */
  openView: (key: string) => void;
}

export const ErrorsCtx = createContext<ErrorsContext | null>(null);

export function useErrors(): ErrorsContext {
  const c = useContext(ErrorsCtx);
  if (!c) throw new Error("useErrors outside the Errors tab");
  return c;
}
