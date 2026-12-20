import { useEffect, useReducer, useState } from "react";
import { EMPTY, applyUpdate, type ConsoleState, type StreamUpdate } from "./console";

/** Where the connection is: opening, following the run, trying again after a cut, over (the run
 * ended and everything was received) or refused by the server (an HTTP error: the browser gives up). */
export type StreamStatus = "connecting" | "live" | "reconnecting" | "ended" | "error";

function reducer(state: ConsoleState, update: StreamUpdate): ConsoleState {
  return applyUpdate(state, update);
}

/** The run's live console state, fed by ``/api/runs/{id}/stream``. The browser reconnects by
 * itself after a cut and sends the id of the last update, so nothing repeats or goes missing;
 * the stream closes when the run has ended. Mount it once per run (``key={runId}``): the state
 * starts empty with the component. */
export function useRunStream(runId: string): { state: ConsoleState; status: StreamStatus; finalStatus: string | null } {
  const [state, dispatch] = useReducer(reducer, EMPTY);
  const [status, setStatus] = useState<StreamStatus>("connecting");
  const [finalStatus, setFinalStatus] = useState<string | null>(null);

  useEffect(() => {
    const source = new EventSource(`/api/runs/${encodeURIComponent(runId)}/stream`);
    source.onopen = () => setStatus("live");
    source.addEventListener("update", (e) => {
      dispatch(JSON.parse((e as MessageEvent<string>).data) as StreamUpdate);
    });
    source.addEventListener("end", (e) => {
      const data = JSON.parse((e as MessageEvent<string>).data) as { status?: string };
      setFinalStatus(data.status ?? null);
      setStatus("ended");
      source.close();
    });
    source.onerror = () => {
      // CONNECTING: the browser is already trying again; CLOSED: it gave up (a 404, say).
      setStatus((s) => (s === "ended" ? s : source.readyState === EventSource.CLOSED ? "error" : "reconnecting"));
    };
    return () => source.close();
  }, [runId]);

  return { state, status, finalStatus };
}
