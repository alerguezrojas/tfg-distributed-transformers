// The live board query and the browser notifications drawn from it (docs/web_v2.md, "En curso").
import { useQuery } from "@tanstack/react-query";
import { useEffect, useRef } from "react";
import { useNavigate } from "react-router-dom";
import { api, type LiveBoard } from "./api";
import { LIVE_MS } from "./live";
import { IDLE_MS, liveCount, noticesBetween } from "./liveBoard";
import { storedFlag } from "./storedFlag";

/** The reader's choice of being notified, kept in this browser. */
export const NOTIFY_FLAG = "live.notify";

export type NotifyPermission = NotificationPermission | "unsupported";

export function notifyPermission(): NotifyPermission {
  return typeof Notification === "function" ? Notification.permission : "unsupported";
}

/** Every ``LIVE_MS`` while something trains or starts, else every ``IDLE_MS``. */
export function liveBoardInterval(board: LiveBoard | undefined): number {
  return liveCount(board) > 0 ? LIVE_MS : IDLE_MS;
}

/** ``GET /api/live``, shared by the header and the page Live. It keeps asking with the tab in
 * the background: that is when a notification is useful. */
export function useLiveBoard() {
  return useQuery({
    queryKey: ["live"],
    queryFn: async () => {
      const board = await api.live();
      // An older server (or a proxy) may answer something else: no board rather than a broken header.
      if (![board?.active, board?.ended, board?.jobs].every(Array.isArray)) throw new Error("unexpected /api/live answer");
      return board;
    },
    refetchInterval: (q) => liveBoardInterval(q.state.data),
    refetchIntervalInBackground: true,
    retry: false,
  });
}

/** Shows a browser notification for each change worth hearing of (``noticesBetween``), when the
 * reader turned them on and the browser allows them. Clicking one opens its run or job. */
export function useLiveNotices(board: LiveBoard | undefined): void {
  const previous = useRef<LiveBoard | undefined>(undefined);
  const navigate = useNavigate();
  useEffect(() => {
    if (!board) return;
    const notices = noticesBetween(previous.current, board);
    previous.current = board;
    if (!notices.length || !storedFlag(NOTIFY_FLAG, false) || notifyPermission() !== "granted") return;
    for (const n of notices) {
      const note = new Notification(n.title, { body: n.body, tag: n.tag });
      note.onclick = () => {
        window.focus();
        void navigate(n.path);
        note.close();
      };
    }
  }, [board, navigate]);
}
