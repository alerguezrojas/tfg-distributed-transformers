// "On this page": a slim bar of links to the sections of a long page, sticky under the other bars,
// with the section being read highlighted. For pages of more than two or three screens; every
// link is a real ``#anchor`` (it can be shared). docs/web_v2.md, "Navegación".
import { useCallback, useEffect, useLayoutEffect, useRef, useState, type MouseEvent } from "react";
import { createPortal } from "react-dom";
import { useLocation, useNavigate } from "react-router-dom";
import { useT } from "../../i18n";
import { activeSection } from "../../lib/scroll";
import { useStickyHeight } from "../../lib/stickyHooks";
import { cn } from "../../lib/utils";

export interface SectionItem {
  /** The ``id`` of the section's element on the page. */
  id: string;
  label: string;
}

/** The ids of ``ids`` that exist on the page now (a section whose data is missing is not drawn,
 * and the data of a page arrives after the page). */
function usePresent(ids: string[]): string[] {
  const key = ids.join("|");
  const [present, setPresent] = useState<string[]>([]);
  useLayoutEffect(() => {
    let frame = 0;
    const read = () => {
      const now = key.split("|").filter((id) => id && document.getElementById(id));
      setPresent((prev) => (prev.join("|") === now.join("|") ? prev : now));
    };
    read();
    if (typeof MutationObserver === "undefined") return;
    const mo = new MutationObserver(() => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(read);
    });
    mo.observe(document.body, { childList: true, subtree: true });
    return () => {
      mo.disconnect();
      cancelAnimationFrame(frame);
    };
  }, [key]);
  return present;
}

const WIDE = "(min-width: 80rem)";

/** The end of the run bar (pages/Run.tsx) when the screen has room for the links there. */
function useBarEnd(): HTMLElement | null {
  const [slot, setSlot] = useState<HTMLElement | null>(null);
  useEffect(() => {
    const query = typeof matchMedia === "function" ? matchMedia(WIDE) : null;
    if (!query) return;
    const read = () => setSlot(query.matches ? document.getElementById("run-bar-end") : null);
    read();
    query.addEventListener?.("change", read);
    return () => query.removeEventListener?.("change", read);
  }, []);
  return slot;
}

export function SectionNav({ items }: { items: SectionItem[] }) {
  const t = useT();
  const location = useLocation();
  const navigate = useNavigate();
  const here = useRef<HTMLElement | null>(null);
  const slot = useBarEnd();
  const measure = useStickyHeight<HTMLElement>("section-bar-h");
  const bar = useCallback(
    (el: HTMLElement | null) => {
      here.current = el;
      measure(slot ? null : el); // in the run bar it takes no height of its own
    },
    [measure, slot],
  );
  const present = usePresent(items.map((i) => i.id));
  const shown = items.filter((i) => present.includes(i.id));
  const ids = shown.map((i) => i.id).join("|");
  const [active, setActive] = useState(0);

  // The section being read: the last one whose top has passed the bars; the last one at the end.
  useEffect(() => {
    if (!ids) return;
    const list = ids.split("|");
    let frame = 0;
    const update = () => {
      frame = 0;
      const offset = (here.current?.getBoundingClientRect().bottom ?? 0) + 24;
      const tops = list.map((id) => document.getElementById(id)?.getBoundingClientRect().top ?? Infinity);
      const atEnd = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 4;
      setActive(atEnd ? list.length - 1 : activeSection(tops, offset));
    };
    const onScroll = () => {
      if (!frame) frame = requestAnimationFrame(update);
    };
    update();
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", onScroll);
    return () => {
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("resize", onScroll);
      cancelAnimationFrame(frame);
    };
  }, [ids]);

  if (shown.length < 2) return null;
  const go = (e: MouseEvent, id: string) => {
    // Let the browser handle a new tab or a modified click.
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
    e.preventDefault();
    if (location.hash === `#${id}`) {
      document.getElementById(id)?.scrollIntoView({ block: "start", behavior: "instant" as ScrollBehavior });
      return;
    }
    // The scroll policy (useScrollRestoration) takes the page to the anchor; replacing keeps
    // "back" for pages, not for sections.
    void navigate({ pathname: location.pathname, search: location.search, hash: `#${id}` }, { replace: true });
  };
  const nav = (
    <nav
      ref={bar}
      aria-label={t("secnav.label")}
      className={slot ? undefined : "z-20 border-b border-rule bg-page sm:sticky sm:top-[var(--bars-h)]"}
    >
      <ul className={cn("m-0 flex list-none gap-4 overflow-x-auto p-0", !slot && "px-4 md:px-6")}>
        {shown.map((s, i) => (
          <li key={s.id} className="shrink-0">
            <a
              href={`${location.pathname}${location.search}#${s.id}`}
              onClick={(e) => go(e, s.id)}
              aria-current={i === active ? "location" : undefined}
              className={cn(
                "flex items-center text-xs whitespace-nowrap hover:no-underline", slot ? "min-h-7" : "min-h-9",
                i === active ? "font-medium text-ink" : "text-ink-2 hover:text-ink",
              )}
            >
              {s.label}
            </a>
          </li>
        ))}
      </ul>
    </nav>
  );
  return slot ? createPortal(nav, slot) : nav;
}
