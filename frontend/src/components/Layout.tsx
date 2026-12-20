import { Monitor, Moon, Search, Sun } from "lucide-react";
import { useEffect, useState } from "react";
import { Link, NavLink, Outlet } from "react-router-dom";
import { LANGS, useLang, useT, type Lang } from "../i18n";
import { liveCount } from "../lib/liveBoard";
import { useLiveBoard, useLiveNotices } from "../lib/liveHooks";
import { isMac, isPaletteKey } from "../lib/palette";
import { useScrollRestoration } from "../lib/scrollHooks";
import { useStickyHeight } from "../lib/stickyHooks";
import { useTheme, type ThemeMode } from "../lib/theme";
import { cn } from "../lib/utils";
import { CommandPalette } from "./CommandPalette";
import { Segmented } from "./ui/primitives";

const MODES = [
  { value: "system", label: "theme.system" },
  { value: "light", label: "theme.light" },
  { value: "dark", label: "theme.dark" },
] as const;

/** The Streamlit dashboard, on its usual port of the same machine. */
function classicUrl(): string {
  const host = typeof location === "object" && location.hostname ? location.hostname : "127.0.0.1";
  return `http://${host}:8501`;
}

/** The pages of the dashboard, the five of Streamlit and the models. */
const NAV = [
  { to: "/runs", label: "nav.runs" },
  { to: "/live", label: "nav.live" },
  { to: "/compare", label: "nav.compare" },
  { to: "/launch", label: "nav.launch" },
  { to: "/predictor", label: "nav.predictor" },
  { to: "/datasets", label: "nav.dataset" },
  { to: "/models", label: "nav.models" },
] as const;

/** Three stacked layers: the mark of the project. */
function Mark() {
  return (
    <svg width="22" height="22" viewBox="0 0 22 22" aria-hidden="true" className="shrink-0">
      <path d="M11 2 L20 6.5 L11 11 L2 6.5 Z" fill="currentColor" />
      <path d="M2 10.5 L11 15 L20 10.5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinejoin="round" />
      <path d="M2 14.5 L11 19 L20 14.5" fill="none" stroke="currentColor" strokeOpacity="0.45" strokeWidth="1.6" strokeLinejoin="round" />
    </svg>
  );
}

function ModeIcon({ mode }: { mode: ThemeMode }) {
  const Icon = mode === "light" ? Sun : mode === "dark" ? Moon : Monitor;
  return <Icon aria-hidden size={15} strokeWidth={1.6} className="block" />;
}

/** Top bar on every page: brand and version, the pages, the classic dashboard and the theme. */
export function Layout() {
  const { mode, setMode } = useTheme();
  const { lang, setLang } = useLang();
  const t = useT();
  const [paletteOpen, setPaletteOpen] = useState(false);
  useScrollRestoration();
  const bar = useStickyHeight<HTMLElement>("nav-h");
  // What trains now: the number beside "Live" and the notifications, from any page.
  const { data: board } = useLiveBoard();
  useLiveNotices(board);
  const running = liveCount(board);

  // Ctrl+K (Cmd+K on a Mac) opens the palette from any page, and closes it when it is open.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!isPaletteKey(e)) return;
      e.preventDefault();
      setPaletteOpen((open) => !open);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const keys = isMac() ? "Cmd K" : "Ctrl K";
  return (
    <div className="min-h-screen">
      {/* Sticky from ``sm`` up; its height reaches the CSS as --nav-h (index.css). */}
      <header ref={bar} className="z-30 border-b border-rule bg-surface sm:sticky sm:top-0">
        <nav
          aria-label={t("nav.main")}
          className="mx-auto flex min-h-12 max-w-[1320px] flex-wrap items-center gap-x-7 gap-y-2 px-4 py-1.5 md:px-6"
        >
          <Link to="/runs" className="flex items-center gap-2.5 text-[15px] font-semibold text-ink hover:no-underline">
            <Mark />
            ParaViT-Lab
            <span className="text-xs font-normal text-ink-2">v{__APP_VERSION__}</span>
          </Link>
          <div className="flex flex-wrap gap-x-4 gap-y-0 text-ui sm:gap-x-5">
            {NAV.map(({ to, label }) => (
              <NavLink
                key={to}
                to={to}
                className={({ isActive }) => cn("py-1", isActive ? "font-medium text-ink" : "text-ink-2 hover:text-ink")}
              >
                {t(label)}
                {to === "/live" && running > 0 && (
                  <span className="ml-1.5 inline-flex items-center gap-1 tabular-nums">
                    <span aria-hidden className="size-1.5 rounded-full bg-serious motion-safe:animate-pulse" />
                    <span aria-hidden>{running}</span>
                    <span className="sr-only">{t("nav.liveCount", { n: running })}</span>
                  </span>
                )}
              </NavLink>
            ))}
          </div>
          <div className="ml-auto flex flex-wrap items-center gap-x-5 gap-y-2">
            <button
              type="button"
              onClick={() => setPaletteOpen(true)}
              aria-label={t("palette.openLabel", { keys })}
              aria-haspopup="dialog"
              className="inline-flex h-8 cursor-pointer items-center gap-2 rounded-control border border-rule-strong px-2.5 text-ui text-ink-2 hover:border-ink hover:text-ink"
            >
              <Search aria-hidden size={14} strokeWidth={1.5} />
              <span className="max-sm:hidden">{t("palette.open")}</span>
              <kbd className="font-sans text-xs max-sm:hidden">{keys}</kbd>
            </button>
            <a href={classicUrl()} target="_blank" rel="noreferrer" className="text-ui text-ink-2 hover:text-ink">
              {t("nav.classic")}
              <span className="sr-only"> {t("nav.newTab")}</span>
            </a>
            <Segmented<Lang>
              label={t("lang.label")}
              options={LANGS.map((l) => ({ value: l, label: t(`lang.${l}`), short: l.toUpperCase() }))}
              value={lang}
              onChange={setLang}
            />
            <Segmented<ThemeMode>
              label={t("theme.label")}
              options={MODES.map((m) => ({ value: m.value, label: t(m.label), icon: <ModeIcon mode={m.value} /> }))}
              value={mode}
              onChange={setMode}
            />
          </div>
        </nav>
      </header>
      <Outlet />
      {paletteOpen && <CommandPalette onClose={() => setPaletteOpen(false)} />}
    </div>
  );
}

/** The width and gutters of a page's content. */
export function Page({ className, children }: { className?: string; children: React.ReactNode }) {
  return <main className={cn("mx-auto min-w-0 max-w-[1320px] px-4 py-6 md:px-6 md:py-8", className)}>{children}</main>;
}
