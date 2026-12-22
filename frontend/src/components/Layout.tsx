import { Activity, Boxes, Columns2, Gauge, Images, Monitor, Moon, Play, Rows3, Search, Sun } from "lucide-react";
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

/** The pages of the dashboard: what is trained, and what helps to decide what to train. */
const NAV = [
  [
    { to: "/runs", label: "nav.runs", icon: Rows3 },
    { to: "/live", label: "nav.live", icon: Activity },
    { to: "/compare", label: "nav.compare", icon: Columns2 },
    { to: "/launch", label: "nav.launch", icon: Play },
  ],
  [
    { to: "/predictor", label: "nav.predictor", icon: Gauge },
    { to: "/datasets", label: "nav.dataset", icon: Images },
    { to: "/models", label: "nav.models", icon: Boxes },
  ],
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

/** Side bar on every page (a top bar below ``lg``): brand, search, the pages, and the preferences. */
export function Layout() {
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
    <div className="min-h-screen lg:pl-56">
      {/* Up to ``lg`` it is a sticky top bar and its height reaches the CSS as --nav-h; from there on
          it is beside the page and takes nothing from the top (index.css). */}
      <header
        ref={bar}
        className="z-30 flex flex-wrap items-center gap-x-5 gap-y-1.5 border-rule bg-side px-4 py-2 max-lg:border-b max-sm:gap-x-2 max-sm:px-3 sm:sticky sm:top-0 lg:fixed lg:inset-y-0 lg:left-0 lg:w-56 lg:flex-col lg:flex-nowrap lg:items-stretch lg:gap-5 lg:overflow-y-auto lg:border-r lg:px-3 lg:py-4"
      >
        <Link to="/runs" className="flex items-center gap-2.5 text-[15px] font-semibold text-ink hover:text-ink hover:no-underline lg:px-2">
          <Mark />
          ParaViT-Lab
        </Link>
        <button
          type="button"
          onClick={() => setPaletteOpen(true)}
          aria-label={t("palette.openLabel", { keys })}
          aria-haspopup="dialog"
          className="inline-flex h-8 cursor-pointer items-center gap-2 rounded-control border border-rule bg-page px-2.5 text-ui text-ink-2 hover:border-rule-strong hover:text-ink max-lg:order-last max-lg:ml-auto"
        >
          <Search aria-hidden size={14} strokeWidth={1.5} />
          <span className="max-sm:hidden">{t("palette.open")}</span>
          <kbd className="ml-auto font-sans text-xs max-sm:hidden">{keys}</kbd>
        </button>
        <nav aria-label={t("nav.main")} className="flex flex-wrap gap-x-4 text-ui max-lg:order-last max-lg:basis-full lg:flex-col lg:gap-5">
          {NAV.map((group, g) => (
            <div key={g} className="contents lg:flex lg:flex-col lg:gap-px">
              {group.map(({ to, label, icon: Icon }) => (
                <NavLink
                  key={to}
                  to={to}
                  className={({ isActive }) =>
                    cn(
                      "flex items-center gap-2.5 rounded-control py-1 hover:no-underline lg:px-2 lg:py-1.5",
                      isActive ? "font-medium text-ink hover:text-ink lg:bg-surface-2" : "text-ink-2 hover:text-ink",
                    )
                  }
                >
                  <Icon aria-hidden size={16} strokeWidth={1.6} className="shrink-0 max-lg:hidden" />
                  {t(label)}
                  {to === "/live" && running > 0 && (
                    <span className="ml-1.5 inline-flex items-center gap-1 tabular-nums lg:ml-auto">
                      <span aria-hidden className="size-1.5 rounded-full bg-serious motion-safe:animate-pulse" />
                      <span aria-hidden>{running}</span>
                      <span className="sr-only">{t("nav.liveCount", { n: running })}</span>
                    </span>
                  )}
                </NavLink>
              ))}
            </div>
          ))}
        </nav>
        <div className="flex items-center gap-2 lg:mt-auto lg:flex-wrap lg:px-2">
          <a href={classicUrl()} target="_blank" rel="noreferrer" className="basis-full text-ui text-ink-2 hover:text-ink max-lg:hidden">
            {t("nav.classic")}
            <span className="sr-only"> {t("nav.newTab")}</span>
          </a>
          <Preferences />
          <span className="basis-full text-xs text-ink-2 max-lg:hidden">v{__APP_VERSION__}</span>
        </div>
      </header>
      <Outlet />
      {paletteOpen && <CommandPalette onClose={() => setPaletteOpen(false)} />}
    </div>
  );
}

/** Language and theme. */
function Preferences() {
  const { mode, setMode } = useTheme();
  const { lang, setLang } = useLang();
  const t = useT();
  return (
    <>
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
    </>
  );
}

/** The width and gutters of a page's content: all the screen up to where lines get too long. */
export function Page({ className, children }: { className?: string; children: React.ReactNode }) {
  return <main className={cn("min-w-0 max-w-[1720px] px-4 py-4 md:px-5", className)}>{children}</main>;
}
