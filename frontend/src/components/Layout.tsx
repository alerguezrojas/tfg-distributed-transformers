import { useEffect, useState } from "react";
import { Link, NavLink, Outlet, useLocation } from "react-router-dom";
import { LANGS, useLang, useT, type Lang } from "../i18n";
import { liveCount } from "../lib/liveBoard";
import { useLiveBoard, useLiveNotices } from "../lib/liveHooks";
import { isMac, isPaletteKey } from "../lib/palette";
import { useScrollRestoration } from "../lib/scrollHooks";
import { useStickyHeight } from "../lib/stickyHooks";
import { useTheme, type ThemeMode } from "../lib/theme";
import { cn } from "../lib/utils";
import { CommandPalette } from "./CommandPalette";
import { Cover } from "./landing/Cover";

const MODES = [
  { value: "system", label: "theme.system" },
  { value: "light", label: "theme.light" },
  { value: "dark", label: "theme.dark" },
] as const;

/** The pages of the dashboard: what is trained, and what helps to decide what to train. */
const NAV = [
  [
    { to: "/runs", label: "nav.runs" },
    { to: "/live", label: "nav.live" },
    { to: "/compare", label: "nav.compare" },
    { to: "/launch", label: "nav.launch" },
  ],
  [
    { to: "/predictor", label: "nav.predictor" },
    { to: "/datasets", label: "nav.dataset" },
    { to: "/models", label: "nav.models" },
    { to: "/disk", label: "nav.disk" },
  ],
] as const;

/** Side bar on every page (a top bar below ``lg``): brand, search, the pages, and the preferences. At
 * ``/`` the cover comes first and the app, on the list of runs, is under it. */
export function Layout() {
  const t = useT();
  const [paletteOpen, setPaletteOpen] = useState(false);
  const cover = useLocation().pathname === "/";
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
    <>
      {cover && <Cover />}
      <div id="list" tabIndex={-1} className={cn("min-h-screen scroll-mt-0! outline-none lg:grid lg:grid-cols-[14rem_minmax(0,1fr)]", cover && "border-t border-rule")}>
        {/* Up to ``lg`` it is a sticky top bar and its height reaches the CSS as --nav-h; from there on
            it is beside the page and takes nothing from the top (index.css). */}
        <header
          ref={bar}
          className="z-30 flex flex-wrap items-center gap-x-5 gap-y-1.5 border-rule bg-side px-4 py-2 max-lg:border-b max-sm:gap-x-2 max-sm:px-3 sm:sticky sm:top-0 lg:h-screen lg:flex-col lg:flex-nowrap lg:items-stretch lg:gap-6 lg:overflow-y-auto lg:border-r lg:px-3 lg:py-4"
        >
          <Link to="/" className="display inline-flex min-h-6 items-center text-[1.3125rem] text-ink hover:text-ink hover:no-underline lg:px-2">
            ParaViT-Lab
          </Link>
          <button
            type="button"
            onClick={() => setPaletteOpen(true)}
            aria-label={t("palette.openLabel", { keys })}
            aria-haspopup="dialog"
            className="inline-flex h-8 cursor-pointer items-center gap-2 rounded-control border border-rule bg-page px-2.5 text-ui text-ink-2 hover:border-rule-strong hover:text-ink max-lg:order-last max-lg:ml-auto"
          >
            <span>{t("palette.open")}</span>
            <kbd className="ml-auto font-sans text-xs max-sm:hidden">{keys}</kbd>
          </button>
          <nav aria-label={t("nav.main")} className="flex flex-wrap gap-x-4 text-ui max-lg:order-last max-lg:basis-full lg:flex-col lg:gap-5">
            {NAV.map((group, g) => (
              <div key={g} className="contents lg:flex lg:flex-col lg:gap-px">
                {group.map(({ to, label }) => (
                  <NavLink
                    key={to}
                    to={to}
                    className={({ isActive }) =>
                      cn(
                        "flex items-center py-1 text-sm hover:no-underline lg:px-2",
                        isActive || (cover && to === "/runs") ? "font-medium text-ink underline decoration-1 underline-offset-[5px] hover:text-ink hover:underline" : "text-ink-2 hover:text-ink",
                      )
                    }
                  >
                    {t(label)}
                    {to === "/live" && running > 0 && (
                      <span className="ml-1.5 text-ink tabular-nums lg:ml-auto">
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
            <Preferences />
            <span className="basis-full text-xs text-ink-2 max-lg:hidden">v{__APP_VERSION__}</span>
          </div>
        </header>
        <div className="min-w-0">
          <Outlet />
        </div>
      </div>
      {paletteOpen && <CommandPalette onClose={() => setPaletteOpen(false)} />}
    </>
  );
}

/** Language and theme, in words. */
function Preferences() {
  const { mode, setMode } = useTheme();
  const { lang, setLang } = useLang();
  const t = useT();
  return (
    <>
      <Choice<Lang> label={t("lang.label")} options={LANGS.map((l) => ({ value: l, label: t(`lang.${l}`) }))} value={lang} onChange={setLang} />
      <Choice<ThemeMode> label={t("theme.label")} options={MODES.map((m) => ({ value: m.value, label: t(m.label) }))} value={mode} onChange={setMode} />
    </>
  );
}

/** A few words to choose from, the chosen one in ink. */
function Choice<T extends string>({ label, options, value, onChange }: { label: string; options: { value: T; label: string }[]; value: T; onChange: (v: T) => void }) {
  return (
    <div role="group" aria-label={label} className="flex basis-full gap-3 max-lg:basis-auto">
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          aria-pressed={o.value === value}
          onClick={() => onChange(o.value)}
          className={cn("min-h-6 cursor-pointer text-xs", o.value === value ? "font-medium text-ink underline underline-offset-4" : "text-ink-2 hover:text-ink")}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

/** The content of a page: one measure for all of them (``page-w``), centred in what the menu leaves
 * free; the bars over it use the same one, so that everything shares its edges on a wide screen. */
export function Page({ className, children }: { className?: string; children: React.ReactNode }) {
  return <main className={cn("page-w min-w-0 py-4", className)}>{children}</main>;
}
