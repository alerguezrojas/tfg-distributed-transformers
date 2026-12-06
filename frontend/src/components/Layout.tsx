import { Link, NavLink, Outlet } from "react-router-dom";
import { LANGS, useLang, useT, type Lang } from "../i18n";
import { useTheme, type ThemeMode } from "../lib/theme";
import { cn } from "../lib/utils";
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

/** Only pages that exist: Dataset joins when it is built. */
const NAV = [
  { to: "/runs", label: "nav.runs" },
  { to: "/compare", label: "nav.compare" },
  { to: "/launch", label: "nav.launch" },
  { to: "/predictor", label: "nav.predictor" },
] as const;

/** Three stacked layers: the mark of the project. */
function Mark() {
  return (
    <svg width="22" height="22" viewBox="0 0 22 22" aria-hidden="true" className="shrink-0">
      <path d="M11 2 L20 6.5 L11 11 L2 6.5 Z" fill="var(--accent)" />
      <path d="M2 10.5 L11 15 L20 10.5" fill="none" stroke="var(--accent)" strokeWidth="1.6" strokeLinejoin="round" />
      <path d="M2 14.5 L11 19 L20 14.5" fill="none" stroke="var(--accent)" strokeOpacity="0.45" strokeWidth="1.6" strokeLinejoin="round" />
    </svg>
  );
}

/** Top bar on every page: brand and version, the pages, the classic dashboard and the theme. */
export function Layout() {
  const { mode, setMode } = useTheme();
  const { lang, setLang } = useLang();
  const t = useT();
  return (
    <div className="min-h-screen">
      <header className="border-b border-rule bg-surface/90">
        <nav
          aria-label={t("nav.main")}
          className="mx-auto flex min-h-[56px] max-w-[1200px] flex-wrap items-center gap-x-7 gap-y-2 px-4 py-2 md:px-6"
        >
          <Link to="/runs" className="flex items-center gap-2.5 text-[15px] font-semibold text-ink hover:no-underline">
            <Mark />
            ParaViT-Lab
            <span className="text-xs font-normal text-ink-2">v{__APP_VERSION__}</span>
          </Link>
          <div className="flex gap-5 text-ui">
            {NAV.map(({ to, label }) => (
              <NavLink
                key={to}
                to={to}
                className={({ isActive }) => cn("py-1", isActive ? "font-medium text-ink" : "text-ink-2 hover:text-ink")}
              >
                {t(label)}
              </NavLink>
            ))}
          </div>
          <div className="ml-auto flex flex-wrap items-center gap-x-5 gap-y-2">
            <a href={classicUrl()} target="_blank" rel="noreferrer" className="text-ui text-ink-2 hover:text-ink">
              {t("nav.classic")}
              <span className="sr-only"> {t("nav.newTab")}</span>
            </a>
            <Segmented<Lang>
              label={t("lang.label")}
              options={LANGS.map((l) => ({ value: l, label: t(`lang.${l}`) }))}
              value={lang}
              onChange={setLang}
            />
            <Segmented<ThemeMode>
              label={t("theme.label")}
              options={MODES.map((m) => ({ value: m.value, label: t(m.label) }))}
              value={mode}
              onChange={setMode}
            />
          </div>
        </nav>
      </header>
      <Outlet />
    </div>
  );
}

/** The width and gutters of a page's content. */
export function Page({ className, children }: { className?: string; children: React.ReactNode }) {
  return <main className={cn("mx-auto min-w-0 max-w-[1200px] px-4 py-8 md:px-6 md:py-12", className)}>{children}</main>;
}
