import { ExternalLink, Table2 } from "lucide-react";
import { Link, NavLink, Outlet } from "react-router-dom";
import { useTheme, type ThemeMode } from "../lib/theme";
import { cn } from "../lib/utils";
import { Segmented } from "./ui/primitives";

const MODES: readonly { value: ThemeMode; label: string }[] = [
  { value: "system", label: "System" },
  { value: "light", label: "Light" },
  { value: "dark", label: "Dark" },
];

/** The Streamlit dashboard, on its usual port of the same machine. */
function classicUrl(): string {
  const host = typeof location === "object" && location.hostname ? location.hostname : "127.0.0.1";
  return `http://${host}:8501`;
}

const NAV = [{ to: "/runs", label: "Runs", icon: Table2 }];

/** Fixed 220 px sidebar on wide screens; a compact header on narrow ones. */
export function Layout() {
  const { mode, setMode } = useTheme();
  return (
    <div className="min-h-screen md:flex">
      <aside className="flex flex-col gap-3 border-b border-rule bg-surface px-4 py-3 md:sticky md:top-0 md:h-screen md:w-[220px] md:shrink-0 md:gap-6 md:border-r md:border-b-0 md:px-0 md:py-5">
        <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 md:flex-col md:items-stretch md:gap-6">
          <Link to="/runs" className="flex items-baseline gap-2 md:px-5">
            <span className="text-base font-semibold tracking-tight">ParaViT-Lab</span>
            <span className="font-mono text-xs text-ink-3">v{__APP_VERSION__}</span>
          </Link>
          <nav aria-label="Main" className="flex md:flex-col">
            {NAV.map(({ to, label, icon: Icon }) => (
              <NavLink
                key={to}
                to={to}
                className={({ isActive }) =>
                  cn(
                    "flex h-8 items-center gap-2.5 border-l-2 px-3 text-ui md:px-[18px]",
                    isActive ? "border-accent font-medium text-ink" : "border-transparent text-ink-2 hover:text-ink",
                  )
                }
              >
                <Icon aria-hidden size={16} strokeWidth={1.5} />
                {label}
              </NavLink>
            ))}
          </nav>
        </div>
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2 md:mt-auto md:flex-col md:items-stretch md:gap-3 md:px-5">
          <a
            href={classicUrl()}
            target="_blank"
            rel="noreferrer"
            className="flex items-center gap-1.5 text-ui text-ink-2 hover:text-ink"
          >
            Classic dashboard
            <ExternalLink aria-hidden size={14} strokeWidth={1.5} />
          </a>
          <Segmented label="Colour theme" options={MODES} value={mode} onChange={setMode} />
        </div>
      </aside>
      <main className="min-w-0 flex-1">
        <div className="mx-auto max-w-[1440px] px-4 py-6 md:px-8 md:py-8">
          <Outlet />
        </div>
      </main>
    </div>
  );
}
