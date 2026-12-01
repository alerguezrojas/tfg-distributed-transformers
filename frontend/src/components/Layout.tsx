import { Link, NavLink, Outlet } from "react-router-dom";
import { useTheme } from "../lib/theme";
import { Button } from "./ui/primitives";

export function Layout() {
  const { dark, toggle } = useTheme();
  return (
    <div className="min-h-screen">
      <header className="border-b border-border bg-card">
        <div className="mx-auto flex max-w-7xl items-center gap-6 px-4 py-3 sm:px-6">
          <Link to="/runs" className="text-base font-semibold tracking-tight">
            ParaViT-Lab
          </Link>
          <nav className="flex gap-4 text-sm">
            <NavLink
              to="/runs"
              className={({ isActive }) => (isActive ? "font-medium" : "text-muted-foreground hover:text-foreground")}
            >
              Runs
            </NavLink>
          </nav>
          <Button className="ml-auto" onClick={toggle} aria-label="Toggle colour theme">
            {dark ? "Light" : "Dark"}
          </Button>
        </div>
      </header>
      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        <Outlet />
      </main>
    </div>
  );
}
