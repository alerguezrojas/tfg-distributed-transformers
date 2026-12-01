import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";

const KEY = "paravit-theme";

export type ThemeMode = "system" | "light" | "dark";

interface ThemeValue {
  /** What the person chose: follow the system, or force light or dark. */
  mode: ThemeMode;
  setMode: (mode: ThemeMode) => void;
  /** What is actually shown (the system's preference resolved), for the charts. */
  dark: boolean;
}

const ThemeContext = createContext<ThemeValue>({ mode: "system", setMode: () => {}, dark: false });

function initialMode(): ThemeMode {
  // ?theme=dark|light wins over the saved choice (to link to or screenshot a given look).
  const asked = new URLSearchParams(typeof location === "object" ? location.search : "").get("theme");
  if (asked === "dark" || asked === "light") return asked;
  try {
    const saved = localStorage.getItem(KEY);
    if (saved === "dark" || saved === "light") return saved;
  } catch {
    // storage unavailable: follow the system
  }
  return "system";
}

function systemDark(): boolean {
  return typeof matchMedia === "function" && !!matchMedia("(prefers-color-scheme: dark)")?.matches;
}

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [mode, setModeState] = useState<ThemeMode>(initialMode);
  const [system, setSystem] = useState(systemDark);

  // Follow the system while "System" is chosen.
  useEffect(() => {
    if (typeof matchMedia !== "function") return;
    const query = matchMedia("(prefers-color-scheme: dark)");
    if (!query || typeof query.addEventListener !== "function") return;
    const onChange = () => setSystem(query.matches);
    query.addEventListener("change", onChange);
    return () => query.removeEventListener("change", onChange);
  }, []);

  // The tokens in index.css react to <html data-theme>; without it they follow the system.
  useEffect(() => {
    const root = document.documentElement;
    if (mode === "system") root.removeAttribute("data-theme");
    else root.setAttribute("data-theme", mode);
  }, [mode]);

  const setMode = useCallback((next: ThemeMode) => {
    setModeState(next);
    try {
      if (next === "system") localStorage.removeItem(KEY);
      else localStorage.setItem(KEY, next);
    } catch {
      // not persisted
    }
  }, []);

  const dark = mode === "system" ? system : mode === "dark";
  const value = useMemo(() => ({ mode, setMode, dark }), [mode, setMode, dark]);
  return <ThemeContext.Provider value={value}>{children}</ThemeContext.Provider>;
}

export function useTheme(): ThemeValue {
  return useContext(ThemeContext);
}
