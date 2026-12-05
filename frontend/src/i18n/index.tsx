// Interface language (docs/web_idiomas.md): English by default, Spanish on request. The messages
// live in en.ts (the source) and es.ts (same type: it does not compile if a key is missing).
import { useQueryClient } from "@tanstack/react-query";
import { createContext, Fragment, useCallback, useContext, useMemo, useState, type ReactNode } from "react";
import { en, type MessageKey } from "./en";
import { es } from "./es";

export type Lang = "en" | "es";
export const LANGS: readonly Lang[] = ["en", "es"];

const KEY = "paravit-lang";

const MESSAGES: Record<Lang, Record<MessageKey, string>> = { en, es };

export type Params = Record<string, string | number | null | undefined>;

function isLang(v: unknown): v is Lang {
  return v === "en" || v === "es";
}

function initialLang(): Lang {
  // ?lang=es wins over the saved choice (to link to or screenshot a given language).
  const asked = new URLSearchParams(typeof location === "object" ? location.search : "").get("lang");
  if (isLang(asked)) return asked;
  try {
    const saved = localStorage.getItem(KEY);
    if (isLang(saved)) return saved;
  } catch {
    // storage unavailable: English
  }
  return "en";
}

let current: Lang = initialLang();

/** The language in use (also what the API client sends in ``X-Paravit-Lang``). */
export function getLang(): Lang {
  return current;
}

/** Change the language without touching storage or React (the provider and the tests use it). */
export function setCurrentLang(lang: Lang): void {
  current = lang;
  if (typeof document === "object") document.documentElement.lang = lang;
}

/** The message ``key`` in ``lang`` with its ``{name}`` placeholders filled in. */
export function translate(key: MessageKey, params?: Params, lang: Lang = current): string {
  const text = MESSAGES[lang][key];
  if (!params) return text;
  return text.replace(/\{(\w+)\}/g, (whole, name: string) => (name in params ? String(params[name] ?? "-") : whole));
}

export type TFunction = (key: MessageKey, params?: Params) => string;

/** ``translate`` in the current language, for the code outside components (chart builders). A
 * language change remounts the app (see LangProvider), so nothing keeps a stale text. */
export const t: TFunction = (key, params) => translate(key, params);

interface LangValue {
  lang: Lang;
  setLang: (lang: Lang) => void;
}

const LangContext = createContext<LangValue | null>(null);

setCurrentLang(current);

/** Holds the language. Changing it saves the choice, sets ``<html lang>``, invalidates the
 * queries (the server answers its phrases in the new language) and remounts the tree below, so
 * every text, memoised chart included, is rebuilt in the new language. */
export function LangProvider({ children }: { children: ReactNode }) {
  const [lang, setLangState] = useState<Lang>(current);
  const client = useQueryClient();
  const setLang = useCallback(
    (next: Lang) => {
      if (next === current) return;
      setCurrentLang(next);
      try {
        localStorage.setItem(KEY, next);
      } catch {
        // not persisted
      }
      setLangState(next);
      void client.invalidateQueries();
    },
    [client],
  );
  const value = useMemo(() => ({ lang, setLang }), [lang, setLang]);
  return (
    <LangContext.Provider value={value}>
      <Fragment key={lang}>{children}</Fragment>
    </LangContext.Provider>
  );
}

export function useLang(): LangValue {
  return useContext(LangContext) ?? { lang: current, setLang: setCurrentLang };
}

/** ``t(key, params)`` of the current language, for components. */
export function useT(): TFunction {
  const { lang } = useLang();
  return useCallback((key, params) => translate(key, params, lang), [lang]);
}

/** A message with `**bold**` parts as React nodes (the few sentences that put a figure in bold). */
export function boldParts(text: string): ReactNode[] {
  return text.split("**").map((piece, i) => (i % 2 ? <strong key={i}>{piece}</strong> : piece));
}
