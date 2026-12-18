import { useQuery } from "@tanstack/react-query";
import { Search, X } from "lucide-react";
import { useCallback, useEffect, useId, useMemo, useRef, useState, type KeyboardEvent } from "react";
import { useMatch, useNavigate } from "react-router-dom";
import { LANGS, useLang, useT, type Lang } from "../i18n";
import type { MessageKey } from "../i18n/en";
import { api } from "../lib/api";
import { compareHref } from "../lib/compare";
import { datasetHref } from "../lib/datasets";
import { modelHref } from "../lib/models";
import { datasetName, modelName, runHeading, runTags } from "../lib/names";
import { GROUP_ORDER, moveIndex, search, type PaletteGroup, type PaletteItem } from "../lib/palette";
import { useTheme, type ThemeMode } from "../lib/theme";
import { cn, fmtDate } from "../lib/utils";

const PAGES: { to: string; label: MessageKey }[] = [
  { to: "/runs", label: "nav.runs" },
  { to: "/compare", label: "nav.compare" },
  { to: "/launch", label: "nav.launch" },
  { to: "/predictor", label: "nav.predictor" },
  { to: "/datasets", label: "nav.dataset" },
  { to: "/models", label: "nav.models" },
];

const RUN_TABS: { to: string; label: MessageKey }[] = [
  { to: "", label: "run.tab.overview" },
  { to: "training", label: "run.tab.training" },
  { to: "errors", label: "run.tab.errors" },
  { to: "inside", label: "run.tab.inside" },
  { to: "log", label: "run.tab.log" },
];

const MODES: { value: ThemeMode; label: MessageKey }[] = [
  { value: "system", label: "theme.system" },
  { value: "light", label: "theme.light" },
  { value: "dark", label: "theme.dark" },
];

const GROUP_LABEL: Record<PaletteGroup, MessageKey> = {
  run: "palette.group.run",
  pages: "palette.group.pages",
  datasets: "palette.group.datasets",
  models: "palette.group.models",
  actions: "palette.group.actions",
  runs: "palette.group.runs",
};

/** Ctrl+K: jump to a run, a page or a tab of the current run, or do something (compare, switch the
 * language or the theme) by typing a few letters. Opened and closed by the top bar (``Layout``). */
export function CommandPalette({ onClose }: { onClose: () => void }) {
  const t = useT();
  const navigate = useNavigate();
  const { lang, setLang } = useLang();
  const { mode, setMode } = useTheme();
  const here = useMatch("/runs/:id/*");
  const currentId = here?.params.id ?? null;
  const { data: runs } = useQuery({ queryKey: ["runs"], queryFn: api.runs });
  const { data: datasets } = useQuery({ queryKey: ["datasets"], queryFn: api.datasets, retry: false });
  const { data: catalog } = useQuery({ queryKey: ["models"], queryFn: api.models, retry: false });

  const [query, setQuery] = useState("");
  const [active, setActive] = useState(0);
  const input = useRef<HTMLInputElement>(null);
  const close = useRef<HTMLButtonElement>(null);
  const uid = useId();
  const listId = `${uid}-list`;

  const items = useMemo<PaletteItem[]>(() => {
    const go = (to: string) => () => navigate(to);
    const out: PaletteItem[] = [];
    if (currentId) {
      for (const tab of RUN_TABS) out.push({ id: `tab:${tab.to}`, group: "run", label: t(tab.label), perform: go(`/runs/${encodeURIComponent(currentId)}${tab.to ? `/${tab.to}` : ""}`) });
    }
    for (const p of PAGES) out.push({ id: `page:${p.to}`, group: "pages", label: t(p.label), perform: go(p.to) });
    for (const d of datasets ?? []) {
      out.push({
        id: `dataset:${d.name}`,
        group: "datasets",
        label: datasetName(d.name),
        hint: t("palette.dataset.hint"),
        keywords: `${d.name} dataset ${d.task} ${d.headline}`,
        perform: go(datasetHref(d.name)),
      });
    }
    for (const m of catalog?.models ?? []) {
      out.push({
        id: `model:${m.id}`,
        group: "models",
        label: modelName(m.id),
        hint: t("palette.model.hint"),
        keywords: `${m.id} model modelo ${m.family_label}`,
        perform: go(modelHref(m.id)),
      });
    }
    if (currentId) out.push({ id: "act:compare", group: "actions", label: t("palette.action.compare"), keywords: "compare", perform: go(compareHref([currentId])) });
    for (const l of LANGS as readonly Lang[]) {
      if (l !== lang) out.push({ id: `act:lang:${l}`, group: "actions", label: t("palette.action.lang", { lang: t(`lang.${l}`) }), keywords: "language idioma", perform: () => setLang(l) });
    }
    for (const m of MODES) {
      if (m.value !== mode) out.push({ id: `act:theme:${m.value}`, group: "actions", label: t("palette.action.theme", { mode: t(m.label) }), keywords: "theme tema", perform: () => setMode(m.value) });
    }
    for (const r of runs ?? []) {
      out.push({
        id: `run:${r.id}`,
        group: "runs",
        label: runHeading(r.model, r.dataset),
        hint: [runTags(r.title), fmtDate(r.started_at), r.state_label].filter(Boolean).join(", "),
        keywords: `${r.id} ${r.title} ${r.model} ${r.dataset} ${r.env} ${r.started_at}`,
        perform: go(`/runs/${encodeURIComponent(r.id)}`),
      });
    }
    return out;
  }, [t, navigate, currentId, lang, setLang, mode, setMode, runs, datasets, catalog]);

  const results = useMemo(() => search(items, query), [items, query]);
  const current = Math.min(active, Math.max(results.length - 1, 0));

  // Focus goes into the dialog and returns to what had it when the palette closes.
  useEffect(() => {
    const before = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    input.current?.focus();
    return () => before?.focus?.();
  }, []);

  useEffect(() => {
    document.getElementById(`${uid}-opt-${current}`)?.scrollIntoView?.({ block: "nearest" });
  }, [current, uid]);

  const run = useCallback(
    (item: PaletteItem | undefined) => {
      if (!item) return;
      onClose();
      item.perform();
    },
    [onClose],
  );

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      onClose();
    } else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      setActive(moveIndex(current, e.key === "ArrowDown" ? 1 : -1, results.length));
    } else if (e.key === "Enter") {
      if (e.nativeEvent.isComposing || e.target === close.current) return;
      e.preventDefault();
      run(results[current]);
    } else if (e.key === "Tab") {
      // Keep the focus in the dialog: the field and the close button, in a loop.
      const stops: HTMLElement[] = [];
      if (input.current) stops.push(input.current);
      if (close.current) stops.push(close.current);
      const at = stops.indexOf(document.activeElement as HTMLElement);
      const next = stops[moveIndex(at < 0 ? 0 : at, e.shiftKey ? -1 : 1, stops.length)];
      e.preventDefault();
      next?.focus();
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-start justify-center px-3 pt-[10vh] sm:pt-[14vh]" onKeyDown={onKeyDown}>
      <div aria-hidden className="palette-fade absolute inset-0 bg-ink/40" onClick={onClose} />
      <div
        role="dialog"
        aria-modal="true"
        aria-label={t("palette.title")}
        className="palette-pop relative flex max-h-[70vh] w-full max-w-xl flex-col overflow-hidden rounded-surface bg-surface border border-ink"
      >
        <div className="flex items-center gap-2 border-b border-rule-soft px-4">
          <Search aria-hidden size={16} strokeWidth={1.5} className="shrink-0 text-ink-2" />
          <input
            ref={input}
            type="text"
            role="combobox"
            aria-expanded="true"
            aria-controls={listId}
            aria-autocomplete="list"
            aria-activedescendant={results.length ? `${uid}-opt-${current}` : undefined}
            aria-label={t("palette.placeholder")}
            placeholder={t("palette.placeholder")}
            autoComplete="off"
            spellCheck={false}
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setActive(0);
            }}
            className="h-14 min-w-0 flex-1 bg-transparent text-base text-ink outline-none focus-visible:outline-none placeholder:text-ink-2"
          />
          <button
            ref={close}
            type="button"
            onClick={onClose}
            aria-label={t("palette.close")}
            className="inline-flex size-8 shrink-0 cursor-pointer items-center justify-center rounded-control text-ink-2 hover:bg-surface-2 hover:text-ink"
          >
            <X aria-hidden size={16} strokeWidth={1.5} />
          </button>
        </div>
        <div id={listId} role="listbox" aria-label={t("palette.title")} className="min-h-0 flex-1 overflow-y-auto p-2">
          {results.length === 0 && <p className="m-0 px-3 py-6 text-center text-ui text-ink-2">{t("palette.none", { query: query.trim() })}</p>}
          {GROUP_ORDER.map((group) => {
            const mine = results.filter((r) => r.group === group);
            if (!mine.length) return null;
            return (
              <div key={group} role="group" aria-labelledby={`${uid}-g-${group}`} className="pb-1">
                <p id={`${uid}-g-${group}`} className="m-0 px-3 pt-2 pb-1 text-xs font-medium text-ink-2">
                  {t(GROUP_LABEL[group])}
                </p>
                {mine.map((item) => {
                  const i = results.indexOf(item);
                  return (
                    <div
                      key={item.id}
                      id={`${uid}-opt-${i}`}
                      role="option"
                      aria-selected={i === current}
                      onMouseMove={() => i !== current && setActive(i)}
                      onClick={() => run(item)}
                      className={cn(
                        "flex min-h-10 cursor-pointer items-baseline gap-3 rounded-control px-3 py-2 text-ui",
                        i === current ? "bg-surface-2 text-ink" : "text-ink",
                      )}
                    >
                      <span className="min-w-0 truncate font-medium">{item.label}</span>
                      {item.hint && <span className="ml-auto shrink-0 text-ink-2 max-sm:hidden">{item.hint}</span>}
                    </div>
                  );
                })}
              </div>
            );
          })}
        </div>
        <p className="m-0 border-t border-rule-soft px-4 py-2.5 text-xs text-ink-2 max-sm:hidden">{t("palette.hint")}</p>
        <p className="sr-only" role="status" aria-live="polite">
          {t("palette.count", { n: results.length })}
        </p>
      </div>
    </div>
  );
}
