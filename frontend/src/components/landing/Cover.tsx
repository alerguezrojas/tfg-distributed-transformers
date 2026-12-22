import { useRef, useState, type MouseEvent } from "react";
import { Link } from "react-router-dom";
import { useT } from "../../i18n";
import type { MessageKey } from "../../i18n/en";
import { Orbit } from "./Orbit";

/** What the app is for, each with the page that does it. */
const USES: { to: string; label: MessageKey; what: MessageKey }[] = [
  { to: "/predictor", label: "cover.predict", what: "cover.predict.what" },
  { to: "/launch", label: "cover.launch", what: "cover.launch.what" },
  { to: "/live", label: "cover.live", what: "cover.live.what" },
  { to: "/compare", label: "cover.compare", what: "cover.compare.what" },
  { to: "/datasets?view=explore", label: "cover.explore", what: "cover.explore.what" },
];

const still = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/** Go down to a part of this page without leaving a trace in the history. */
function goTo(e: MouseEvent<HTMLAnchorElement>) {
  const target = document.getElementById(e.currentTarget.hash.slice(1));
  if (!target) return;
  e.preventDefault();
  target.scrollIntoView({ behavior: still() ? "auto" : "smooth" });
  target.focus({ preventScroll: true });
}

/** The cover, over the list of runs at ``/``: the name with the pictures the networks learn from
 * going round it, and what the app does. */
export function Cover() {
  const t = useT();
  const name = useRef<HTMLHeadingElement>(null);
  const [moving, setMoving] = useState(() => !still());
  return (
    <>
      <section aria-label="ParaViT-Lab" className="relative h-svh min-h-[30rem] overflow-hidden bg-page">
        <Orbit name={name} moving={moving} />
        <div className="absolute inset-x-0 top-[46%] flex -translate-y-1/2 justify-center">
          <h1 ref={name} className="display m-0 text-[min(10vw,24vh,17rem)] max-sm:text-[12.5vw] leading-none tracking-[-0.03em] whitespace-nowrap">
            ParaViT-Lab
          </h1>
        </div>
        <a href="#what" onClick={goTo} className="cover-cue absolute bottom-0 left-1/2 flex min-h-6 -translate-x-1/2 flex-col items-center gap-2 text-ui text-ink-2 hover:text-ink hover:no-underline">
          {t("cover.cue")}
          <span aria-hidden className="cover-line" data-moving={moving} />
        </a>
        <button type="button" onClick={() => setMoving(!moving)} className="absolute right-4 bottom-3 min-h-6 cursor-pointer text-xs text-ink-2 hover:text-ink max-sm:right-3">
          {t(moving ? "cover.pause" : "cover.play")}
        </button>
      </section>
      <section id="what" tabIndex={-1} aria-labelledby="what-title" className="scroll-mt-0! bg-page outline-none">
        <div className="page-w grid gap-x-20 gap-y-12 py-24 lg:grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)] lg:py-36">
          <div className="flex flex-col items-start gap-6">
            <h2 id="what-title" className="display m-0 max-w-[19em] text-[clamp(1.75rem,3.1vw,3rem)] leading-[1.15] text-balance">
              {t("cover.title")}
            </h2>
            <p className="m-0 max-w-[36em] text-base text-ink-2">{t("cover.vit")}</p>
            <a href="#list" onClick={goTo} className="inline-flex min-h-6 items-center text-base text-accent">
              {t("cover.toRuns")}
            </a>
          </div>
          <dl className="m-0 border-b border-rule">
            {USES.map((u) => (
              <div key={u.to} className="grid gap-x-6 gap-y-1 border-t border-rule py-4 sm:grid-cols-[8rem_minmax(0,1fr)]">
                <dt>
                  <Link to={u.to} className="inline-flex min-h-6 items-center font-medium">
                    {t(u.label)}
                  </Link>
                </dt>
                <dd className="m-0 text-ink-2">{t(u.what)}</dd>
              </div>
            ))}
          </dl>
          <p className="m-0 text-xs text-ink-2 lg:col-span-2">{t("cover.credit")}</p>
        </div>
      </section>
    </>
  );
}
