import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { useT } from "../../i18n";
import { api, type ExploreFamily } from "../../lib/api";
import { attentionOf, attending, depth, pickFamilies, type Attention, type FamilyOrder } from "../../lib/families";
import { fmtDay, fmtInt } from "../../lib/format";
import { modelName } from "../../lib/names";
import { useFocusOnOpen } from "../../lib/useFocusOnOpen";
import { Notice } from "../inside/common";
import { Button, Segmented, ShowAllButton } from "../ui/primitives";
import { Outline, OutlineKey } from "./Outline";
import { CardGrid, Facts } from "./parts";

const FIRST = 12;
const ORDERS = ["popular", "top1", "name"] as const satisfies readonly FamilyOrder[];
const KINDS = ["all", "some", "none"] as const satisfies readonly Attention[];

/** The whole library of timm, family by family, each with the outline of its most downloaded network. */
export function ExploreFamilies({ text, onOpen }: { text: string; onOpen: (key: string) => void }) {
  const t = useT();
  const [order, setOrder] = useState<FamilyOrder>("popular");
  const [kind, setKind] = useState<Attention | "any">("any");
  const [all, setAll] = useState(false);
  const q = useQuery({ queryKey: ["explore", "families"], queryFn: api.exploreFamilies });
  if (q.isPending) return <p className="text-ink-2">{t("ex.loading")}</p>;
  if (q.error) return <Notice>{t("ex.loadError", { message: q.error.message })}</Notice>;
  const found = pickFamilies(q.data.families, text, order, kind === "any" ? null : kind);
  return (
    <section aria-label={t("fam.title")} className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center justify-between gap-x-8 gap-y-3">
        <Segmented label={t("fam.kind")} value={kind} onChange={setKind} options={[{ value: "any", label: t("fam.kind.any") }, ...KINDS.map((k) => ({ value: k, label: t(`fam.kind.${k}`) }))]} />
        <Segmented label={t("fam.order")} value={order} onChange={setOrder} options={ORDERS.map((o) => ({ value: o, label: t(`fam.order.${o}`) }))} />
      </div>
      <OutlineKey />
      {found.length === 0 && <p className="m-0 text-ink-2">{t("fam.none")}</p>}
      <CardGrid label={t("fam.title")}>
        {(all ? found : found.slice(0, FIRST)).map((f) => (
          <li key={f.key} className="flex">
            <FamilyCard f={f} onOpen={() => onOpen(f.key)} />
          </li>
        ))}
      </CardGrid>
      {found.length > FIRST && <ShowAllButton expanded={all} total={found.length} onToggle={() => setAll(!all)} />}
      <p className="m-0 max-w-3xl text-ui text-ink-2">{t("fam.source", { n: fmtInt(q.data.total), date: fmtDay(q.data.built) })}</p>
    </section>
  );
}

function FamilyCard({ f, onOpen }: { f: ExploreFamily; onOpen: () => void }) {
  const t = useT();
  return (
    <article className="panel relative flex min-w-0 flex-1 flex-col gap-4 p-5 hover:bg-surface-2">
      <Outline outline={f.outline} />
      <div>
        <h3 className="display m-0 text-[1.3125rem] leading-7 [overflow-wrap:anywhere]">
          {/* The button covers the card. */}
          <button type="button" onClick={onOpen} className="cursor-pointer text-left after:absolute after:inset-0">
            {f.label}
          </button>
        </h3>
        {f.idea && <p className="m-0 mt-1 text-ui">{f.idea}.</p>}
      </div>
      <Facts
        rows={[
          [t("fam.fact.models"), fmtInt(f.n_models)],
          [t("ex.fact.params"), sizes(f, t)],
          [t("fam.fact.top1"), f.top1 == null ? t("ex.noTop1") : `${fmtInt(f.top1, 1)} %`],
          [t("hub.fact.downloads"), fmtInt(f.downloads)],
          ...(f.n_runs > 0 ? [[t("nav.runs"), fmtInt(f.n_runs)] as const] : []),
        ]}
      />
    </article>
  );
}

function sizes(f: ExploreFamily, t: ReturnType<typeof useT>): string {
  const [least, most] = f.params_m.map((v) => fmtInt(v, v < 10 ? 1 : 0)) as [string, string];
  return least === most ? t("ex.millions", { n: least }) : t("fam.sizes", { from: least, to: most });
}

/** What a family is, above its networks. */
export function FamilyHead({ family, onBack }: { family: string; onBack: () => void }) {
  const t = useT();
  const back = useFocusOnOpen();
  const q = useQuery({ queryKey: ["explore", "families"], queryFn: api.exploreFamilies });
  const f = q.data?.families.find((x) => x.key === family);
  const kind = f && attentionOf(f.outline);
  return (
    <header className="flex flex-col gap-3">
      <Button ref={back} type="button" onClick={onBack} className="self-start">
        {t("fam.back")}
      </Button>
      <h2 className="display m-0 text-[1.625rem] leading-8">{f?.label ?? family}</h2>
      {f?.idea && <p className="m-0 max-w-3xl">{f.idea}.</p>}
      {f && kind && (
        <p className="m-0 max-w-3xl text-ui text-ink-2">
          {t(`fam.reads.${kind}`, { name: modelName(f.face), a: attending(f.outline), n: depth(f.outline) })}
        </p>
      )}
      <OutlineKey />
    </header>
  );
}
