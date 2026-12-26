import { useQuery } from "@tanstack/react-query";
import { Suspense, lazy } from "react";
import { useSearchParams } from "react-router-dom";
import { useT } from "../../i18n";
import { api } from "../../lib/api";
import { COMPARE_DARK } from "../../lib/compareCharts";
import { Section, Select } from "../ui/primitives";
import type { Ctx } from "./CompareSections";

const Duel3D = lazy(() => import("./Duel3D").then((m) => ({ default: m.Duel3D })));     // three.js, only if it is seen

/** Two of the compared runs on the same images (docs/diseno_frente.md). */
export function DuelSection({ c: { view, runNames }, ids }: { c: Ctx; ids: string[] }) {
  const t = useT();
  const [params, setParams] = useSearchParams();
  // A link may name a run that is no longer compared: then it is as if it named none.
  const asked = (key: string) => ids.find((id) => id === params.get(key)) ?? null;
  const [first, other] = [asked("first"), asked("second")];
  const second = other === first ? null : other;
  const selection = ids.join();
  const q = useQuery({
    queryKey: ["duel", selection, first, second], queryFn: () => api.duel(ids, first, second),
    placeholderData: (before, query) => (query?.queryKey[1] === selection ? before : undefined),    // another pair of the same runs
  });
  const nameOf = (id: string) => runNames[view.runs.findIndex((r) => r.id === id)] ?? id;
  const at = (id: string) => view.series.findIndex((s) => s.run_ids.includes(id));
  // What is above may still be of the runs that were compared before.
  const data = q.data?.runs!.every((r) => at(r.id) >= 0) ? q.data : undefined;
  const sides = data?.available ? data.sides! : null;
  // Two runs of one series have its colour above: here the second one takes a colour that no series has.
  const colours = sides && sides.map((s, i) => COMPARE_DARK[(i && at(s.id) === at(sides[0]!.id) ? view.series.length : at(s.id)) % COMPARE_DARK.length]!);

  if (data && !sides && !data.runs!.length) return null;      // none of them was monitored
  const here = data?.runs!.map((r) => r.id) ?? [];
  const a = sides?.[0]!.id ?? first ?? here.find((id) => id !== second);
  const pair = [a, sides?.[1]!.id ?? second ?? here.find((id) => id !== a)] as [string, string];
  const choose = (key: "first" | "second", id: string) =>
    setParams((prev) => {
      const next = new URLSearchParams(prev);
      const [one, two] = pair;
      // The one chosen on the other side: they change places.
      next.set("first", key === "first" ? id : id === one ? two : one);
      next.set("second", key === "second" ? id : id === two ? one : two);
      next.delete("only");
      return next;
    }, { replace: true });

  return (
    <Section
      title={t("duel.title")} description={t("duel.desc")}
      actions={here.length > 2 && (
        <div className="flex flex-wrap items-center gap-2 text-ui text-ink-2">
          {(["first", "second"] as const).map((key, i) => (
            <Select key={key} aria-label={t(i ? "duel.second" : "duel.first")} value={pair[i]} onChange={(e) => choose(key, e.target.value)} className="max-w-72">
              {data!.runs!.map((r) => <option key={r.id} value={r.id}>{nameOf(r.id)}</option>)}
            </Select>
          ))}
        </div>
      )}
    >
      {!data && !q.error && <p className="m-0 text-ui text-ink-2">{t("duel.loading")}</p>}
      {!data && q.error && <p className="m-0 text-ui">{t("duel.error", { message: q.error.message })}</p>}
      {data && !sides && <p className="m-0 text-ui text-ink-2">{data.reason}</p>}
      {sides && (
        <Suspense fallback={<p className="m-0 text-ui text-ink-2">{t("duel.loading")}</p>}>
          <Duel3D data={data!} names={sides.map((s) => nameOf(s.id))} colours={colours!} />
        </Suspense>
      )}
    </Section>
  );
}
