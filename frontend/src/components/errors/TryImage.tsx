import { useMutation, useQuery } from "@tanstack/react-query";
import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import { useT } from "../../i18n";
import { api, type Classification } from "../../lib/api";
import { fmtBytes } from "../../lib/explore";
import { useCanWrite } from "../explore/DownloadAction";
import { queryStatus } from "../inside/common";
import { Button, Section, Select } from "../ui/primitives";
import { OcclusionLayer, OcclusionText, OcclusionVerdict } from "./Occlusion";

/** By extension: a browser may give no type to a TIFF. */
const TYPES: Record<string, string> = { png: "image/png", jpg: "image/jpeg", jpeg: "image/jpeg", tif: "image/tiff", tiff: "image/tiff", bmp: "image/bmp" };
const SHOWN = 10;

/** One loose image classified by the checkpoint of the run. */
export function TryImage({ runId }: { runId: string }) {
  const t = useT();
  const inputId = useId();
  const write = useCanWrite();
  const info = useQuery({ queryKey: ["classify", runId], queryFn: () => api.classifyInfo(runId) });
  const [file, setFile] = useState<File | null>(null);
  const [refused, setRefused] = useState("");
  const run = useMutation({ mutationFn: (f: { file: File; type: string }) => api.classify(runId, f.file, f.type) });
  const explain = useMutation({ mutationFn: (f: { file: File; type: string }) => api.classify(runId, f.file, f.type, true) });
  const [shown, setShown] = useState("");
  const outcome = useRef<HTMLDivElement>(null);
  const explanation = explain.data?.explanation;
  const map = explanation?.maps.find((m) => m.name === (shown || explanation.target));
  const data = info.data;
  const blocked = data?.reason || (write.why && t(write.why === "readOnly" ? "try.readOnly" : "try.locked"));

  const choose = (chosen: File | null) => {
    run.reset();
    explain.reset();
    setShown("");
    setFile(null);
    setRefused("");
    if (!chosen) return;
    const type = TYPES[chosen.name.split(".").pop()!.toLowerCase()] ?? (Object.values(TYPES).includes(chosen.type) ? chosen.type : "");
    if (!type) return setRefused(t("try.badType"));
    if (chosen.size > data!.max_bytes) return setRefused(t("try.tooBig", { size: fmtBytes(data!.max_bytes) }));
    setFile(chosen);
    run.mutate({ file: chosen, type });
  };

  return (
    <Section id="try-image" title={t("try.title")} description={t("try.desc")}>
      {queryStatus(info, t("try.title"))}
      {data && (
        <div className="flex flex-col gap-3 text-ui">
          {data.expects && (
            <p id={`${inputId}-expects`} className="m-0 max-w-[85ch]">
              <span className="text-ink-2">{t("try.expects")}</span> {data.expects}
            </p>
          )}
          <label htmlFor={inputId} className="flex flex-col gap-1.5">
            <span className="text-ink-2">{t("try.choose", { size: fmtBytes(data.max_bytes) })}</span>
            <input
              id={inputId}
              type="file"
              aria-describedby={data.expects ? `${inputId}-expects` : undefined}
              accept={Object.values(TYPES).join(",")}
              disabled={!write.can || !!data.reason || run.isPending || explain.isPending}
              onChange={(e) => {
                choose(e.target.files?.[0] ?? null);
                e.target.value = ""; // the same file can be tried again
              }}
              className="max-w-full file:mr-3 file:h-8 file:cursor-pointer file:rounded-button file:border file:border-rule file:bg-page file:px-3.5 file:text-ui file:text-ink disabled:opacity-50"
            />
          </label>
          {data.weights && <p className="m-0 text-ink-2">{t("try.weights", { file: data.weights })}</p>}
          {blocked && <p className="m-0 text-ink-2">{blocked}</p>}
          {refused && <p role="alert" className="m-0 text-critical">{refused}</p>}
          {!data.reason && (
            <p className="m-0 text-ink-2">
              {t("try.caveat")}
              {data.medical && ` ${t("try.medical")}`}
            </p>
          )}
          {file && (
            <div className="flex flex-wrap items-start gap-6">
              <Preview key={`${file.name}-${file.lastModified}`} file={file}>{explanation && map && <OcclusionLayer explanation={explanation} map={map} />}</Preview>
              <div className="flex min-w-[min(100%,20rem)] flex-1 flex-col gap-3">
                {run.isPending && <p role="status" className="m-0 text-ink-2">{t("try.running")}</p>}
                {run.error && <p role="alert" className="m-0 text-critical [overflow-wrap:anywhere]">{run.error.message}</p>}
                {run.data && <Answer answer={run.data} />}
                {run.data && !explain.data && (
                  <div className="flex flex-col items-start gap-1.5">
                    {/* The button goes away with the answer: the focus moves to it. */}
                    <Button disabled={explain.isPending} onClick={() => explain.mutate(run.variables!, { onSuccess: () => outcome.current?.focus() })}>
                      {t("occ.button")}
                    </Button>
                    {!explain.isPending && <p className="m-0 max-w-[70ch] text-ink-2">{t("occ.what")}</p>}
                    {explain.error && <p role="alert" className="m-0 text-critical [overflow-wrap:anywhere]">{explain.error.message}</p>}
                  </div>
                )}
                {/* Always there, so that a screen reader tells what appears in it. */}
                {run.data && (
                  <div ref={outcome} role="status" tabIndex={-1} className="flex flex-col gap-1.5 outline-none">
                    {explain.isPending && <p className="m-0 max-w-[70ch] text-ink-2">{t("occ.running")}</p>}
                    {explanation?.reason && <p className="m-0 max-w-[70ch] text-ink-2">{explanation.reason}</p>}
                    {explanation && !explanation.reason && <OcclusionVerdict explanation={explanation} />}
                  </div>
                )}
                {explanation && map && (
                  <div className="flex flex-col items-start gap-2">
                    <label className="flex flex-wrap items-center gap-2">
                      <span className="text-ink-2">{t("occ.class")}</span>
                      <Select value={map.name} onChange={(e) => setShown(e.target.value)}>
                        {explanation.maps.map((m) => (
                          <option key={m.name}>{m.name}</option>
                        ))}
                      </Select>
                    </label>
                    <OcclusionText explanation={explanation} map={map} />
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      )}
    </Section>
  );
}

function Preview({ file, children }: { file: File; children?: ReactNode }) {
  const t = useT();
  const image = useRef<HTMLImageElement>(null);
  const [broken, setBroken] = useState(false);
  const [ratio, setRatio] = useState(1);
  // A local object URL (the CSP allows blob: for this), released with the file.
  useEffect(() => {
    const url = URL.createObjectURL(file);
    if (image.current) image.current.src = url;
    return () => URL.revokeObjectURL(url);
  }, [file]);
  return (
    <figure className="m-0 flex w-80 max-w-full flex-col gap-1.5">
      {broken && <p className="m-0 text-ink-2">{t("try.noPreview")}</p>}
      {/* The box has the shape of the image, so that a layer over it falls on the same parts. A format
          that the browser does not show (TIFF) leaves the layer over an empty box. */}
      {(!broken || children) && (
        <div className="relative max-w-full self-center bg-surface-2" style={{ aspectRatio: ratio, width: `${20 * Math.min(1, ratio)}rem` }}>
          <img
            ref={image}
            alt={t("try.alt")}
            hidden={broken}
            onError={() => setBroken(true)}
            onLoad={(e) => e.currentTarget.naturalHeight && setRatio(e.currentTarget.naturalWidth / e.currentTarget.naturalHeight)}
            className="block size-full [image-rendering:pixelated]"
          />
          {children}
        </div>
      )}
      <figcaption className="text-xs text-ink-2 [overflow-wrap:anywhere]">{file.name}</figcaption>
    </figure>
  );
}

function Answer({ answer }: { answer: Classification }) {
  const t = useT();
  const many = answer.classes.length > SHOWN;
  // Few classes keep the order of the dataset (grades are ordered); many, the most probable ones.
  const shown = many ? [...answer.classes].sort((a, b) => b.probability - a.probability).slice(0, SHOWN) : answer.classes;
  return (
    <>
      <div className="flex flex-col gap-0.5">
        <span className="text-ink-2">{t("try.predicted")}</span>
        <strong className="display text-[1.3125rem] leading-7 [overflow-wrap:anywhere]">{answer.predicted.join(", ") || t("try.none")}</strong>
        {answer.expected_grade != null && <span className="tnum text-ink-2">{t("try.grade", { grade: answer.expected_grade.toFixed(2) })}</span>}
        {answer.threshold != null && (
          <span className="tnum text-ink-2">{t(answer.threshold_stored ? "try.threshold" : "try.thresholdDefault", { value: answer.threshold.toFixed(2) })}</span>
        )}
      </div>
      {many && <p className="m-0 text-ink-2">{t("try.top", { n: SHOWN, total: answer.classes.length })}</p>}
      <ul aria-label={t("try.probabilities")} className="m-0 flex max-w-2xl list-none flex-col gap-2 p-0">
        {shown.map((c) => (
          <li key={c.name} className="flex flex-col gap-1">
            <span className="flex justify-between gap-4">
              <span className={answer.predicted.includes(c.name) ? "font-medium" : undefined}>{c.name}</span>
              <span className="tnum">{(c.probability * 100).toFixed(1)} %</span>
            </span>
            <span aria-hidden className="h-1.5 rounded-full bg-surface-2">
              <span className="block h-full rounded-full bg-[var(--series-1)]" style={{ width: `${c.probability * 100}%` }} />
            </span>
          </li>
        ))}
      </ul>
    </>
  );
}
