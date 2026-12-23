import { useEffect, useId, useRef, type ReactNode } from "react";

/** A question that has to be answered before going on. The native ``<dialog>`` keeps the focus inside
 * and gives it back; Escape is the same as ``onCancel``. */
export function Dialog({ title, children, actions, onCancel }: { title: string; children?: ReactNode; actions: ReactNode; onCancel: () => void }) {
  const box = useRef<HTMLDialogElement>(null);
  const id = useId();
  useEffect(() => {
    const el = box.current;
    el?.showModal();
    return () => el?.close();
  }, []);
  return (
    <dialog
      ref={box}
      aria-labelledby={id}
      className="palette-pop m-auto w-[min(30rem,calc(100vw-1.5rem))] rounded-surface bg-page p-5 text-ink shadow-pop backdrop:bg-ink/40"
      onCancel={(e) => {
        e.preventDefault();
        onCancel();
      }}
      // Chrome closes it at the third Escape whatever onCancel decided: ask again, and if the answer is
      // still no, it comes back.
      onClose={() => {
        if (box.current?.open !== false) return;
        onCancel();
        requestAnimationFrame(() => box.current?.isConnected && !box.current.open && box.current.showModal());
      }}
    >
      <h2 id={id} className="m-0 text-base font-medium">{title}</h2>
      {children && <div className="mt-2 text-ui text-ink-2">{children}</div>}
      <div className="mt-5 flex flex-wrap gap-2">{actions}</div>
    </dialog>
  );
}
