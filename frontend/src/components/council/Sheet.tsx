import { useEffect, useRef, type ReactNode } from "react";

export function Sheet({ title, onDismiss, children }: {
  title: string; onDismiss: () => void; children: ReactNode;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const element = dialog.current;
    element?.showModal?.();
    return () => element?.close?.();
  }, []);

  return (
    <dialog ref={dialog} className="council-sheet" aria-label={title} onCancel={onDismiss}
      onClick={(event) => { if (event.target === dialog.current) onDismiss(); }}>
      <div>
        <header>
          <h2>{title}</h2>
          <button type="button" onClick={onDismiss} aria-label="閉じる">×</button>
        </header>
        <div className="sheet-content">{children}</div>
      </div>
    </dialog>
  );
}
