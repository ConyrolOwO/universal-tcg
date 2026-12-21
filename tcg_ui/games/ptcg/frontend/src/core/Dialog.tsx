import { useEffect, useRef, type ReactNode } from "react";
import { X } from "lucide-react";

export function Dialog({ title, children, close }: { title: string; children: ReactNode; close: () => void }) {
  const modal = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const element = modal.current!;
    element.showModal();
    return () => element.close();
  }, []);
  return <dialog ref={modal} onCancel={close} aria-label={title}>
    <header><h2>{title}</h2><button type="button" className="icon" aria-label="关闭" onClick={close}><X /></button></header>
    {children}
  </dialog>;
}
