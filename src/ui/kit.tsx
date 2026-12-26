import { useEffect, useRef, type ReactNode } from 'react';
import { Check, Info, TriangleAlert, X } from 'lucide-react';

export type Tone = 'ok' | 'warn' | 'bad' | 'live';
export function Notice({ tone, children, role }: { tone?: Tone; children: ReactNode; role?: string }) {
  const Icon = tone === 'warn' || tone === 'bad' ? TriangleAlert : Info;
  return <div className="notice" data-tone={tone} role={role}><Icon size={16} aria-hidden="true"/><div>{children}</div></div>;
}
/** Expert settings. `value` shows what is set, so nothing is hidden while the section is closed. */
export function Fold({ title, value, open, children, className }: { title: string; value?: ReactNode; open?: boolean; children: ReactNode; className?: string }) {
  return <details className={'fold' + (className ? ' ' + className : '')} open={open}><summary>{title}{value && <small>{value}</small>}</summary><div className="stack">{children}</div></details>;
}
export function Facts({ rows, className, label }: { rows: [string, ReactNode][]; className?: string; label?: string }) {
  return <dl className={'facts' + (className ? ' ' + className : '')} aria-label={label}>{rows.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>;
}
export function Dialog({ title, wide, onClose, children }: { title: string; wide?: boolean; onClose: () => void; children: ReactNode }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => { const d = ref.current; d?.showModal(); return () => d?.close(); }, []);
  return <dialog ref={ref} className={'dialog' + (wide ? ' wide-dialog' : '')} aria-label={title} onCancel={onClose} onClick={e => { if (e.target === ref.current) onClose(); }}>
    <div className="dialog-head"><h2>{title}</h2><button className="icon plain" aria-label="Close dialog" onClick={onClose}><X size={19}/></button></div>{children}</dialog>;
}
export function Toast({ children, onClose }: { children: ReactNode; onClose: () => void }) {
  return <div className="toast" role="status">{children}<button className="icon" aria-label="Dismiss notification" onClick={onClose}><X size={16}/></button></div>;
}
/** Teaching needs the simulator on this computer. Say so, and how to start it. */
export function Offline({ command = 'python -m pipeline.training.server', onRetry }: { command?: string; onRetry?: () => void }) {
  return <div className="notice" data-tone="warn" role="alert"><TriangleAlert size={16} aria-hidden="true"/><div className="stack" style={{ gap: 8 }}>
    <span><strong>The simulator isn’t running.</strong> Teaching runs on your own computer. Start it from the project folder, then try again:</span>
    <code style={{ overflowWrap: 'anywhere' }}>{command}</code>
    {onRetry && <button type="button" onClick={onRetry} style={{ justifySelf: 'start' }}>Try again</button>}</div></div>;
}
/** Steps of one job, inside a page. Done steps keep their tick; any reachable step can be opened again. */
export function Stepper({ label, steps, current, onSelect }: { label: string; steps: { title: string; done?: boolean; disabled?: boolean }[]; current: number; onSelect: (i: number) => void }) {
  return <nav className="stepper" aria-label={label}>{steps.map((s, i) => <button key={s.title} type="button" disabled={s.disabled} aria-current={i === current ? 'step' : undefined} onClick={() => onSelect(i)}>
    <span className="stepper-mark" data-done={s.done || undefined}>{s.done ? <Check size={13} aria-label="Done"/> : i + 1}</span>{s.title}</button>)}</nav>;
}
