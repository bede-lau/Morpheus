import { useState } from 'react';
import { Check, Ruler, X } from 'lucide-react';
import { Notice } from './ui/kit';
import { allowedCheck, allowedFit, offBy, type Distance } from './rooms';
import type { Vec3 } from './types';

const slots = [
  { title: 'First length', hint: 'Something long you can measure with a tape, such as a counter.' },
  { title: 'Second length', hint: 'Something in another direction. A height, such as a door, works best.' },
  { title: 'Check length', hint: 'Not used for the scale. It only tests whether the first two were right.' },
];
/** Two lengths set the scale and a third one tests it. Each is two clicks in the scan and the real length. */
export function MeasureSteps({ references, check, scale, points, measuring, onMeasure, onChange }: {
  references: Distance[]; check: Distance | null; scale: number; points: [Vec3, Vec3] | null; measuring: boolean;
  onMeasure: (on: boolean) => void; onChange: (references: Distance[], check: Distance | null) => void }) {
  const [name, setName] = useState(''), [metres, setMetres] = useState('');
  const next = Math.min(references.length, 2), done = references.length >= 2 && !!check;
  const value = Number(metres), long = value >= .2 && value <= 100;
  const rows = [references[0], references[1], check ?? undefined];
  function use() {
    if (!points || !long) return;
    const distance: Distance = { name: name.trim() || slots[next].title, a: points[0], b: points[1], metres: value, sigmaM: .005 };
    setName(''); setMetres('');
    if (next < 2) onChange([...references, distance], check); else onChange(references, distance);
  }
  function remove(i: number) { if (i === 2) onChange(references, null); else onChange(references.filter((_, j) => j !== i), null); }
  const off = (d: Distance, i: number) => Math.abs(offBy(d, scale)) > (i === 2 ? allowedCheck : allowedFit)(d.metres);
  const wrong = rows.findIndex((d, i) => !!d && references.length >= 2 && off(d, i));
  return <div className="stack">
    <ol className="measure-steps">{slots.map((slot, i) => { const d = rows[i]; const bad = !!d && references.length >= 2 && off(d, i);
      return <li key={slot.title} aria-current={!d && i === next ? 'step' : undefined} data-tone={d ? bad ? 'bad' : 'ok' : undefined}>
        <div className="between"><strong>{d ? d.name : slot.title}</strong>{d && <button type="button" className="icon plain" aria-label={`Remove ${d.name}`} title="Remove" onClick={() => remove(i)}><X size={16}/></button>}</div>
        {d ? <span>{bad ? null : <Check size={14} aria-hidden="true"/>}{d.metres.toFixed(3)} m{i === 2 ? ' · check' : ''}{references.length >= 2 && ` · ${bad ? 'off by' : 'within'} ${Math.max(1, Math.round(Math.abs(offBy(d, scale)) * 1000))} mm`}</span>
          : i === next && <span>{slot.hint}</span>}
        {!d && i === next && (measuring ? <div className="stack measure-form">
          <p role="status">{points ? 'Now type its real length.' : 'Zoom in, then click just inside its two ends.'}</p>
          {points && <div className="pair"><label className="field">What is it?<input value={name} maxLength={60} placeholder={i === 1 ? 'Door height' : 'Counter length'} onChange={e => setName(e.target.value)}/></label>
            <label className="field">Real length (m)<input type="number" inputMode="decimal" min=".2" max="100" step=".001" value={metres} onChange={e => setMetres(e.target.value)} onKeyDown={e => { if (e.key === 'Enter') use(); }}/></label></div>}
          {points && metres !== '' && !long && <small>Use a length between 0.2 and 100 m.</small>}
          <div className="row">{points && <button type="button" className="primary" disabled={!long} onClick={use}>Use this length</button>}<button type="button" onClick={() => onMeasure(false)}>Cancel</button></div>
        </div> : <button type="button" className={done ? '' : 'primary'} onClick={() => onMeasure(true)}><Ruler size={16}/>Measure {i === 2 ? 'a check length' : 'this length'}</button>)}
      </li>; })}</ol>
    {wrong >= 0 ? <Notice tone="bad">{wrong === 2 ? 'The check length does not fit the other two.' : 'These two lengths do not agree.'} Check them with a tape, remove the wrong one and measure it again.</Notice>
      : done ? <Notice tone="ok">The scale is measured, and the check agrees.</Notice>
      : <Notice tone="warn">{references.length ? 'Not checked yet. Teaching a robot needs all three.' : 'The scale is assumed. Teaching a robot needs a measured one.'}</Notice>}
  </div>;
}
