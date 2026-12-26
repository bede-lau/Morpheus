import { Check } from 'lucide-react';
import { ReuiSelect } from './reui-dropdown';
import { Fold, Notice } from './ui/kit';
import { centimetres, estimatedWords, fixPlace, type RoomCheck, type RoomObject, type RoomProblem, type RoomRecord } from './rooms';
import type { Vec3 } from './types';

const grips: [string, string, Vec3][] = [['slippery', 'Slippery, like glass', [.3, .005, .0001]], ['normal', 'Normal, like wood', [.6, .005, .0001]], ['grippy', 'Grippy, like rubber', [1, .005, .0001]]];
const shapes = [['box', 'Box'], ['cylinder', 'Cylinder'], ['ellipsoid', 'Rounded']] as const;

/** What has to be right before a robot may learn in a room, with the way to fix each. */
export function RoomProblems({ problems, id, here, busy, onRest }: { problems: RoomProblem[]; id: string; here?: 'objects'; busy?: boolean; onRest?: (object: string) => void }) {
  return <Notice tone="bad"><strong>{problems.length === 1 ? 'One thing to fix before a robot can learn here' : `${problems.length} things to fix before a robot can learn here`}</strong>
    <ul className="room-problems">{problems.map((p, i) => { const place = fixPlace(p, id);
      return <li key={i}>{p.message} {p.fix}{p.action === 'rest' && p.object && onRest ? <> <button type="button" className="link" disabled={busy} onClick={() => onRest(p.object!)}>Set it down</button></>
        : !(here === 'objects' && place.href.includes('view=objects')) && <> <a href={place.href}>{place.label}</a></>}</li>; })}</ul></Notice>;
}

/** The objects of a room with their weight, grip and solid shape. Guesses say so until somebody types a value, and even confirmed guesses keep the mark. */
export function RoomReview({ room, objects, added, check, edited, busy, onChange, onRest }: { room: RoomRecord; objects: RoomObject[]; added: { id: string; assetId: string }[]; check: RoomCheck | null;
  edited: boolean; busy: boolean; onChange: (objects: RoomObject[]) => void; onRest: (id: string) => void }) {
  const set = (id: string, change: Partial<RoomObject>, known?: string) => onChange(objects.map(o => o.id === id
    ? { ...o, ...change, estimates: known ? o.estimates.filter(e => e !== known) : o.estimates } : o));
  const open = objects.filter(o => !o.reviewed);
  return <div className="stack">
    {check && (check.ready ? <Notice tone="ok">This room is ready. Sizes, contact and stability were checked in simulation.</Notice>
      : objects.length > 0 && <RoomProblems problems={check.problems} id={room.id} here="objects" busy={busy} onRest={onRest}/>)}
    {added.length > 0 && <Notice>{added.length === 1 ? 'One new object' : `${added.length} new objects`}. Save to see the estimated weight and grip.</Notice>}
    {edited && !added.length && <Notice>You have changes that are not saved yet.</Notice>}
    {objects.map(o => { const guesses = estimatedWords(o), grip = grips.find(g => g[2][0] === o.friction[0]);
      return <Fold key={o.id} title={o.label[0].toUpperCase() + o.label.slice(1)} value={<>{o.reviewed ? <Check size={13} aria-label="Checked"/> : 'To check · '}{centimetres(o.dimensions)}</>}>
        {guesses.length > 0 && <p className="hint"><span className="badge" data-tone="warn">Estimate</span> {guesses.join(', ')}</p>}
        <div className="pair"><label className="field">Weight (grams)<input type="number" min="1" max="200000" step="10" disabled={busy} value={Math.round(o.massKg * 1000)}
          onChange={e => { const g = Number(e.target.value); if (g >= 1 && g <= 200000) set(o.id, { massKg: g / 1000 }, 'massKg'); }}/></label>
          <div className="field"><label htmlFor={'grip-' + o.id}>Grip</label><ReuiSelect id={'grip-' + o.id} disabled={busy} value={grip?.[0] ?? 'custom'} onChange={e => { const next = grips.find(g => g[0] === e.target.value); if (next) set(o.id, { friction: next[2] }); }}>
            {grips.map(([id, name]) => <option key={id} value={id}>{name}</option>)}{!grip && <option value="custom">{`Set to ${o.friction[0]}`}</option>}</ReuiSelect></div></div>
        <div className="field"><label htmlFor={'shape-' + o.id}>Solid shape for contact</label><ReuiSelect id={'shape-' + o.id} disabled={busy} value={o.shape ?? ''} onChange={e => { const next = shapes.find(s => s[0] === e.target.value); if (next) set(o.id, { shape: next[0] }, 'shape'); }}>
          {!o.shape && <option value="">Choose…</option>}{shapes.map(([id, name]) => <option key={id} value={id}>{name}</option>)}</ReuiSelect></div>
        <label className="check"><input type="checkbox" disabled={busy} checked={o.reviewed} onChange={e => set(o.id, { reviewed: e.target.checked })}/><span>These look right to me</span></label>
        <button type="button" className="link" disabled={busy} onClick={() => onChange(objects.filter(x => x.id !== o.id))}>Take it out of the room</button>
      </Fold>; })}
    {open.length > 1 && <button type="button" disabled={busy} onClick={() => onChange(objects.map(o => ({ ...o, reviewed: true })))}><Check size={16}/>All {objects.length} look right to me</button>}
    {check?.warnings.length ? <Fold title="Good to know" value={String(check.warnings.length)}><ul className="room-problems">{check.warnings.map(w => <li key={w}>{w}</li>)}</ul></Fold> : null}
  </div>;
}
