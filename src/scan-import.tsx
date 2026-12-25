import { useEffect, useRef, useState } from 'react';
import { Upload, X } from 'lucide-react';
import { ReuiSelect } from './reui-dropdown';
import type { ScanReply, ScanRequest, ScanSource } from './scan-source';
import './scan-import.css';

type Props = { disabled: boolean; onReady: (raw: object, source: ScanSource) => void };
type Result = Extract<ScanReply, { result: unknown }>['result'];
type Pin = { name: string; xy: number[] | null };
const axes = ['auto', 'x', '-x', 'y', '-y', 'z', '-z'] as const;
const steps: Record<string, number[]> = { ArrowUp: [0, .1], ArrowDown: [0, -.1], ArrowRight: [.1, 0], ArrowLeft: [-.1, 0] };

export function ScanImport({ disabled, onReady }: Props) {
  const input = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File>();
  const [revision, setRevision] = useState(0);
  return <section className="scan-import stack" aria-label="Import a scan">
    <input id="scan-file" type="file" accept=".ply,.spz,.splat,.ksplat" disabled={disabled} ref={input}
      aria-label="Choose a Gaussian splat" onChange={e => {
        const next = e.currentTarget.files?.[0];
        e.currentTarget.value = '';
        if (next) { setFile(next); setRevision(n => n + 1); }
      }}/>
    <div className="scan-row row">
      <button type="button" className={file ? '' : 'primary wide'} disabled={disabled} onClick={() => input.current?.click()}>
        <Upload size={15}/>{file ? 'Replace scan' : 'Import Gaussian splat'}
      </button>
      {file && <><span className="grow scan-name" title={file.name}>{file.name}</span>
        <button type="button" disabled={disabled} className="icon" aria-label="Close scan setup" onClick={() => setFile(undefined)}><X size={16}/></button></>}
    </div>
    {!file ? <p className="hint">PLY, SPZ, SPLAT or KSPLAT · Up to 128 MiB · Stays on this device</p> :
      <Review key={revision} file={file} disabled={disabled} onReady={onReady}/>}
  </section>;
}

function Review({ file, disabled, onReady }: Props & { file: File }) {
  const worker = useRef<Worker | null>(null);
  const ticket = useRef(0);
  const [up, setUp] = useState<ScanRequest['up']>('auto');
  const [scale, setScale] = useState('1');
  const [result, setResult] = useState<Result>();
  const [error, setError] = useState('');
  const [failed, setFailed] = useState(false);
  const [confirmed, setConfirmed] = useState(false);
  const [collapsed, setCollapsed] = useState(false);

  useEffect(() => () => { worker.current?.terminate(); worker.current = null; }, []);
  useEffect(() => {
    const id = ++ticket.current;
    setConfirmed(false);
    setResult(undefined);
    if (!(Number(scale) > 0 && Number.isFinite(Number(scale)))) {
      setError('Enter a positive number of metres per scan unit.');
      return;
    }
    setError('');
    const fail = (message: string) => {
      worker.current?.terminate();
      worker.current = null;
      setFailed(true);
      setError(message);
    };
    const timer = window.setTimeout(() => fail('The scan took too long. Try a smaller export.'), 60_000);
    const start = window.setTimeout(() => {
      const initial = !worker.current;
      try {
        const w = worker.current ??= new Worker(new URL('./scan-source.ts', import.meta.url), { type: 'module' });
        w.onmessage = ({ data }: MessageEvent<ScanReply>) => {
          if (data.id !== id || ticket.current !== id) return;
          clearTimeout(timer);
          if ('result' in data) setResult(data.result);
          else if (data.retryable) setError(data.error);
          else fail(data.error);
        };
        w.onerror = () => { clearTimeout(timer); fail('Cannot read this scan. Try a fresh export.'); };
        w.postMessage({ id, file: initial ? file : undefined, up, scale: Number(scale) } satisfies ScanRequest);
      } catch {
        clearTimeout(timer);
        fail('The scan reader could not start. Reload and try again.');
      }
    }, worker.current ? 250 : 0);
    return () => { clearTimeout(timer); clearTimeout(start); };
  }, [file, up, scale]);

  return <>
    {collapsed && <button type="button" className="link scan-adjust" disabled={disabled}
      onClick={() => { setConfirmed(false); setCollapsed(false); }}>Adjust scale or endpoints</button>}
    <div className="stack" hidden={collapsed}>
    {!failed && <div className="scan-settings pair">
      <div className="field"><label htmlFor="scan-up">Up axis</label>
      <ReuiSelect id="scan-up" disabled={disabled} value={up}
        onChange={e => setUp(e.target.value as ScanRequest['up'])}>
        {axes.map(a => <option value={a} key={a}>{a === 'auto' ? 'Auto' + (result ? ' · ' + result.up.toUpperCase() : '') : a.toUpperCase()}</option>)}
      </ReuiSelect></div>
      <label className="field">Metres per unit<input id="scan-scale" type="number" min="0" step="any" disabled={disabled}
        value={scale} onChange={e => setScale(e.target.value)}/></label>
    </div>}
    {error ? <p role="alert">{error}</p> : !result ? <p role="status">Reading the scan and mapping the floor…</p> :
      <FloorPlan result={result} disabled={disabled} confirmed={confirmed} setConfirmed={setConfirmed}
        submit={raw => { setCollapsed(true); onReady(raw, { file, matrix: result.matrix }); }}/>}
    </div>
  </>;
}

function FloorPlan({ result, disabled, confirmed, setConfirmed, submit }: {
  result: Result; disabled: boolean; confirmed: boolean; setConfirmed: (value: boolean) => void; submit: (raw: object) => void;
}) {
  const { manifest: room } = result;
  const [x, y, xmax, ymax] = room.bounds;
  const width = xmax - x, height = ymax - y, radius = Math.max(width, height) / 45;
  const defaults = [{ name: 'start', xy: room.start }, { name: 'goal', xy: room.stops.goal }];
  const [editing, setEditing] = useState(1);
  const [pins, setPins] = useState<Pin[]>(defaults);
  const [warning, setWarning] = useState('');
  const selected = pins[editing];
  const label = selected.name || 'new stop';
  const invalid = pins.slice(2).find(pin =>
    !/^[a-z][a-z0-9-]{0,31}$/.test(pin.name) || /^(wait|push)/.test(pin.name) ||
    ['home', 'then', 'and', 'constructor'].includes(pin.name) ||
    pins.some(other => other !== pin && other.name === pin.name));
  const pending = pins.some(pin => !pin.xy);
  const incomplete = disabled || !!invalid || !!warning || pending;
  const [sx, sy] = pins[0].xy!, [gx, gy] = pins[1].xy!;
  const distance = Math.hypot(sx - gx, sy - gy);
  function update(next: Pin[], index: number) {
    setConfirmed(false);
    setWarning('');
    setPins(next);
    setEditing(index);
  }
  function add() {
    let n = 1;
    while (pins.some(p => p.name === 'stop-' + n)) n++;
    update([...pins, { name: 'stop-' + n, xy: null }], pins.length);
  }
  function place(a: number, b: number) {
    if (disabled) return;
    setConfirmed(false);
    // Allow gait drift. The training service checks the entire path.
    const clearance = .51;
    if (!(a > x + clearance && a < xmax - clearance && b > y + clearance && b < ymax - clearance) ||
        [...room.obstacles, ...room.unknown].some(([l, d, r, t]) =>
          Math.hypot(Math.max(0, l - a, a - r), Math.max(0, d - b, b - t)) <= clearance)) {
      setWarning('Leave at least 51 cm around the robot, clear of walls, obstacles and unknown areas.');
      return;
    }
    if (pins.some(({ xy }, i) => i !== editing && xy && Math.hypot(a - xy[0], b - xy[1]) < .3)) {
      setWarning('Keep the start and each stop at least 30 cm apart.');
      return;
    }
    update(pins.map((pin, i) => i === editing ? { ...pin, xy: [a, b] } : pin), editing);
  }
  return <>
    <p className="hint">{width.toFixed(2)} × {height.toFixed(2)} m · {result.up.toUpperCase()} up · {Math.round(result.coverage * 100)}% mapped</p>
    <p className="hint" aria-live="polite">Start to goal is <strong>{distance.toFixed(2)} m</strong> in a straight line.
      {' '}Check against a known distance and adjust metres per unit if needed.</p>
    <svg id="scan-preview" tabIndex={disabled ? -1 : 0} aria-label={'Top view. Click or use arrow keys to place ' + label + '.'}
      viewBox={[x, -ymax, width, height].join(' ')} onClick={e => {
        const transform = e.currentTarget.getScreenCTM();
        if (!transform) return;
        const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(transform.inverse());
        place(p.x, -p.y);
      }} onKeyDown={e => {
        if (!Object.hasOwn(steps, e.key)) return;
        e.preventDefault();
        const [dx, dy] = steps[e.key];
        const [a, b] = selected.xy ?? pins[1].xy!;
        const step = selected.xy ? 1 : 4;
        place(a + dx * step, b + dy * step);
      }}>
      <rect x={x} y={-ymax} width={width} height={height} fill="#fff"/>
      {[room.unknown, room.obstacles].map((rects, i) => <g key={i} fill={i ? '#5f575d' : '#f5c778'}>
        {rects.map(([a,b,c,d], j) => <rect key={j} x={a} y={-d} width={c-a} height={d-b}/>)}
      </g>)}
      {pins.map(({ name, xy }, i) => xy && <g key={i} transform={`translate(${xy[0]} ${-xy[1]})`}>
        <title>{name}</title>
        <circle r={radius * (i > 1 ? 1.4 : 1)} fill={i === 0 ? '#e0603f' : i === 1 ? 'white' : 'var(--tape)'}
          stroke={i === 1 ? 'var(--tape)' : 'white'} strokeWidth={radius * (i === 1 ? .48 : .2)}/>
        {i > 1 && <text y={radius * .63} fontSize={radius * 1.85} textAnchor="middle" fill="white">{i - 1}</text>}
      </g>)}
    </svg>
    <div className="scan-legend"><span>Obstacle</span><span>Unknown</span><span>Clear floor</span></div>
    <div className="scan-positions chips">
      {pins.map(({ name }, i) => <button id={'scan-' + (i < 2 ? name : 'stop-' + (i - 1))} type="button" key={i}
        disabled={disabled || (pending && i !== editing)} aria-pressed={editing === i} onClick={() => { setEditing(i); setWarning(''); }}>
        {i === 0 ? 'Start' : i === 1 ? 'Goal' : (i - 1) + ' · ' + (name || 'New stop')}
      </button>)}
      {pins.length < 8 && <button id="scan-add" type="button" disabled={disabled || pending || !!invalid} onClick={add}>+ Add stop</button>}
    </div>
    {editing > 1 && <div className="scan-row scan-edit row">
      <input id="scan-stop-name" className="grow" aria-label="Stop name" maxLength={32} value={selected.name} disabled={disabled}
        onChange={e => {
          const name = e.target.value.toLowerCase().replace(/\s+/g, '-');
          update(pins.map((pin, i) => i === editing ? { ...pin, name } : pin), editing);
        }}/>
      <button id="scan-remove" type="button" disabled={disabled}
        onClick={() => update(pins.filter((_, i) => i !== editing), 1)}>Remove</button>
    </div>}
    <p className="hint">Click the map or use arrow keys to {pending ? 'place' : 'move'} {label}.</p>
    {invalid && <p role="alert">Choose a unique stop name such as “desk” or “plant-2”.</p>}
    {warning && <p role="alert">{warning}</p>}
    {(warning || pins[0].xy !== room.start || pins[1].xy !== room.stops.goal) &&
      <button type="button" disabled={disabled} className="link scan-adjust" onClick={() => update(defaults, 1)}>
        {pins.length > 2 ? 'Reset points and remove added stops' : 'Restore suggested points'}
      </button>}
    {pins.length > 2 && <p className="hint">Changing the up axis or scale resets all stops.</p>}
    <label className="scan-check check"><input id="scan-confirm" type="checkbox" checked={confirmed} disabled={incomplete}
      onChange={e => setConfirmed(e.target.checked)}/>I checked the room dimensions and up axis against the real room.</label>
    <button type="button" className="primary wide" id="scan-use" disabled={incomplete || !confirmed}
      onClick={() => submit({ ...room, start: pins[0].xy, stops: Object.fromEntries(pins.slice(1).map(p => [p.name, p.xy])), scaleConfirmed: true })}>
      Use this room
    </button>
  </>;
}
