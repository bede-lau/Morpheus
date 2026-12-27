import { useEffect, useRef, useState } from 'react';
import { ArrowLeft, Eye, EyeOff, Pause, Play, RotateCcw } from 'lucide-react';
import { Brand } from './brand';
import { ReuiSelect } from './reui-dropdown';
import { createCamera, type CameraState } from './crossing-camera';
import type { KitchenMap } from './training-kitchen';
import './training.css';
import './crossing.css';

type Command = 'block' | 'clear' | 'cross' | 'reverse';
type Side = 'left' | 'right';
type Track = {
  id:number; x:number; y:number; vx:number; vy:number; r:number; h:number;
  missed:number; hits:number; kind:'person'|'unknown'; box?:[number,number,number,number];
};
type Step = {state: CameraState; ticket: string};
type Preview = Step & {id: string; map: KitchenMap};
type Decision = {
  mode: 'seeing' | 'walking' | 'yielding' | 'stopped' | 'arrived' | 'tracking' | 'detouring' | 'passing' | 'rejoining';
  reason: string; speed: number; turn: number; goal: number | null; obstacle: number | null;
  side?: Side | null; lateral?: number; forecast?: number | null; velocity?: number | null; uncertainty?: number | null;
  cartOffset?: number; crossing?: number; offset?: number; tracks?:Track[];
  semantic?:'siglip2'|'offline';
};
type Reply = Step & {decision: Decision; status: 'running' | 'passed' | 'failed'; contact: boolean};
type Status = Reply['status'] | 'loading' | 'idle' | 'paused' | 'error';
const labels = {seeing:'Checking view', walking:'Walking', yielding:'Yielding', stopped:'Holding still', arrived:'Arrived',
  tracking:'Tracking cart', detouring:'Detouring', passing:'Passing cart', rejoining:'Rejoining route'};
const crossingActions:Command[]=['cross','block','clear'];
const detourActions:Command[]=['cross','reverse','block','clear'];
const crossingCommands={cross:'Send cart across', block:'Block aisle', clear:'Clear aisle', reverse:'Reverse cart'};
const detourCommands={...crossingCommands,cross:'Resume rolling',clear:'Park cart'};
const crowdCommands={cross:'Cross again',reverse:'Reverse object',block:'Block aisle',clear:'Step aside'};
const pairCommands={...crowdCommands,reverse:'Reverse walker'};
const crowdLabels={...labels,tracking:'Tracking movement',passing:'Passing'};
const trackColor=(id:number)=>['#fbb173','#8ddaff','#fff088','#e4b5ff'][id%4];
const trackLabel=(track:Track)=>track.kind==='person'?'Person':'Unknown';
const forecastSeconds=.6;
const distance = (n?:number | null) => n == null ? '—' : n.toFixed(2)+' m';
const directed = (n:number | null | undefined, unit:string) => n == null ? '—' :
  Math.abs(n).toFixed(2)+' '+unit+(Math.abs(n)<.005?'':n>0?' left':' right');

async function request<T>(action:'start'|'frame', body:object, signal:AbortSignal):Promise<T> {
  const response = await fetch('/api/training/vision/crossing/'+action, {
    method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body),
    signal:AbortSignal.any([signal,AbortSignal.timeout(15000)]),
  });
  const result = await response.json().catch(()=>null);
  if (!response.ok || !result) throw Error(result?.error || 'Kitchen camera unavailable. Check the local vision service.');
  return result;
}

// Top-down trace reconstructed from measurements only. The renderer pose
// and actor transforms are deliberately unavailable to this component.
function RouteTrace({decision,trail}:{decision:Decision;trail:string[]}) {
  const robotVisible=decision.goal!=null && decision.offset!=null && trail.length>0;
  if(!robotVisible && !decision.tracks?.length)return null;
  const x=(left:number)=>60-left*82;
  const y=(range:number)=>16+range*51;
  const cartY=y(decision.crossing??0);
  return <svg className={decision.tracks?'cross-trace crowd-trace':'cross-trace'} viewBox="0 0 120 204" role="img"
    aria-label="Camera estimates of the robot path, obstacles and their predicted positions">
    <path d="M60 16V186" stroke="#ffffff66" strokeDasharray="3 5"/>
    <rect x="54" y="12" width="12" height="6" fill="#ff56d6" rx="2"/>
    <polyline points={trail.join(' ')} fill="none" stroke="#98efc5" strokeWidth="3" strokeLinejoin="round"/>
    {decision.cartOffset!=null && decision.forecast!=null && decision.crossing!=null && <>
      <rect x={x(decision.cartOffset)-10} y={cartY-7} width="20" height="14" fill="#ff7043" rx="3"/>
      <rect x={x(decision.forecast)-10} y={cartY-7} width="20" height="14" fill="none"
        stroke="#fff2bc" strokeDasharray="3 2" strokeWidth="1.6" rx="3"/>
    </>}
    {decision.tracks?.map(t=>{
      const radius=Math.min(16,Math.max(8,t.r*82));
      return <g key={t.id} opacity={t.missed ? .55 : 1}>
        <ellipse cx={x(t.x+t.vx*forecastSeconds)} cy={y(t.y+t.vy*forecastSeconds)} rx={radius+2} ry={radius+2}
          stroke={trackColor(t.id)} strokeDasharray="3 2" strokeWidth="1.6" fill="none"/>
        <circle cx={x(t.x)} cy={y(t.y)} r={radius} fill={trackColor(t.id)} stroke="#102820"/>
        <text x={x(t.x)} y={y(t.y)+4} fontSize="12" fontWeight="700" textAnchor="middle" fill="#102820">{t.id}</text>
      </g>;
    })}
    {robotVisible && <circle cx={x(decision.offset!)} cy={y(decision.goal!)} r="6" fill="#98efc5" stroke="#103428" strokeWidth="2"/>}
    <text x="60" y="197" textAnchor="middle" fontSize="10" fill="white">Camera path</text>
  </svg>;
}

// Render outside the RGB canvas so labels can never become classifier input.
function CameraBoxes({tracks}:{tracks:Track[]}) {
  const layer=useRef<HTMLDivElement>(null);
  const [width,setWidth]=useState(0);
  useEffect(()=>{
    const observer=new ResizeObserver(([entry])=>setWidth(entry.contentRect.width));
    observer.observe(layer.current!);
    return ()=>observer.disconnect();
  },[]);
  const scale=width/192;
  const tags:{x:number;y:number}[]=[];
  return <div ref={layer} className="camera-boxes" aria-hidden="true">
    {tracks.map(t=>{
      if(!width || !t.box || t.missed)return null;
      const [left,top,w,h]=t.box.map(n=>n*scale);
      const color=trackColor(t.id);
      // Try below, above, then inside the box. Reserve the camera HUD and map.
      const x=Math.max(50,Math.min(width-50,left+w/2));
      const y=[top+h+15,top-15,top+h-15,top+h/2,top+15].find(y=>
        y>54 && y<width-15 && (x+46<width*.74 || y+12<width*.57)
        && !tags.some(p=>Math.abs(p.x-x)<92 && Math.abs(p.y-y)<26));
      if(y!==undefined)tags.push({x,y});
      return <div key={t.id} data-detection={t.id} data-kind={t.kind}>
        <div className="camera-outline" style={{left,top,width:w,height:h,borderColor:color}}/>
        {y!==undefined&&<span style={{left:x,top:y,backgroundColor:color}}>{t.id} · {trackLabel(t)}</span>}
      </div>;
    })}
  </div>;
}

function TrackList({tracks,side,covered,semantic}:{tracks:Track[];side?:Side|null;covered:boolean;semantic?:Decision['semantic']}) {
  return <section className="crowd-list" aria-label="Camera tracks" id="crossing-tracks">
    <div className="crowd-summary"><strong>Camera tracks</strong>
      <span>Passing side <b id="crossing-side">{covered?'—':side??'—'}</b></span>
    </div>
    {covered || !tracks.length ? <p className="hint">{covered?'Tracking paused while the camera is covered.':'No active tracks in view.'}</p>:
      <table>
        <thead><tr><th>Detection</th><th>Tracking</th><th>In 0.6 s · from marker</th></tr></thead>
        <tbody>{tracks.map(t=><tr key={t.id} data-track={t.id}>
          <th scope="row"><span style={{backgroundColor:trackColor(t.id)}}>{t.id}</span>
            {trackLabel(t)}</th>
          <td>{t.missed>6?'Lost':t.missed?'Coasting':t.hits<3?'New':'Live'}</td>
          <td>{t.missed>6?'—':directed(t.x+t.vx*forecastSeconds,'m')}</td>
        </tr>)}</tbody>
      </table>}
    <p className="hint" data-semantic={semantic}>{semantic==='offline'?'Person detection offline. Depth tracking is active. ':
      semantic==='siglip2'?'SigLIP 2 checks for people. ':''}The robot also avoids unknown obstacles.</p>
  </section>;
}

export default function Crossing() {
  const query=new URLSearchParams(location.search);
  const startSide=query.get('crowd');
  const crowd=startSide==='left'||startSide==='right'?startSide:null;
  const choice=query.get('detour');
  const detour=!crowd && (choice==='left'||choice==='right')?choice:null;
  const [scenario,setScenario]=useState(()=>{
    const value=query.get('scenario');
    return value==='basket'||value==='pair'||value==='tower'||value==='plant'?value:'case';
  });
  const commands=crowd?(scenario==='pair'?pairCommands:crowdCommands):detour?detourCommands:crossingCommands;
  const [robot,setRobot]=useState(query.get('robot')==='go2'?'go2':'g1');
  const title=crowd?'Moving obstacles':detour?'Predictive detours':'Camera navigation';
  const [session,setSession]=useState({auto:false});
  const [status,setStatus]=useState<Status>('loading');
  const [error,setError]=useState('');
  const [decision,setDecision]=useState<Decision>();
  const [covered,setCovered]=useState(false);
  const [fps,setFps]=useState(0);
  const [history,setHistory]=useState<string[]>([]);
  const trail=useRef<string[]>([]);
  const host=useRef<HTMLDivElement>(null);
  const loop=useRef<{play:()=>void; pause:()=>void; cover:(value:boolean)=>void; command:(c:Command)=>void}|undefined>(undefined);
  useEffect(()=>{
    document.title=title+' · Morpheus';
    const controller=new AbortController();
    const {signal}=controller;
    let camera:ReturnType<typeof createCamera> | undefined;
    let running=false, blind=false, busy=false, frame=0;
    let step:Step, id:string, pending:Command | undefined, lastMode='', lastSide:Side | undefined;
    const received:number[]=[];
    trail.current=[];
    const record=(line:string)=>setHistory(rows=>[line,...rows].slice(0,6));
    const finish=()=>{
      running=false;
      controller.abort();
      cancelAnimationFrame(frame);
      loop.current=undefined;
    };
    function fail(message:string) {
      if(signal.aborted)return;
      finish();
      setError(message);
      setStatus('error');
    }
    setStatus('loading'); setCovered(false); setFps(0); setHistory([]); setDecision(undefined); setError('');

    // The next ticket only exists after the current frame has been processed.
    // Keep the pose and object transforms entirely on the rendering side.
    function schedule(due=0) {
      if(signal.aborted || !running || busy || frame)return;
      frame=requestAnimationFrame(now=>{
        frame=0;
        if(now<due)schedule(due);
        else void tick();
      });
    }
    async function tick() {
      if(signal.aborted || !running || !camera || busy)return;
      busy=true;
      const started=performance.now();
      try {
        const image=blind?{rgb:'',depth:''}:camera.capture(step.state,lastSide);
        if(!image || signal.aborted)return;
        const command=pending;
        pending=undefined;
        const result=await request<Reply>('frame',{id,ticket:step.ticket,...image,command},signal);
        if(signal.aborted)return;
        step=result;
        const now=performance.now();
        received.push(now);
        while(received.length>1 && received[0]<now-1500)received.shift();
        if(received.length>1)setFps((received.length-1)*1000/(now-received[0]));
        const {offset,goal}=result.decision;
        if(offset!=null && goal!=null)trail.current.push((60-offset*82).toFixed(1)+','+(16+goal*51).toFixed(1));
        setDecision(result.decision);
        if(command)record(commands[command]);
        if(result.decision.side && lastSide!==result.decision.side){
          lastSide=result.decision.side;
          record('Selected a path on the '+lastSide+'.');
        }
        if(lastMode!==result.decision.mode) {
          record(!lastMode && result.decision.reason.startsWith('Camera frame expired')
            ? 'Waiting for a fresh camera view.' : result.decision.reason);
          lastMode=result.decision.mode;
        }
        if(!running || result.status!=='running' || result.contact)camera.capture(result.state);
        if(result.contact || result.status!=='running') {
          running=false;
          setStatus(result.contact?'failed':result.status);
          if(result.contact)setError('The robot made contact. The simulation stopped.');
        }
      } catch(e) {
        fail((e as Error).message);
      } finally {
        busy=false;
        schedule(started+60);
      }
    }
    function play(){
      if(signal.aborted || running)return;
      received.length=0; setFps(0);
      running=true; setStatus('running'); schedule();
    }
    function pause(){
      running=false; cancelAnimationFrame(frame); frame=0;
      setStatus('paused');
    }
    async function prepare(){
      try {
        const preview=await request<Preview>('start',crowd?{robot,crowd,scenario}:detour?{robot,detour}:{robot},signal);
        if(signal.aborted)return;
        id=preview.id; step=preview;
        camera=createCamera(host.current!,preview.map,fail);
        const until=performance.now()+30000;
        function draw(){
          frame=0;
          if(signal.aborted)return;
          try {
            if(!camera?.capture(step.state)){
              if(performance.now()>=until)fail('The camera took too long to load. Restart to try again.');
              else if(!signal.aborted)frame=requestAnimationFrame(draw);
              return;
            }
            loop.current={
              play,pause,
              cover(value){blind=value;setCovered(value);record(value?'Camera covered':'Camera uncovered');},
              command(value){pending=value;},
            };
            if(session.auto)play();
            else setStatus('idle');
          } catch(e){fail((e as Error).message);}
        }
        draw();
      } catch(e){fail((e as Error).message);}
    }
    void prepare();
    return ()=>{finish();camera?.dispose();};
  },[robot,session,detour,commands,crowd,scenario,title]);

  const active=status==='running', paused=status==='paused', loading=status==='loading';
  const live=active||paused;
  const heading=loading?'Opening camera':status==='idle'?'Ready':paused?'Paused':status==='passed'?'Goal reached':
    status==='failed'?'Run stopped':status==='error'?'Camera unavailable':covered?'Camera covered':
    decision?(crowd?crowdLabels:labels)[decision.mode]:'Checking view';
  const reason=error || (loading?'Loading the kitchen and its depth map.':status==='idle'?
    (crowd?'Press Start to track each obstacle from the robot’s camera.':detour?'The cart starts on the '+detour+'. Press Start to follow its movement.':'Start to watch the cart move into the aisle.'):
    paused?'Resume to continue from this view.':covered?'The controller receives blank frames. Uncover the camera to resume sensing.':
    decision?.reason || 'Waiting for the first camera reading.');
  return <main className={crowd?'train crossing crowd':'train crossing'}>
    <header><a href="/" aria-label="Morpheus home"><Brand/></a>
      <a href="/?view=train&room=kitchen"><ArrowLeft size={16}/>Kitchen training</a></header>
    <div className="cross-layout">
      <section className="cross-intro">
        <h1>{title}</h1>
        <p>Walk toward the <span className="cross-target">magenta marker</span>. {crowd?
          'The robot looks for people, tracks nearby obstacles and waits for room to pass.':detour?
          'The robot predicts where the cart will move and looks for room to pass. It waits if the gap is too narrow.':
          'The robot uses color and depth to yield to the cart and continue when the aisle clears.'}</p>
        <nav className="cross-modes" aria-label="Navigation mode">
          {crowd&&<a href={'/?view=crossing&robot='+robot+'&scenario='+scenario+'&crowd='+(crowd==='right'?'left':'right')}>
            Mirror the scene →
          </a>}
          <a href={'/?view=crossing&robot='+robot+(detour?'':'&detour=right')}>{detour?'Try yielding instead':'Try predictive detours'} →</a>
          {detour&&<a href={'/?view=crossing&robot='+robot+'&detour='+(detour==='right'?'left':'right')}>
            Start cart on the {detour==='right'?'left':'right'} →
          </a>}
        </nav>
      </section>
      <section className="cross-feed" aria-label="Robot camera">
        <div id="crossing-view">
          <div ref={host} className="cross-canvas"/>
          {crowd&&active&&!covered&&decision?.mode!=='stopped'&&<CameraBoxes tracks={decision?.tracks??[]}/>}
          {(detour||crowd)&&decision&&!covered&&<RouteTrace decision={decision} trail={trail.current}/>}
          {(covered||loading||status==='error')&&<div className="cross-mask">
            {covered&&<EyeOff size={28}/>}{loading?'Opening first-person view…':heading}
          </div>}
          <div className="cross-overlay">
            <span>Unitree {robot==='g1'?'G1':'Go2'} · First person</span>
            <span id="crossing-fps">{active&&fps>0?fps.toFixed(1)+' fps':active?'Live':heading}</span>
          </div>
        </div>
        <div id="crossing-status" role="status" data-mode={decision?.mode} data-status={status}>
          <strong>{heading}</strong><span>{reason}</span>
        </div>
        {crowd&&<TrackList tracks={decision?.tracks??[]} side={decision?.side} covered={covered} semantic={decision?.semantic}/>}
        {detour&&<dl className="cross-forecast" aria-label="Predicted cart position relative to the marker">
          <div><dt>Cart in 0.6 s</dt><dd id="crossing-forecast">{covered?'—':directed(decision?.forecast,'m')}</dd></div>
          <div><dt>Passing side</dt><dd id="crossing-side">{covered?'—':decision?.side??'—'}</dd></div>
        </dl>}
      </section>
      <section className="cross-controls" aria-label="Simulation controls">
        {crowd&&<>
          <label htmlFor="crossing-scenario">Scene</label>
          <ReuiSelect id="crossing-scenario" disabled={live||loading} value={scenario}
            onChange={e=>{setSession({auto:false});setScenario(e.target.value);}}>
            <option value="case">Walker and suitcase</option>
            <option value="basket">Walker and rolling basket</option>
            <option value="tower">Walker and tall cabinet</option>
            <option value="plant">Walker and potted plant</option>
            <option value="pair">Two people</option>
          </ReuiSelect>
        </>}
        <label htmlFor="crossing-robot">Robot</label>
        <div className="cross-row">
          <ReuiSelect id="crossing-robot" disabled={live||loading} value={robot}
            onChange={e=>{setSession({auto:false});setRobot(e.target.value);}}>
            <option value="g1">Unitree G1</option><option value="go2">Unitree Go2</option>
          </ReuiSelect>
          {live?<button id="crossing-pause" className="primary" onClick={()=>paused?loop.current?.play():loop.current?.pause()}>
            {paused?<Play size={16}/>:<Pause size={16}/>}{paused?'Resume':'Pause'}
          </button>:status==='idle'||loading?<button id="crossing-start" className="primary" disabled={loading} onClick={()=>loop.current?.play()}>
            <Play size={16}/>Start</button>:null}
          {status!=='idle'&&!loading&&<button id="crossing-restart" className={live?'':'primary'}
            onClick={()=>setSession({auto:true})}><RotateCcw size={16}/>Restart</button>}
        </div>
        <div className="cross-tests">
          <h2>{crowd?'Change the crossing':detour?'Control the cart':'Test a crossing'}</h2>
          <div className={detour||crowd?'cross-actions detour-actions':'cross-actions'}>
            {(detour||crowd?detourActions:crossingActions).map(c=><button id={'crossing-'+c} key={c} disabled={!active}
              onClick={()=>loop.current?.command(c)}>{commands[c]}</button>)}
            <button id="crossing-cover" disabled={!active} onClick={()=>loop.current?.cover(!covered)}>
              {covered?<Eye size={16}/>:<EyeOff size={16}/>}{covered?'Uncover camera':'Cover camera'}
            </button>
          </div>
        </div>
        <dl className="cross-data" aria-label="Camera estimates and motion commands">
          {detour&&<>
            <div><dt>Cart velocity</dt><dd id="crossing-velocity">{covered?'—':directed(decision?.velocity,'m/s')}</dd></div>
            <div><dt>Forecast uncertainty</dt><dd>{covered?'—':distance(decision?.uncertainty)}</dd></div>
          </>}
          <div><dt>Goal ahead</dt><dd id="crossing-goal">{distance(decision?.goal)}</dd></div>
          <div><dt>Obstacle ahead</dt><dd id="crossing-obstacle">{distance(decision?.obstacle)}</dd></div>
          <div><dt>Speed command</dt><dd id="crossing-speed">{decision?decision.speed.toFixed(2)+' m/s':'—'}</dd></div>
          {detour||crowd?<div><dt>Sidestep command</dt><dd id="crossing-lateral">{decision?directed(decision.lateral??0,'m/s'):'—'}</dd></div>:
            <div><dt>Turn command</dt><dd id="crossing-turn">{decision?decision.turn.toFixed(2)+' rad/s':'—'}</dd></div>}
        </dl>
        <h2>Activity</h2>
        {history.length?<ol id="crossing-log">{history.map((line,i)=><li key={i}>{line}</li>)}</ol>:
          <p className="hint">Camera decisions will appear here.</p>}
      </section>
    </div>
    <footer>Rustic kitchen · World Labs · Simulated RGB and depth camera · Local MuJoCo simulation</footer>
  </main>;
}
