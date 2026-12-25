import {ReuiSelect} from './reui-dropdown';
import {useEffect, useRef, useState} from 'react';
import {Play, RotateCcw, Square} from 'lucide-react';
import {Shell} from './ui/shell';
import {Offline} from './ui/kit';
import {armScene, rest} from './so101-scene';
import './training.css';
import './so101-training.css';

const example='Pick up the cube and place it in the bowl.';
const url='/?view=train&robot=so101';
const phases=['Reach','Close','Lift','Carry','Release','Settle'];
type Trial={seed:number;placed:boolean;lifted:boolean;height:number;error:number;bowl:number[];settledMs:number};
type Clip=Trial & {frames:number[][];update:number};
type Point={update:number;episodes:number;placed:number;lifted:number;trials:number;reward:number|null};
type Job={
  id:string;request:string;robot:string;active:boolean;status:string;qualified:boolean;archived?:boolean;
  liveId:string|null;frame:(Trial & {state:number[]})|null;results:Trial[];
  logs:{message:string}[];version:string;
  arm:{history:Point[];updates:number;batch:number;initial?:Clip;preview?:Clip;best?:number};
};
const titles:Record<string,string>={checking:'Preparing the arm',training:'Training in MuJoCo',testing:'Testing new starts',
  ready:'Training complete',starting:'Starting trial',running:'Live trial',passed:'Cube placed',failed:'Trial failed',
  cancelled:'Cancelled',cancelling:'Cancelling',refine:'Revise your task',interrupted:'Run interrupted'};

const serviceDown='SO-101 run unavailable. Check the local training service.';
async function request(id:string,body?:object,token?:string|null):Promise<Job>{
  const res=await fetch('/api/training/so101'+(id?'/'+id:''),{
    method:body?'POST':'GET',cache:'no-store',body:body?JSON.stringify(body):undefined,
    headers:{'Content-Type':'application/json',...(token?{'X-Morpheus-Run':token}:{})}
  });
  const data=await res.json().catch(()=>null);
  if(!res.ok||data?.robot!=='so101'||!data.arm)throw new Error(data?.error??serviceDown);
  return data;
}

function Scores({points,total}:{points:Point[];total:number}){
  return <div className="arm-scores">
    <div className="between"><strong>Practice placements</strong><span>{points.at(-1)?.placed} / {points.at(-1)?.trials}</span></div>
    <svg viewBox="0 0 320 78" role="img" aria-label="Placements across PPO updates on eight fixed starts">
      {[6,38,70].map(y=><path key={y} d={'M5 '+y+'H315'} stroke="#e3deda"/>)}
      <polyline fill="none" stroke="var(--tape)" strokeWidth={2.5} strokeLinejoin="round"
        points={points.map(p=>[5+p.update/total*310,70-p.placed/p.trials*64].join(',')).join(' ')}/>
      {points.map(p=><circle key={p.update} cx={5+p.update/total*310} cy={70-p.placed/p.trials*64} r={2.3} fill="var(--tape)">
        <title>Update {p.update} · {p.placed}/{p.trials} placed</title></circle>)}
    </svg>
    <div className="hint between"><span>Before training</span><span>Update {total}</span></div>
  </div>;
}

export default function ArmTraining(){
  const [task,setTask]=useState(example);
  const [job,setJob]=useState<Job|null>(null);
  const [busy,setBusy]=useState(false);
  const [error,setError]=useState('');
  const [before,setBefore]=useState(false);
  const [replay,restart]=useState(0);
  const [view,setView]=useState({label:'Tabletop preview',stage:'',height:0});
  const host=useRef<HTMLDivElement>(null);
  const scene=useRef<ReturnType<typeof armScene>|null>(null);
  const latest=useRef<Clip|undefined>(undefined);
  const status=job?.status??'idle',active=!!job?.active;
  const live=status==='running'||status==='starting';
  const arm=job?.arm, point=arm?.history.at(-1);
  const id=job?.id;
  const canTest=job?.qualified&&!active&&!job.archived;
  const score=job?.results.filter(r=>r.placed).length??0;
  const clip=before?arm?.initial:arm?.preview;
  latest.current=clip;
  useEffect(()=>{
    try{scene.current=armScene(host.current!,setError);}catch{setError('Enable WebGL 2 to see the simulation.');}
    const saved=new URLSearchParams(location.search).get('run');
    if(saved&&/^[0-9a-f]{24}$/.test(saved)){
      setBusy(true);
      request(saved).then(j=>{setJob(j);setTask(j.request);}).catch(e=>setError(e.message)).finally(()=>setBusy(false));
    }
    return ()=>scene.current?.dispose();
  },[]);
  useEffect(()=>{
    if(!active||!id||busy)return;
    let closed=false,timer=0;
    async function poll(){
      try{
        const j=await request(id!,undefined,job?.liveId);
        if(!closed){setJob(j);setError(e=>e.startsWith('Reconnecting')?'':e);}
      }catch{if(!closed)setError('Reconnecting to the local training service…');}
      if(!closed)timer=window.setTimeout(poll,live?30:220);
    }
    void poll();
    return ()=>{closed=true;clearTimeout(timer);};
  },[active,id,busy,live,job?.liveId]);

  // Play a complete measured rollout while the optimizer runs faster than real time.
  // Switch to the newest available weights only at the next rollout boundary.
  const realFrame=job?.frame;
  const showTrial=!!realFrame && !before && (live || replay===0);
  useEffect(()=>{
    if(!showTrial||!realFrame)return;
    scene.current?.apply(realFrame.state,realFrame.bowl);
    setView({label:live?'Live trial':'Trial result',stage:phases[realFrame.state[0]],height:realFrame.state[9]-.018});
  },[showTrial,realFrame,live]);
  const hasClip=!!clip;
  useEffect(()=>{
    if(showTrial||live)return;
    if(!hasClip){
      scene.current?.apply(rest,[.1,.115]);setView({label:'Tabletop preview',stage:'',height:0});return;
    }
    let current=latest.current!, start=performance.now(), previous=-1, raf=0;
    const tick=(now:number)=>{
      const i=Math.min(current.frames.length-1,Math.floor(Math.max(0,now-start)/(active?10:20)));
      if(i!==previous){
        const frame=current.frames[i];previous=i;
        scene.current?.apply(frame,current.bowl);
        const stage=i===current.frames.length-1?(current.placed?'Placed':'Missed'):phases[frame[0]];
        setView({label:current.update?'Update '+current.update:'Untrained',stage,height:frame[9]-.018});
      }
      if(i===current.frames.length-1){
        if(!active)return;
        if(latest.current && current.update!==latest.current.update){
          current=latest.current;start=now;previous=-1;
        }
      }
      raf=requestAnimationFrame(tick);
    };
    raf=requestAnimationFrame(tick);
    return ()=>cancelAnimationFrame(raf);
  },[id,active,before,replay,showTrial,live,hasClip]);

  async function send(command?:'start'|'cancel'){
    setBusy(true);setError('');setBefore(false);restart(0);
    try{
      const j=command?await request(id!,{text:command,liveId:job?.liveId}):await request('',{task,robot:'so101',room:'lab'});
      setJob(j);history.replaceState(null,'',url+'&run='+j.id);
    }catch(e){setError((e as Error).message);}
    finally{setBusy(false);}
  }
  function edit(value:string){setTask(value);setJob(null);setBefore(false);setError('');history.replaceState(null,'',url);}
  return <Shell section="teach" page="so101" title="Train SO-101" className="train arm-training">
    <div className="studio">
      <section className="panel train-controls" aria-label="Task and result">
        <div className="panel-body">
          {job&&<h1 className="sr-only">Train the tabletop arm</h1>}
          {!job&&<div className="panel-head"><h1>Train the tabletop arm</h1>
            <p>Teach the SO-101 to lift a cube, carry it over a bowl and let go.</p></div>}
          {error&&(error===serviceDown?<Offline onRetry={()=>{setError('');}}/>:<p role="alert">{error}</p>)}
          {job&&<section className="progress section">
            <h2 role="status"><span className="dot" data-tone={active?'live':['ready','passed'].includes(status)?'ok':status==='failed'?'bad':'warn'}/>{titles[status]??status}</h2>
            {point&&arm&&<>
              <p>{point.episodes.toLocaleString()} / {(arm.batch*arm.updates).toLocaleString()} episodes · Update {point.update} / {arm.updates}</p>
              <progress max={arm.updates} value={point.update} aria-label="Training progress"/>
              {job.results.length>0&&<p className="arm-verdict"><strong>{score} / {job.results.length} held-out placements</strong><br/><small>Selected update {arm.best} · Eight practice starts guided selection.</small></p>}
              <Scores points={arm.history} total={arm.updates}/>
              <p className="hint">{point.lifted} / {point.trials} lifted · Mean training reward {point.reward?.toFixed(2)??'—'}</p>
            </>}
            {status!=='ready'&&(!point||!active||live)&&<p>{job.logs.at(-1)?.message}</p>}
            {job.archived&&<p className="hint">Saved run. Retrain to try a new start.</p>}
          </section>}
          <form id="arm-form" className="section" onSubmit={e=>{e.preventDefault();void send();}}>
            <div className="field"><div className="between"><label htmlFor="robot">Robot</label><a className="hint" href="/?view=robots&model=so101">See it in 3D</a></div>
              <ReuiSelect id="robot" disabled={active||busy} value="so101" onChange={e=>location.assign('/?view=train&robot='+e.target.value)}>
                <option value="so101">SO-101 · Tabletop</option><option value="stretch">Stretch</option>
                <option value="go2">Unitree Go2</option><option value="g1">Unitree G1</option>
              </ReuiSelect></div>
            <div className="field"><label htmlFor="task">What should it do?</label>
              <textarea id="task" rows={2} disabled={busy||active} value={task} onChange={e=>edit(e.target.value)}/>
              <small>One cube and one bowl are supported.</small></div>
            {status==='refine'&&<button type="button" onClick={()=>edit(example)}>Use suggested task</button>}
          </form>
          <p className="hint">Local MuJoCo {job?.version} · PPO learns where to reach, how far to close the jaws and where to release. The lift sequence is fixed.
            {['localhost','127.0.0.1'].includes(location.hostname)&&<> <a href="http://127.0.0.1:8791/" target="_blank" rel="noreferrer">Use a desk scan in Capture</a></>}</p>
        </div>
        <div className="panel-foot">
          {!active&&!canTest&&!busy&&!task.trim()&&<p className="hint">Type a task to start.</p>}
          {!active&&!canTest&&<button type="submit" form="arm-form" className="primary wide" disabled={busy||!task.trim()||task.length>4096}>Train and watch</button>}
          {active&&<button className="wide" disabled={busy||status==='cancelling'} onClick={()=>void send('cancel')}><Square size={12} aria-hidden="true"/>Cancel</button>}
          {canTest&&<div className="row"><button className="primary grow" disabled={busy} onClick={()=>void send('start')}><Play size={15} aria-hidden="true"/>Try a fresh start</button>
            <button disabled={busy} onClick={()=>void send()}>Retrain</button></div>}
        </div>
      </section>
      <section className="train-main" aria-label="SO-101 simulation">
        <div className="stage train-view">
          <div className="train-canvas" ref={host}/>
          <div className="stage-top"><span className="tape">Simulation</span><span className="float">{view.label}{view.stage?' · '+view.stage:''}</span>
            <button className="icon push" title="Reset view" aria-label="Reset view" onClick={()=>scene.current?.reset()}><RotateCcw size={16}/></button></div>
          <div className="stage-bottom">
            {hasClip&&!active&&<div className="seg arm-compare" role="group" aria-label="Compare policies">
              <button aria-pressed={before} onClick={()=>{setBefore(true);restart(v=>v+1);}}>Before training</button>
              <button aria-pressed={!before&&!showTrial} onClick={()=>{setBefore(false);restart(v=>v+1);}}>{arm?.best!==undefined?'Selected policy':'Latest policy'}</button>
            </div>}
            <div className="float view-bottom"><span>{view.stage?'Cube lift · '+Math.max(0,view.height*100).toFixed(1)+' cm':'Drag to orbit · Scroll to zoom'}</span>
              <span> · {live?'Live physics':active&&hasClip?'Practice replay · 2×':hasClip&&!showTrial?'Practice replay · 1×':'MuJoCo'}</span></div>
          </div>
        </div>
      </section>
    </div>
  </Shell>;
}
