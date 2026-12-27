import {ReuiSelect} from './reui-dropdown';
import React, {useEffect, useRef, useState} from 'react';
import {ArrowUpRight, ChevronRight, Download, Pause, Play, RotateCcw, Search} from 'lucide-react';
import {Brand} from './brand';
import {asset, createStage, type Metadata} from './catalog-stage';
import catalog from './catalog/index.json';
import trace from './catalog/arm-motion.json';
import notices from './catalog/licenses.txt?url';
import './robot-library.css';
import { HOSTED } from './hosted';

const labels: Record<string,string> = {
  ARM:'Arms', DUAL_ARM:'Dual arms', HUMANOID:'Humanoids', QUADRUPED:'Quadrupeds',
  MOBILE_MANIPULATOR:'Mobile manipulators', BIPED:'Bipeds', MOBILE_BASE:'Mobile bases',
  END_EFFECTOR:'Hands & grippers', DRONE:'Drones', BIOMECHANICAL:'Biomechanics', MISC:'Sensors',
};
const featured = ['SO-101','Unitree G1','Boston Dynamics Spot with arm','Hello Robot Stretch 3',
  'Apptronik Apollo','Unitree Go2','Franka Emika Panda','Unitree H1','ALOHA'];
const rank = (name:string) => featured.includes(name) ? featured.indexOf(name) : featured.length;
const models = [...catalog.models].sort((a,b)=>rank(a.name)-rank(b.name)||a.name.localeCompare(b.name));
const norm = (text:string) => text.toLowerCase().replace(/[^a-z0-9]/g,'');
const readSelection = () => models.find(m=>m.id===new URLSearchParams(location.search).get('model')) ?? models[0];
const source = 'https://github.com/google-deepmind/mujoco_menagerie/blob/'+catalog.revision+'/';

type BenchResult={models:{status:string;reason:string;axis?:{name:string};tests?:{passed:boolean}[]}[]};
function AxisBench({model}:{model:string}){
  const [busy,setBusy]=useState(false);
  const [error,setError]=useState('');
  const [report,setReport]=useState<BenchResult>();
  const row=report?.models[0];
  async function calibrate(){
    setBusy(true);setError('');setReport(undefined);
    try{
      const res=await fetch('/api/training/axis',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({model})});
      const data=await res.json().catch(()=>null);
      if(!res.ok||!data?.models?.length)throw new Error(data?.error??'Start the local worker with python3 scripts/train.py.');
      setReport(data);
    }catch(e){setError((e as Error).message);}
    finally{setBusy(false);}
  }
  return <section className="lib-bench">
    <h3>Actuator bench</h3>
    <p>Fit one controlled movement on CPU, then check six unseen targets in MuJoCo. Joint tests isolate gravity. Flight tests use thrust.</p>
    <button className="lib-action" disabled={busy} onClick={calibrate}>{busy?'Training…':'Train one axis'}</button>
    {error&&<p role="alert">{error}</p>}
    {row&&<div role="status">
      <p><strong>{row.status==='verified'?'Verified':row.status==='blocked'?'Unavailable':'Verification failed'}</strong>
        {row.axis&&' · '+row.axis.name+' · '+row.tests?.filter(t=>t.passed).length+'/6 passed'} {row.reason}</p>
      {row.status==='verified'&&<a download={model+'-axis.json'} href={'data:application/json;charset=utf-8,'+encodeURIComponent(JSON.stringify(report))}>
        <Download size={14}/>Download policy and tests</a>}
      {row.status==='blocked'&&<p>See <code>docs/EMBODIMENTS.md</code> for asset setup and limits.</p>}
    </div>}
  </section>;
}

export default function RobotLibrary(){
  const [model,select] = useState(readSelection);
  const [filter,setFilter] = useState('');
  const [search,setSearch] = useState('');
  const [meta,setMeta] = useState<Metadata>();
  const [error,setError] = useState('');
  const [retry,setRetry] = useState(0);
  const [pose,setPose] = useState<Record<string,number>>({});
  const [playing,play] = useState(false);
  const frame = useRef(0);
  const host = useRef<HTMLDivElement>(null);
  const stage = useRef<ReturnType<typeof createStage> | null>(null);
  const visible = models.filter(m=>(!filter || filter===m.category || (filter==='tasks' && m.task))
    && norm(m.name+' '+m.xml+' '+labels[m.category]).includes(norm(search)));
  const joints = Object.values(meta?.bodies ?? {}).flatMap(b=>b.joint?.range ? [b.joint] : []);
  function home(){
    play(false);
    frame.current=0;
    setPose(Object.fromEntries(joints.map(j=>[j.name,j.home])));
    stage.current?.reset();
  }
  useEffect(()=>{
    const back = ()=>select(readSelection());
    window.addEventListener('popstate',back);
    try { stage.current=createStage(host.current!); }
    catch { setError('Enable WebGL 2 to inspect this model.'); }
    return ()=>{window.removeEventListener('popstate',back);stage.current?.dispose();};
  },[]);
  useEffect(()=>{
    document.title = model.name+' · Morpheus robot library';
    if (!stage.current) return;
    let active=true;
    play(false); frame.current=0; setPose({}); setMeta(undefined); setError('');
    stage.current.load(model.id).then(data=>{if(active) setMeta(data);})
      .catch(()=>{if(active) setError('Could not open this model.');});
    return ()=>{active=false;};
  },[model,retry]);
  useEffect(()=>{stage.current?.pose(pose);},[pose]);
  useEffect(()=>{
    if(!playing || model.id!=='so101') return;
    const firstFrame=frame.current;
    let start:number|undefined;
    let raf=0;
    const advance=(now:number)=>{
      // The first frame timestamp can precede the click that started playback.
      start ??= now;
      const i=Math.min(trace.frames.length-1,firstFrame+Math.floor((now-start)/(trace.dt*1000)));
      if(i!==frame.current){
        frame.current=i;
        setPose(Object.fromEntries(trace.names.map((name,k)=>[name,trace.frames[i][k]])));
      }
      if(i===trace.frames.length-1){frame.current=0;play(false);}
      else raf=requestAnimationFrame(advance);
    };
    raf=requestAnimationFrame(advance);
    return ()=>cancelAnimationFrame(raf);
  },[playing,model]);
  const size=meta?.bounds.max.map((v,i)=>Math.round(1000*(v-meta.bounds.min[i])));
  return <main className="library">
    <header><a href="/" aria-label="Morpheus home"><Brand/></a><span>Robot library</span>
      <a href="/?view=workspace">Workspace <ArrowUpRight size={16}/></a></header>
    <div className="lib-layout">
      <aside className="lib-browser">
        <div className="lib-heading"><h1>Models</h1><small>{visible.length} / {models.length}</small></div>
        <label className="lib-search"><Search size={16}/><input type="search" placeholder="Search models" aria-label="Search models" value={search} onChange={e=>setSearch(e.target.value)}/></label>
        <ReuiSelect aria-label="Filter models" value={filter} onChange={e=>setFilter(e.target.value)}>
          <option value="">All categories</option><option value="tasks">Kitchen tasks</option>
          {Object.entries(labels).map(([k,v])=><option key={k} value={k}>{v} ({models.filter(m=>m.category===k).length})</option>)}
        </ReuiSelect>
        <div className="lib-list">
          {visible.map(m=><button key={m.id} aria-pressed={m.id===model.id} onClick={()=>{
            if(m!==model){history.pushState(null,'','/?view=robots&model='+m.id);select(m);}
          }}><img loading="lazy" width="54" height="54" src={asset(m.id,'webp')} alt=""/>
            <span>{m.name}<small>{labels[m.category]}</small></span><ChevronRight size={15}/></button>)}
          {!visible.length&&<p>No matching models. <button onClick={()=>{setSearch('');setFilter('');}}>Clear filters</button></p>}
        </div>
      </aside>
      <section className="lib-viewport" aria-label="Interactive 3D model">
        <div className="lib-stage" ref={host}/>
        <div className="lib-title"><small>{labels[model.category]}</small><h2>{model.name}</h2></div>
        <button className="lib-reset" aria-label="Reset view and pose" title="Reset view and pose" onClick={home}><RotateCcw size={17}/></button>
        {error?<p role="alert">{error} {stage.current&&<button onClick={()=>setRetry(v=>v+1)}>Retry</button>}</p>:
          !meta&&<p role="status">Loading model…</p>}
        <div className="lib-bottom"><span>Drag to orbit · Scroll to zoom</span>
          <a href={asset(model.id,'glb')} download={model.id+'.glb'}><Download size={15}/> GLB</a></div>
      </section>
      <aside className="lib-inspector">
        <h3>Model details</h3>
        {meta&&<dl><dt>Home size · XYZ</dt><dd>{size?.join(' × ')} mm</dd>
          <dt>MuJoCo joints</dt><dd>{meta.joints}</dd><dt>Actuators</dt><dd>{meta.actuators}</dd>
          <dt>Cameras</dt><dd>{Object.keys(meta.cameras).length}</dd></dl>}
        {model.id==='so101'?<><button className="lib-action" disabled={!meta} onClick={()=>play(!playing)}>
          {playing?<Pause size={16}/>:<Play size={16}/>}{playing?'Pause motion':frame.current?'Resume motion':'Play arm motion'}</button>
          <p>6 s · Recorded in MuJoCo. Watch the arm reach, close its gripper and return home.</p>
          <a className="lib-action" href="/?view=train&robot=so101">{HOSTED?'Train pick and place · local':'Train pick and place'} <ArrowUpRight size={16}/></a></>:
          model.task?<a className="lib-action" href={'/?view=workspace&robot='+model.task}>Open kitchen tasks <ArrowUpRight size={16}/></a>:
          <p>No kitchen trials recorded for this model.</p>}
        {!HOSTED&&<AxisBench key={model.id} model={model.id}/>}
        {!!joints.length&&<section className="lib-joints"><div className="lib-heading"><h3>Pose joints</h3><button onClick={home}>Reset</button></div>
          {joints.map(j=>{
            const v=pose[j.name]??j.home;
            return <label key={j.name}><span>{j.name.replaceAll('_',' ')}</span><output>{j.type==='slide'?Math.round(v*1000)+' mm':Math.round(v*180/Math.PI)+'°'}</output>
              <input type="range" min={j.range![0]} max={j.range![1]} step="any" value={v} aria-label={j.name} onChange={e=>{
                play(false);frame.current=0;setPose({...pose,[j.name]:Number(e.target.value)});
              }}/></label>;
          })}<p>Manual poses use joint limits. Collisions and joint coupling are unchecked.</p></section>}
        <footer><a href={source+model.xml} target="_blank" rel="noreferrer">Source MJCF <ArrowUpRight size={14}/></a>
          <a href={notices} target="_blank" rel="noreferrer">{model.license}</a></footer>
      </aside>
    </div>
  </main>;
}
