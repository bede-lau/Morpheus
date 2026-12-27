import {ReuiSelect} from './reui-dropdown';
import {useEffect, useRef, useState} from 'react';
import {ArrowUpRight, Download, Pause, Play, RotateCcw, Search} from 'lucide-react';
import {Shell} from './ui/shell';
import {Facts} from './ui/kit';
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
    <button className="btn" disabled={busy} onClick={calibrate}>{busy?'Training…':'Train one axis'}</button>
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
  const teach=model.id==='so101'?{label:HOSTED?'Train pick and place in your browser':'Train pick and place',href:'/?view=train&robot=so101'}
    :model.task==='g1'?{label:HOSTED?'Teach it on your computer':'Teach this robot',href:'/?view=discover'}:model.task?{label:HOSTED?'Teach it on your computer':'Teach this robot',href:'/?view=train&room=kitchen&robot='+model.task}:undefined;
  const list=useRef<HTMLDivElement>(null);
  useEffect(()=>{list.current?.querySelector('[aria-pressed=true]')?.scrollIntoView({block:'nearest'});},[]);
  return <Shell section="robot" page="robots" title={model.name} className="library" next={teach&&{label:teach.label.toLowerCase(),href:teach.href}}>
    <div className="studio three">
      <aside className="panel lib-browser" aria-label="Choose a robot">
        <div className="lib-find">
          <div className="between"><h1>Robots</h1><small>{visible.length} of {models.length}</small></div>
          <div className="lib-search"><Search size={17} aria-hidden="true"/><input type="search" placeholder="Search by name" aria-label="Search models" value={search} onChange={e=>setSearch(e.target.value)}/></div>
          <ReuiSelect aria-label="Filter models" value={filter} onChange={e=>setFilter(e.target.value)}>
            <option value="">All categories</option><option value="tasks">Can be taught here</option>
            {Object.entries(labels).map(([k,v])=><option key={k} value={k}>{v} ({models.filter(m=>m.category===k).length})</option>)}
          </ReuiSelect>
        </div>
        <div className="lib-list" ref={list}>
          {visible.map(m=><button key={m.id} className="plain" aria-pressed={m.id===model.id} onClick={()=>{
            if(m!==model){history.pushState(null,'','/?view=robots&model='+m.id);select(m);}
          }}><img loading="lazy" width="60" height="60" src={asset(m.id,'webp')} alt=""/>
            <span>{m.name}<small>{labels[m.category]}</small></span>{(m.task||m.id==='so101')&&<span className="badge" data-tone="live">Teachable</span>}</button>)}
          {!visible.length&&<p>No matching models. <button className="link" onClick={()=>{setSearch('');setFilter('');}}>Clear filters</button></p>}
        </div>
      </aside>
      <section className="stage lib-viewport" aria-label="Interactive 3D model">
        <div className="lib-stage" ref={host}/>
        <div className="stage-top"><div className="lib-title"><h2>{model.name}</h2><span>{labels[model.category]}</span></div>
          <button className="icon push" aria-label="Reset view and pose" title="Reset view and pose" onClick={home}><RotateCcw size={17}/></button></div>
        {error?<div className="stage-message"><p role="alert">{error}</p>{stage.current&&<button onClick={()=>setRetry(v=>v+1)}>Retry</button>}</div>:
          !meta&&<div className="stage-message"><p role="status">Loading model…</p></div>}
        <div className="stage-bottom"><span className="float">Drag to orbit · Scroll to zoom</span>
          <a className="btn" href={asset(model.id,'glb')+(asset(model.id,'glb').startsWith('https://')?'?download='+encodeURIComponent(model.id+'.glb'):'')} download={model.id+'.glb'}><Download size={15} aria-hidden="true"/>Download 3D file</a></div>
      </section>
      <aside className="panel lib-inspector" aria-label={model.name+' details'}>
        <div className="panel-body">
          <div className="section">
            <h3>What you can do with it</h3>
            {model.id==='so101'?<><p>Watch the arm reach, close its gripper and return home. 6 s, recorded in MuJoCo.</p>
              <button disabled={!meta} onClick={()=>play(!playing)}>
                {playing?<Pause size={16} aria-hidden="true"/>:<Play size={16} aria-hidden="true"/>}{playing?'Pause motion':frame.current?'Resume motion':'Play arm motion'}</button></>:
              model.task?<p>Teach it tasks in the sample kitchen, or compare it with the other two robots on the same chore.</p>:
              <p>No kitchen trials recorded for this model.</p>}
            {teach&&<a className="btn primary" href={teach.href}>{teach.label}</a>}
            {model.task&&model.id!=='so101'&&<a className="btn" href={'/?view=workspace&robot='+model.task}>Open kitchen tasks</a>}
          </div>
          {!HOSTED&&<AxisBench key={model.id} model={model.id}/>}
          {meta&&<div className="section"><h3>Size and parts</h3><Facts rows={[['Size (long × wide × high)',size?.join(' × ')+' mm'],['Joints',meta.joints],['Motors',meta.actuators],['Cameras',Object.keys(meta.cameras).length]]}/></div>}
          {!!joints.length&&<section className="section lib-joints"><div className="between"><h3>Move its joints</h3><button className="link" onClick={home}>Reset</button></div>
            <small>Manual poses use joint limits. Collisions and joint coupling are unchecked.</small>
            {joints.map(j=>{
              const v=pose[j.name]??j.home;
              return <label key={j.name}><span>{j.name.replaceAll('_',' ')}</span><output>{j.type==='slide'?Math.round(v*1000)+' mm':Math.round(v*180/Math.PI)+'°'}</output>
                <input type="range" min={j.range![0]} max={j.range![1]} step="any" value={v} aria-label={j.name} onChange={e=>{
                  play(false);frame.current=0;setPose({...pose,[j.name]:Number(e.target.value)});
                }}/></label>;
            })}</section>}
          <footer className="ruled between"><a className="hint" href={source+model.xml} target="_blank" rel="noreferrer">Source MJCF <ArrowUpRight size={13} aria-hidden="true"/></a>
            <a className="hint" href={notices} target="_blank" rel="noreferrer">{model.license}</a></footer>
        </div>
      </aside>
    </div>
  </Shell>;
}
