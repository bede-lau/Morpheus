import {ReuiSelect} from './reui-dropdown';
import { useEffect, useMemo, useRef, useState } from 'react';
import { ArrowUp, Check, Pause, Play, RotateCcw, Hand, Square, Upload, X } from 'lucide-react';
import { Shell } from './ui/shell';
import { Fold, Offline } from './ui/kit';
import { cameraTaskExample, twoTargetExample, openCameraTask, previewCameraTask, readCameraDraft, type CameraPlan } from './camera-task';
import type { RobotId } from './replay';
import { trainingScene, type Frame, type RoomPreview } from './training-scene';
import type { KitchenMap } from './training-kitchen';
import { ScanImport } from './scan-import';
import type { ScanSource } from './scan-source';
import { parseSkill, sampleSkill, skillDestination, skillDuration, skillLimit, skillPhaseLabel, skillReplayable, skillSeries, skillStage, skillStageLabels, skillTrials, skillValidations, type SkillFrame } from './skill-player';
import './training.css';

const skillExample='Pick up the bowl and move it to the oven';
/** A G1 kitchen request for a supported pick-up-and-place. */
const isSkillTask=(room:Room,robot:RobotId,text:string)=>room==='kitchen'&&robot==='g1'&&/\bpick\s*up\b[^.]*\bbowl\b/i.test(text.trim())&&!!skillDestination(text);
const curveName:Record<string,string>={reward:'Reward',return:'Return',success:'Success rate',distance_to_goal:'Distance to goal',distance:'Distance',error:'Error',cost:'Cost'};
/** Metric or parameter as a short label; nested values that have no one-line form are counted instead. */
const shown=([name,value]:[string,unknown]):[string,string]|null=>{
  if(typeof value==='number')return [name,Number.isInteger(value)?String(value):value.toPrecision(3)];
  if(typeof value==='boolean')return [name,value?'yes':'no'];
  if(typeof value==='string')return [name,value.slice(0,40)];
  if(Array.isArray(value))return [name,value.length+' values'];
  if(value&&typeof value==='object')return [name,Object.keys(value).length+' fields'];
  return null;
};
const metricName:Record<string,string>={grasped:'Grasped',lifted:'Lifted',carried:'Carried',released:'Released',resting:'At rest',cancelled:'Cancelled',
  peak_lift:'Peak lift (m)',grasp_gap:'Grasp gap (m)',held_seconds:'Held (s)',stable_seconds:'Settled (s)',xy_error:'XY error (m)',z_error:'Height error (m)',upright:'Upright',
  clearance:'Clearance (m)',grasp_height:'Grasp height (m)',grip_stroke:'Grip stroke (m)',success_rate:'Success rate',success:'Success',episodes:'Episodes',iterations:'Iterations',learning_rate:'Learning rate',lr:'Learning rate',gamma:'Discount',duration:'Duration',steps:'Steps',reward:'Reward',return:'Return'};
const skillTitles:Record<string,string>={checking:'Checking the pick-up task',designing:'Preparing the supported G1',training:'Fitting grasp parameters in MuJoCo',
  testing:'Verifying the recorded trajectory',passed:'Verified · task completed',failed:'No grasp parameters passed verification',refine:'Refine the pick-up task'};

const kitchenExamples = {
  stretch:'Push the bowl 6 cm, wait one second, then push it another 6 cm.',
  g1:'Walk to the bowl, wait one second, then go to the sink.',
  go2:'Visit the cup, then the bowl, pause for one second, go to the plate and come back to the start.',
};
type Room='lab'|'kitchen'|'custom';
const roomParam=new URLSearchParams(location.search).get('room');
const initialRoom:Room=roomParam==='kitchen'||roomParam==='custom'?roomParam:'lab';
const trainingUrl=(room:Room,robot?:RobotId)=>'/?view=train'+(room==='lab'?'':'&room='+room)+(robot?'&robot='+robot:'');
const roomKey={kitchen:'morpheusKitchenTraining',lab:'morpheusTraining',custom:'morpheusRoomTraining'};
const draftKey='morpheusRoomDraft';
function roomDraft():{revision:string; raw:object}|null{
  try{return JSON.parse(sessionStorage.getItem(draftKey)??'null');}
  catch{return null;}
}

const robots = {
  stretch: {name:'Stretch', example:'Push the bowl 6 cm, wait one second, push another 6 cm, wait one second, then push the final 6 cm into the ring.', help:'Slide one bowl to 6, 12 or 18 cm. You can pause for 1–5 seconds between moves.'},
  g1: {name:'Unitree G1', example:'Walk halfway toward the mug, hold for one second, approach the mug, back up to halfway, then approach the mug again.', help:'Visit a mug or bowl, stop halfway, wait or return to the start.'},
  go2: {name:'Unitree Go2', example:'Make three round trips to the bowl, returning to the starting point after every visit.', help:'Visit a mug or bowl, stop halfway, wait or return to the start.'},
};
const labels: Record<string,string> = {
  checking:'Checking your task', designing:'Designing the training run', training:'Learning the task',
  testing:'Testing in MuJoCo', ready:'Ready to try', refine:'Refine your task', running:'Live simulation',
  starting:'Starting simulation', paused:'Paused', cancelling:'Cancelling', cancelled:'Run cancelled',
  failed:'Run failed', passed:'Task completed', fault:'Simulation stopped',
  partial:'Finished with declined changes', interrupted:'Run interrupted',
};
function describe(step:string, prop:string, room?:RoomPreview) {
  if(room && step!=='home' && Object.hasOwn(room.targets,step))return 'Stop by the '+step;
  if(['cup','bowl','plate','sink'].includes(step))return 'Stop by the '+step;
  if(step.startsWith('wait')) return 'Hold for '+step.slice(4)+' s';
  if(step.startsWith('push')) return 'Slide to '+step.slice(4)+' cm';
  return step==='home'?'Return to the start':step==='halfway'?'Stop halfway':'Approach the '+prop;
}
type Job = {
  room?:Room; environment?:RoomPreview; liveId?:string; archived?:boolean;
  id:string; robot:RobotId; status:string; active:boolean; qualified:boolean; calls:number; request:string;
  frame:Frame|null; contract:{object:string;task:string;steps?:string[]}|null; version:string; example:string;
  logs:{seconds:number;message:string}[]; results:{condition:string;status:string}[];
  skill?:unknown;
};

const serviceDown='Training service unavailable. Check that it’s running on this Mac.';
/** Skill jobs carry a recorded frame that only the skill player understands; regular consumers see none. */
function separate(job:Job):Job{
  return job?.skill||job?.contract?.task==='skill'?{...job,frame:null}:job;
}
async function api<T=Job>(path:string, body?:object,liveId?:string):Promise<T> {
  const response=await fetch('/api/training'+path,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{cache:'no-store',headers:liveId?{'X-Morpheus-Run':liveId}:{}});
  if (!response.ok) {
    const data=await response.json().catch(()=>null);
    throw new Error(data?.error ?? serviceDown);
  }
  return response.json();
}

export default function Training() {
  const requested=new URLSearchParams(location.search).get('robot');
  const [room,setRoom]=useState<Room>(initialRoom);
  const kitchen=room==='kitchen', custom=room==='custom';
  const [preview,setPreview]=useState<RoomPreview>();
  const [source,setSource]=useState<object>();
  const [scan,setScan]=useState<ScanSource>();
  const [showScan,setShowScan]=useState(true);
  const [scanFailed,setScanFailed]=useState(false);
  const [importing,setImporting]=useState(false);
  const file=useRef<HTMLInputElement>(null);
  const [draft]=useState(()=>kitchen?readCameraDraft():null);
  const initial:RobotId=draft?.robot??(requested==='g1'||requested==='go2'||(requested==='stretch'&&!custom)?requested:room==='lab'?'stretch':'g1');
  const [robot, setRobot]=useState<RobotId>(initial);
  const [task,setTask]=useState(draft?.task??(custom?'':kitchen?kitchenExamples[initial]:robots[initial].example));
  const [cameraPlan,setCameraPlan]=useState<CameraPlan|null>(draft?.plan??null);
  const [cameraError,setCameraError]=useState('');
  const [interpreting,setInterpreting]=useState(false);
  const [loaded,setLoaded]=useState<{robot:RobotId;map:KitchenMap}|null>(null);
  const [focus,setFocus]=useState('bowl');
  const [inspecting,setInspecting]=useState(false);
  const autoPlay=useRef(false);
  const map=kitchen&&loaded?.robot===robot?loaded.map:undefined;
  const example=(r:RobotId)=>custom?preview?.example??'':kitchen?kitchenExamples[r]:robots[r].example;
  const [rate,setRate]=useState(1);
  const [change,setChange]=useState('');
  const [skillPlay,setSkillPlay]=useState<{time:number;phase:string;playing:boolean}>({time:0,phase:'',playing:false});
  const [replaying,setReplaying]=useState(false);
  const [restart,setRestart]=useState(0);
  const replayed=useRef(false);
  const [robotMode,setRobotMode]=useState<'model'|'proxy'|null>(null);
  const skillTick=useRef<(time:number,phase:string,playing:boolean)=>void>(()=>{});
  skillTick.current=(time,phase,playing)=>setSkillPlay(prev=>
    prev.playing===playing&&prev.phase===phase&&Math.abs(prev.time-time)<.05?prev:{time,phase,playing});
  // A finished proxy run keeps its disclosure until the next skill is cleared.
  const skillModeTick=useRef((mode:'model'|'proxy')=>setRobotMode(mode));
  const [job,setJob]=useState<Job|null>(null);
  const [busy,setBusy]=useState(false);
  const [error,setError]=useState('');
  const [sceneError,setSceneError]=useState('');
  const host=useRef<HTMLDivElement>(null);
  const stage=useRef<ReturnType<typeof trainingScene>|null>(null);
  const log=useRef<HTMLOListElement>(null);
  const status=job?.status ?? 'idle';
  const live=status==='running'||status==='paused';
  const locked=busy||importing||!!job?.active;
  const prop=job?.contract?.object ?? (robot!=='stretch' && /mug/i.test(task)?'mug':'bowl');
  const last=job?.logs.at(-1)?.message;
  const id=job?.id;
  useEffect(()=>{
    if(draft)return;
    const url=new URL(location.href);
    const selected=url.searchParams.get('run');
    const saved=selected && /^[a-f0-9]{24}$/.test(selected)?selected:requested?null:sessionStorage.getItem(roomKey[initialRoom]);
    if (!saved) {
      const local=custom?roomDraft():null;
      if(local?.raw)void importRoom(local.raw,initial);
      return;
    }
    setBusy(true);
    api('/'+saved).then(data=>{
      if(String(data.robot)==='so101'){location.replace('/?view=train&robot=so101&run='+saved);return;}
      if(data.room==='custom'){
        if(!data.environment)throw new Error('The saved run has no room preview. Import its JSON again.');
        const local=roomDraft();
        setSource(local?.revision===data.environment.revision?local.raw:undefined);
        setPreview(data.environment);setFocus('home');
      }
      setRoom(data.room??'lab');setJob(separate(data));setRobot(data.robot);setTask(data.request);
    }).catch(e=>{sessionStorage.removeItem(roomKey[initialRoom]);setError(e.message);}).finally(()=>setBusy(false));
  },[]);
  useEffect(()=>{
    if (!id || !job?.active || busy) return;
    let closed=false, timer=0;
    async function poll() {
      try {
        const next=await api('/'+id,undefined,job?.liveId);
        if(!closed) {setJob(separate(next));setError(e=>e.startsWith('Reconnecting')?'':e);}
      } catch {
        if(!closed) setError('Reconnecting to the training service…');
      }
      if(!closed) timer=window.setTimeout(poll,live?40:scan?120:350);
    }
    void poll();
    return ()=>{closed=true;window.clearTimeout(timer);};
  },[id,live,job?.active,job?.liveId,busy,scan]);
  useEffect(()=>{
    if(!kitchen)return;
    const controller=new AbortController();
    setSceneError('');
    fetch('/api/training/kitchen/'+robot,{signal:controller.signal}).then(async r=>{
      if(!r.ok) throw new Error('Kitchen map unavailable. Check the scan and training service.');
      const data=await r.json();
      if(!controller.signal.aborted)setLoaded({robot,map:data});
    }).catch(e=>{if(!controller.signal.aborted)setSceneError(e.message);});
    return ()=>controller.abort();
  },[kitchen,robot]);
  useEffect(()=>{
    if((kitchen&&!map)||(custom&&!preview))return;
    setSceneError('');
    setScanFailed(false);
    const scene=trainingScene(host.current!,robot,prop,setSceneError,map,preview,scan,()=>{
      setScanFailed(true);setShowScan(false);
    });
    stage.current=scene;
    return ()=>{scene.dispose();stage.current=null;};
  },[robot,room==='lab'?prop:null,map,preview,room,scan]);
  useEffect(()=>{stage.current?.setScan(showScan);},[showScan,scan,robot,preview]);
  useEffect(()=>{stage.current?.update(job?.frame??null);},[job?.frame,robot,prop,id,map,preview]);
  useEffect(()=>{if(!job?.frame)stage.current?.highlight(focus);},[focus,map,preview,job?.frame]);
  useEffect(()=>{if(log.current) log.current.scrollTop=log.current.scrollHeight;},[job?.logs.length]);
  function clear() {
    autoPlay.current=false;
    if(location.search.includes('run=')) history.replaceState(null,'',trainingUrl(room,robot));
    setJob(null); setError('');setChange('');setCameraPlan(null);setCameraError('');
    sessionStorage.removeItem(roomKey[room]);
  }
  async function importRoom(input:File|object, nextRobot:RobotId, nextScan?:ScanSource) {
    if(locked)return;
    setImporting(true);setError('');
    const walker=nextRobot==='stretch'?'g1':nextRobot;
    try{
      if(input instanceof File && input.size>32768)throw new Error('Choose a room JSON file up to 32 KiB.');
      const raw=input instanceof File?JSON.parse(await input.text()):input;
      if(!raw||typeof raw!=='object'||Array.isArray(raw))throw new Error('Choose a JSON room description.');
      const data=await api<RoomPreview>('/environment',{robot:walker,environment:raw});
      if(!data?.revision || !data.targets || !Array.isArray(data.boxes))throw new Error('The room preview is missing geometry.');
      clear();
      sessionStorage.removeItem(roomKey.custom);
      try{sessionStorage.setItem(draftKey,JSON.stringify({revision:data.revision,raw}));}
      catch{setError('Room loaded. Import it again after reloading this tab.');}
      history.replaceState(null,'',trainingUrl('custom',walker));
      setRoom('custom');setPreview(data);setSource(raw);setRobot(walker);
      setScan(nextScan);setShowScan(true);
      setTask(data.example);setFocus('home');setInspecting(false);setRate(1);
    }catch(e){
      setError(e instanceof SyntaxError?'Invalid JSON. Check the file and try again.':(e as Error).message);
    }finally{setImporting(false);}
  }
  async function checkCameraTask(useOpenAI=false) {
    if(locked||!kitchen||(robot!=='g1'&&robot!=='go2'))return;
    setBusy(true);setInterpreting(useOpenAI);setCameraError('');setCameraPlan(null);
    try {setCameraPlan(await previewCameraTask(robot,task,useOpenAI));}
    catch(e) {setCameraError((e as Error).message);}
    finally {setBusy(false);setInterpreting(false);}
  }
  function openCameraPreview() {
    if(!cameraPlan||locked||(robot!=='g1'&&robot!=='go2'))return;
    try {openCameraTask(robot,task,cameraPlan);}
    catch {setCameraError('Allow this tab to store the draft before opening the camera.');}
  }
  async function send(text?:string) {
    if(busy||importing||(!text&&custom&&!source)) return;
    setBusy(true);setError('');
    if(room!=='lab'&&(!text||text==='start')){setInspecting(false);stage.current?.reset();}
    if(!text){setCameraPlan(null);setCameraError('');}
    try {
      const next=text?await api('/'+id,{text,rate,liveId:job?.liveId}):await api('',{robot,task,room,environment:source});
      autoPlay.current=room!=='lab'&&!text;
      setJob(separate(next));sessionStorage.setItem(roomKey[room],next.id);history.replaceState(null,'',trainingUrl(room,robot)+'&run='+next.id);
      // A pause/nudge response can arrive after the next instruction was typed.
      setChange(current=>!text||text==='start'||current===text?'':current);
    } catch(e) {setError((e as Error).message);}
    finally {setBusy(false);}
  }
  useEffect(()=>{
    if(autoPlay.current&&!busy&&status==='ready'&&!job?.active&&job?.qualified){
      autoPlay.current=false;
      void send('start');
    }
  },[status,job?.active,busy,job?.qualified]);
  const destination=job?.frame?.destination;
  const target=destination?.startsWith('push')?'bowl':destination??focus;
  const learning=job?.logs.filter(entry=>/^(Native )?PPO /.test(entry.message)).at(-1)?.message.split(' · ')[0];
  const measured=job?.logs.filter(entry=>entry.message.startsWith('Student learned')).at(-1)?.message.split('error ')[1];
  const selected=inspecting?focus:target;
  const item=map?.items[selected];
  const xy=custom?(job?.frame?.base??[0,0]):job?.frame?.xy??map?.origin;
  const tooLong=Array.from(task).length>4096;
  const changeTooLong=Array.from(change).length>120;
  const done=status==='training'||status==='testing'?0:job?.frame?.completed?.length??0;
  const canPlay=job?.qualified && !job.active && !job.archived && status!=='cancelled';
  // Autonomous G1 skill: the poll returns job.skill once the pipeline has a trajectory.
  // The full trajectory arrives with the final pass; it is replayed locally and never starts a live run.
  const skillData=useMemo(()=>parseSkill(job?.skill),[job?.skill]);
  const skillTask=room==='kitchen'&&robot==='g1'&&(job?!!job.skill||job.contract?.task==='skill':isSkillTask(room,robot,task));
  const verified=skillReplayable(skillData)&&status==='passed';
  const replay=verified?skillData:null;
  const place=(skillData?.destination??skillDestination(job?.request??task)??'oven').toLowerCase(), stages=skillStageLabels(place);
  const playVerified=replaying&&verified;
  const skillTime=replay?skillPlay.time:0, skillEnded=!!replay&&!skillPlay.playing&&skillTime>=skillDuration(replay)-.05;
  const skillFrame:SkillFrame|null|undefined=replay?replay.frames[replay.frames.length-1]:undefined;
  // Height and distance describe the frame on screen, not the end of the recording.
  const skillNow=replay?sampleSkill(replay.frames,skillTime)??skillFrame:undefined;
  const skillStep=replay?skillStage(skillEnded?skillFrame:replay.frames.find(f=>f.time>=skillTime)??skillFrame,replay,skillEnded):0;
  const series=skillSeries(skillData), trials=skillTrials(skillData), limit=skillLimit(skillData);
  const checks=skillValidations(skillData);
  useEffect(()=>{
    // A verified native trajectory plays by itself, once.
    if(verified&&!replayed.current){replayed.current=true;setReplaying(true);}
    if(!verified){replayed.current=false;setReplaying(false);}
  },[verified]);
  useEffect(()=>{
    stage.current?.setSkill(replay,{playing:playVerified,rate,restart,onTick:skillTick.current,onMode:skillModeTick.current});
  },[replay,playVerified,rate,restart,robot,room==='lab'?prop:null,map,preview,room,scan]);
  const idle=!job, needsRoom=custom&&!preview;
  const useExample=(text:string)=>{clear();setTask(text);};
  const suggestions:[string,string][]=needsRoom||custom&&!source?[]:kitchen&&robot!=='stretch'?[
    ['Visit the mapped stops',example(robot)],['Follow a moving object',cameraTaskExample],['Two objects',twoTargetExample],
    ...(robot==='g1'?[['Pick up the bowl',skillExample] as [string,string]]:[])]:example(robot)?[[custom?'Suggested route':'Suggested task',example(robot)]]:[];
  const blocker=needsRoom?'Import a scan or a room file to start.':custom&&!source?'Import this room again to edit the task or retrain.'
    :!task.trim()?'Type a task or pick an example.':kitchen&&!map&&!sceneError?'Loading the kitchen map…':'';
  const showTrain=!job?.active&&!canPlay;
  const changeForm=live&&<form className="train-change" onSubmit={e=>{e.preventDefault();void send(change);}}>
    <label htmlFor="change">Change the run while it moves</label>
    <div className="row"><input id="change" className="grow" value={change} aria-invalid={changeTooLong} placeholder="Try “slow down”" onChange={e=>setChange(e.target.value)}/>
      <button type="submit" className="primary icon" disabled={!change.trim()||busy||changeTooLong} aria-label="Send change"><ArrowUp size={18}/></button></div>
    {changeTooLong && <p role="alert">Keep changes to 120 characters.</p>}
    <p className="hint">Try “{robot==='stretch'?'push it farther':room!=='lab'?'slow down':'stop farther away'}”, “pause” or “normal speed”.</p>
  </form>;
  return <Shell section={needsRoom?'space':'teach'} page={needsRoom?'scan':'train'} title={needsRoom?'Import a scan':'Walk a route'} className={'train '+room}
    next={status==='passed'?{label:'Discover a hand skill',href:'/?view=discover'}:undefined}>
    <div className="studio">
      <section className="panel train-controls" aria-label="Task and result">
        <div className="panel-body">
          {!idle&&<h1 className="sr-only">Walk a route</h1>}
          {idle&&<div className="panel-head"><h1>{needsRoom?'Import a scan of your room':custom?preview?.name??'Imported room':'Walk a route'}</h1>
            <p>{needsRoom?'Bring a 3D scan from your phone. Morpheus finds the floor and the obstacles, then a robot can practise there.':custom?'Teach the G1 or Go2 to visit stops along the route in your room.':kitchen?'Teach a robot to visit places in the kitchen, or check a task that follows a moving object.':'Give a robot a task in an open practice area, then test how it handles a change.'}</p></div>}
          {error && (error===serviceDown?<Offline onRetry={()=>location.reload()}/>:<p role="alert">{error}</p>)}
          {skillTask && job && <section className="progress skill section" id="skill-panel" aria-label="Supported pick-up skill">
            <h2 role="status" id="skill-status">{skillTitles[status]??labels[status]}</h2>
            <p className="skill-request">{skillData?.reused?'The supported G1 with torso-mounted Cartesian gripper starts from previously fitted grasp parameters and checks them again in MuJoCo.':'MuJoCo fits grasp parameters for a supported G1 with torso-mounted Cartesian gripper.'}</p>
            {skillData?<>
              <ol className="steps" aria-label="Pick-up stages">{stages.map(([id,label],i)=>
                <li key={id} aria-current={i===skillStep&&!(verified&&i===3)?'step':undefined} className={i<skillStep||verified&&i===3?'verified':''}>
                  {i<skillStep||verified&&i===3?<Check size={15} aria-label="Verified"/>:<span>{i+1}</span>}{label}
                </li>)}</ol>
              <div className="skill-trials stack" id="skill-trials" role="status">
                <progress max={limit??Math.max(1,trials.total)} value={Math.min(trials.total,limit??trials.total)} aria-label="Grasp parameter trials"/>
                <span>{limit?`${trials.total} of ${limit} parameter sets tried`:`${trials.total} parameter sets tried`} · {trials.passed} {trials.passed===1?'set':'sets'} placed the bowl</span>
              </div>
              {checks.length>0&&<ul className="checks skill-checks" aria-label="Held-out starting positions">{checks.map((ok,i)=>
                <li key={i} className={ok?'passed':'failed'}>{ok?<Check size={13} aria-label="Placed"/>:<X size={13} aria-label="Missed"/>}Held-out start {i+1}</li>)}</ul>}
              {status==='failed'&&skillData.reason&&<p role="alert">{skillData.reason}</p>}
              {series&&<figure className="skill-chart"><svg viewBox="0 0 220 44" preserveAspectRatio="none" role="img" aria-label={`${curveName[series.key]??series.key} per trial`}>
                <polyline fill="none" stroke="var(--tape)" strokeWidth="2" strokeLinejoin="round" vectorEffect="non-scaling-stroke" points={series.values.length>1?series.values.map((v,i)=>
                  `${(i/(series.values.length-1)*220).toFixed(1)},${(40-(v-Math.min(...series.values))/(Math.max(...series.values)-Math.min(...series.values)||1)*36).toFixed(1)}`).join(' '):'0,40 220,40'}/>
              </svg><figcaption className="hint">{curveName[series.key]??series.key} per trial · latest {series.values.at(-1)!.toFixed(3)}</figcaption></figure>}
              <dl className="facts skill-metrics">{Object.entries(skillData.metrics??{}).map(shown).filter((row):row is [string,string]=>!!row).slice(0,8).map(([name,text])=>
                <div key={name}><dt>{metricName[name]??name}</dt><dd>{text}</dd></div>)}</dl>
              <Fold title="Fitted grasp parameters">
                <dl className="facts skill-metrics">{Object.entries(skillData.params??{}).map(shown).filter((row):row is [string,string]=>!!row).map(([name,text])=>
                  <div key={name}><dt>{metricName[name]??name}</dt><dd>{text}</dd></div>)}</dl>
              </Fold>
              <p className="hint skill-assumptions">{robotMode==='proxy'?'Simulation assumptions: this older recording uses a G1-sized proxy without link meshes.':'Simulation assumptions: supported G1 with torso-mounted Cartesian gripper; walking balance is not simulated.'} The bowl lands on the {place} surface — no door or lid is opened. Recorded MuJoCo trajectory at 20 Hz, not real-robot data.</p>
            </>:<p>{skillTitles[status]??labels[status]} · the recorded trajectory is sent once the task passes.</p>}
          </section>}
          {job && <section className="progress section">
            <h2 role="status"><span className="dot" data-tone={job.active?'live':status==='passed'||status==='ready'?'ok':['failed','fault'].includes(status)?'bad':'warn'}/>{labels[status]}</h2>
            <p>{job.qualified?'4 of 4 training checks passed. ':''}{live?'Try a nudge or type a change.':status==='ready'?'Start the run to intervene.':status==='refine'?'':last}</p>
            {status==='refine' && <div className="refine stack" role="status"><p role="alert">{last}</p>
              <button type="button" onClick={()=>useExample(example(robot))}>Use suggested task</button></div>}
            {job.results.length>0 && <div className="checks">{job.results.map(r=><span key={r.condition} className={r.status}>{r.status==='passed'?<Check size={14} aria-label="Passed"/>:<X size={14} aria-label="Failed"/>}{r.condition}</span>)}</div>}
            {(map||preview)&&measured&&<p className="hint learned">{learning} · Training error {measured}</p>}
            {job.archived && <p className="hint">Saved report only. Train again to start a new simulation.</p>}
            {job.contract?.steps && <ol className="steps" aria-label="Ordered task">
              {job.contract.steps.map((step,i)=><li key={i} aria-current={live&&i===done?'step':undefined} className={i<done?'verified':''}>
                {i<done?<Check size={15} aria-label="Verified"/>:<span>{i+1}</span>}{describe(step,prop,preview)}
              </li>)}
            </ol>}
            <details className="fold" open={!live&&job.active}><summary>Activity<small>{job.calls} model calls</small></summary>
              <ol ref={log} className="train-log">{job.logs.map((entry,i)=><li key={i}><time>{entry.seconds.toFixed(1)}s</time>{entry.message}</li>)}</ol>
            </details>
          </section>}
          <div className="section">
            {!idle&&<h2>Task</h2>}
            <nav className="seg room-switch" aria-label="Training environment">
              <a href={trainingUrl('kitchen')} aria-current={kitchen?'page':undefined}>Rustic kitchen</a>
              <a href={trainingUrl('lab',custom?robot:undefined)} aria-current={room==='lab'?'page':undefined}>Practice area</a>
              <a href={trainingUrl('custom')} aria-current={custom?'page':undefined}>My room</a>
            </nav>
            {!kitchen&&<div className={needsRoom?'':'train-import'}>
              <ScanImport disabled={locked} onReady={(raw,visual)=>void importRoom(raw,robot,visual)}/>
              <div className="row"><button type="button" className="link" disabled={locked} onClick={()=>file.current?.click()}>
                <Upload size={14} aria-hidden="true"/>{importing?'Checking room…':'Import room'}</button>
                <small>Room JSON up to 32 KiB · <a href="/rooms/studio.json" download>Download example</a>{robot==='stretch'&&' · Import switches to G1'}</small></div>
              <input type="file" id="room-file" aria-label="Import room JSON" ref={file} disabled={locked}
                accept=".json,application/json" onChange={e=>{
                  const upload=e.currentTarget.files?.[0];
                  e.currentTarget.value='';
                  if(upload)void importRoom(upload,robot);
                }}/>
              {custom&&preview&&!source&&<p role="status">Import this room again to edit the task or retrain.</p>}
              {preview?.goals&&!scan&&<p className="hint">Physics view restored. Reopen your scan to see its original appearance.</p>}
            </div>}
          </div>
          <form id="train-form" className="section" hidden={needsRoom} onSubmit={e=>{e.preventDefault();void send();}}>
            <div className="field"><div className="between"><label htmlFor="robot">Robot</label><a className="hint" href="/?view=robots">See them in 3D</a></div>
              <ReuiSelect id="robot" disabled={locked||(custom&&!source)} value={robot} onChange={e=>{
                if(e.target.value==='so101'){location.assign('/?view=train&robot=so101');return;}
                const value=e.target.value as RobotId;
                if(custom&&source){void importRoom(source,value,scan);return;}
                clear();setRobot(value);setTask(example(value));setFocus('bowl');
              }}>{Object.entries(robots).filter(([key])=>!custom||key!=='stretch').map(([key,r])=><option key={key} value={key}>{r.name}</option>)}{!custom&&<option value="so101">SO-101 · Tabletop</option>}</ReuiSelect></div>
            <div className="field"><label htmlFor="task">What should it do?</label>
              <textarea id="task" rows={3} aria-invalid={tooLong} disabled={locked||(custom&&!source)} value={task}
                onChange={e=>{if(job)clear();setCameraPlan(null);setCameraError('');setTask(e.target.value);}}/>
              <small>{custom?'Visit a named stop, wait 1–5 seconds or return home.':kitchen&&robot!=='stretch'?'Use mapped stops, or check a camera-guided task with a floor object.':robots[robot].help} Up to 12 steps.</small></div>
            {tooLong && <p role="alert">Your full text is still here. Shorten it to 4,096 characters to train.</p>}
            {suggestions.length>0&&!locked&&<ul className="chips" aria-label="Suggested tasks">{suggestions.map(([name,text])=><li key={name}><button type="button" title={text} aria-pressed={text===task} onClick={()=>useExample(text)}>{name}</button></li>)}</ul>}
            {kitchen&&robot!=='stretch'&&<Fold title="Use the robot’s camera instead" open={!!cameraPlan||!!cameraError||task===cameraTaskExample||task===twoTargetExample||undefined}>
              <p className="hint">For something that moves, check that the task can be followed by camera, then open the first-person view.</p>
              <div className="row">
                <button type="button" className="grow" disabled={locked||tooLong||!task.trim()} onClick={()=>void checkCameraTask()}>Check camera-guided task</button>
                <button type="button" className="grow" disabled={locked||tooLong||!task.trim()} onClick={()=>void checkCameraTask(true)}>Interpret with OpenAI</button>
              </div>
              <p className="hint">Interpretation may send this task text to OpenAI for up to two calls.</p>
              {interpreting&&<p role="status">Interpreting and checking the task…</p>}
              {cameraError&&<p role="alert">{cameraError}</p>}
              {cameraPlan&&<section className="stack" aria-label="Camera task preview">
                <h2>Camera task preview</h2>
                {cameraPlan.runTask&&<p>Review the interpreted steps against your original request before opening the camera.</p>}
                {Object.entries(cameraPlan.targets??{[cameraPlan.target]:cameraPlan.targetRange}).map(([name,range])=>
                  <p key={name}>Show the {name} between {range[0].toFixed(2)} and {range[1].toFixed(2)} m along the aisle.</p>)}
                {cameraPlan.target.toLowerCase()!=='second selected object'&&
                  Object.keys(cameraPlan.targets??{}).some(name=>name.toLowerCase()==='second selected object')&&
                  <p>You can teach the second selected object when the robot reaches its step. Choose <strong>Teach the second object later</strong> in the camera view.</p>}
                <p>The robot checks each target and its route before approaching.</p>
                <ol className="steps">{cameraPlan.instructions.map((instruction,i)=><li key={i}>
                  <span aria-hidden="true">{i+1}</span><span>{instruction}</span>
                </li>)}</ol>
                <button className="primary" type="button" disabled={locked} onClick={openCameraPreview}>Open first-person view</button>
              </section>}
            </Fold>}
          </form>
          {map && <div className="room-items section">
            <h3>Places mapped in this scan</h3>
            <div className="chips">{Object.keys(map.items).map(name=><button type="button" key={name} aria-pressed={selected===name}
              disabled={locked} onClick={()=>{setFocus(name);setInspecting(true);stage.current?.inspect(name);}}>{name}</button>)}</div>
            <p className="hint">{item?item.source+(item.confidence?' · '+Math.round(item.confidence*100)+'% confidence':'')+' · '+item.position.slice(0,2).map(n=>n.toFixed(2)).join(', ')+' m':'Starting point'} · Estimated scale</p>
          </div>}
          {preview&&<div className="room-items section">
            {scanFailed&&<p role="status">The original scan could not render. You can still train in the physics view.</p>}
            {scan&&!scanFailed&&<div className="seg" aria-label="Room display" role="group">
              <button type="button" aria-pressed={showScan} onClick={()=>setShowScan(true)}>Original scan</button>
              <button type="button" aria-pressed={!showScan} onClick={()=>setShowScan(false)}>Physics</button>
            </div>}
            <h3>{preview.goals?'Route distance from start':'Stops from the starting point'}</h3>
            <div className="chips">{Object.entries(preview.targets).sort((a,b)=>a[1]-b[1]).map(([name,x])=>
              <button type="button" key={name} aria-pressed={selected===name} disabled={locked}
                onClick={()=>{setFocus(name);setInspecting(true);stage.current?.inspect(name);}}>
                {name} · {x.toFixed(2)} m
              </button>)}</div>
            {scan&&showScan?<p className="hint">The gold line shows the planned route. Switch to Physics to inspect obstacles and unmapped areas.</p>:
              <p className="hint room-key"><span>Obstacle</span><span>Unknown area</span><span>Stop</span></p>}
          </div>}
          <p className="hint">{!needsRoom&&!job && <>Runs locally in MuJoCo. {custom?'Imported rooms use local commands without model calls.':(kitchen&&robot!=='stretch'?'Camera-guided tasks use local simulation. Mapped training':'Training')+' uses up to 9 OpenAI calls and 2 training attempts.'} </>}
            {custom?'Imported collision geometry · Coordinates relative to the robot’s start · Simulation only':<>
            {kitchen&&<>World Labs · Rustic kitchen · Estimated dimensions · Saved scan detections and simulator pose. </>}Object adapted from <a href="https://huggingface.co/datasets/nvidia/simready-assets">NVIDIA SimReady Assets</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a> · Estimated mass and friction</>}</p>
        </div>
        {!needsRoom&&<div className="panel-foot">
          {changeForm}
          {showTrain&&blocker&&<p className="hint">{blocker}</p>}
          {showTrain && <button className="primary wide" form="train-form" disabled={locked||tooLong||!task.trim()||(kitchen&&(!map||!!sceneError))||(custom&&(!source||!!sceneError))} type="submit">{room!=='lab'?(cameraPlan?'Train from mapped stops':'Train and watch'):'Train in simulation'}</button>}
          {canPlay && <div className="row">
            {!skillTask&&<button className="primary grow" disabled={locked} onClick={()=>void send('start')}><Play size={16} aria-hidden="true"/>{status==='ready'?'Start live run':'Run again'}</button>}
            <button className={skillTask?'grow':''} disabled={locked||(custom&&!source)} onClick={()=>void send()}>Retrain</button>
            <div className="train-rate"><ReuiSelect id="rate" aria-label="Simulation speed" value={rate} onChange={e=>setRate(Number(e.target.value))}>
              <option value={1}>Real time</option><option value={.5}>Half speed</option><option value={.25}>Quarter speed</option>
            </ReuiSelect></div></div>}
          {job?.active && <div className="row">
            {live && <><button className="grow" disabled={busy} onClick={()=>void send(status==='paused'?'resume':'pause')}>{status==='paused'?<Play size={15} aria-hidden="true"/>:<Pause size={15} aria-hidden="true"/>}{status==='paused'?'Resume':'Pause'}</button>
            <button className="grow" disabled={busy} onClick={()=>void send('nudge')}><Hand size={15} aria-hidden="true"/>Nudge {robot==='stretch'?'bowl':'robot'}</button></>}
            <button className={live?'':'grow'} disabled={busy||status==='cancelling'} onClick={()=>void send('cancel')}><Square size={13} aria-hidden="true"/>Cancel</button>
          </div>}
        </div>}
      </section>
      <section className="train-main" aria-label="Robot simulation">
        <div className="stage train-view">
          <div className="train-canvas" ref={host}/>
          <div className="stage-top"><span className="tape">Simulation</span>
            <span className="float">{live&&<span className="dot" data-tone="live"/>} {live && job?.frame?.action && job?.contract?.steps?
            Math.min(done+1,job.contract.steps.length)+' / '+job.contract.steps.length+' · '+describe(job.frame.action,prop,preview):
            verified?'Recorded trajectory':job?.active||job?.frame?labels[status]:custom?preview?'Room preview':'Import a room to start':kitchen?'Kitchen preview':'Scene preview'}</span>
            <button className="icon push" title="Reset view" aria-label="Reset view" onClick={()=>{setInspecting(false);stage.current?.reset();stage.current?.highlight(target);}}><RotateCcw size={16}/></button></div>
          {needsRoom&&<div className="stage-message"><Upload size={30} aria-hidden="true"/><p>Your room appears here once you choose a scan.</p></div>}
          {(map||preview)&&job?.active&&!live&&!skillData&&<div className="stage-message"><p className="float room-learning" role="status">
            {status==='testing'?'Testing the route · '+job.results.length+' of 4 checks finished':
              status==='training'&&preview?.goals&&job.frame?'Training in MuJoCo · Accelerated trial':
              status==='training'?learning??'Learning from simulated movements':last}
          </p></div>}
          {sceneError && <div className="stage-message"><p className="scene-error" role="alert">{sceneError}</p></div>}
          <div className="stage-bottom">
            {(map||preview)&&xy&&!skillData&&<div className="float room-position" aria-label="Robot position">
              <span>{robots[robot].name} · X {xy[0].toFixed(2)} · Y {xy[1].toFixed(2)} m</span>
              {job?.frame&&<span> · {job.frame.destination?.startsWith('push')?'Bowl':target==='home'?'Start':target}</span>}
            </div>}
            <div className="float view-bottom"><span>{job?.frame?
              `${job.frame.time.toFixed(1)} s · ${Math.round(job.frame.error*100)} cm from ${job.frame.action==='home'?'start':'target'}`:'Drag to orbit · Scroll to zoom'}</span>
              <span> · {job?.version?'MuJoCo '+job.version:'Simulation only'}</span></div>
          </div>
        </div>
        {skillData&&<div className="player skill-bar" role="group" aria-label="Recorded trajectory">
          {verified&&<>
            <button type="button" id="skill-play" className="primary" aria-pressed={playVerified&&!skillEnded} aria-describedby="skill-phase"
              aria-label={playVerified&&!skillEnded?'Pause the recorded trajectory':skillEnded?'Replay the recorded trajectory':'Play the recorded trajectory'}
              onClick={()=>{if(skillEnded)setRestart(n=>n+1);setReplaying(skillEnded?true:!playVerified);}}>
              {playVerified&&!skillEnded?<Pause size={15}/>:<Play size={15}/>}{playVerified&&!skillEnded?'Pause':skillEnded?'Play again':'Play'}</button>
            <button type="button" id="skill-replay" onClick={()=>{setRestart(n=>n+1);setReplaying(true);}}><RotateCcw size={15}/>Replay</button></>}
          <div className="skill-phase" role="status"><strong id="skill-phase" aria-live="polite">{verified?'Verified trajectory · ':'Fitting · '}{robotMode==='proxy'?'G1-sized proxy · ':''}{skillPhaseLabel(skillPlay.phase,replay?stages[skillStep][1]:'testing grasp parameters',place)}</strong>
            <small>Bowl {skillNow?`${skillNow.bowl[2].toFixed(2)} m high · ${Math.hypot(skillNow.bowl[0]-skillData.target[0],skillNow.bowl[1]-skillData.target[1]).toFixed(2)} m from the ${place}`:''}</small>
            {verified&&<progress id="skill-progress" max={skillDuration(replay!)} value={skillTime} aria-label="Trajectory time"/>}</div>
          {verified&&<>
            <output id="skill-time">{skillTime.toFixed(1)} / {skillDuration(replay!).toFixed(1)} s</output>
            <button type="button" id="skill-bowl-view" onClick={()=>stage.current?.skillView('bowl')}>Bowl view</button>
            <button type="button" id="skill-oven-view" onClick={()=>stage.current?.skillView('oven')}>{place==='oven'?'Oven':'Landing'} view</button>
          </>}
        </div>}
      </section>
    </div>
  </Shell>;
}
