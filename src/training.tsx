import {ReuiSelect} from './reui-dropdown';
import React, { useEffect, useMemo, useRef, useState } from 'react';
import { ArrowLeft, ArrowUp, Check, Pause, Play, RotateCcw, Hand, Square, Upload, X } from 'lucide-react';
import { Brand } from './brand';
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

/** Skill jobs carry a recorded frame that only the skill player understands; regular consumers see none. */
function separate(job:Job):Job{
  return job?.skill||job?.contract?.task==='skill'?{...job,frame:null}:job;
}
async function api<T=Job>(path:string, body?:object,liveId?:string):Promise<T> {
  const response=await fetch('/api/training'+path,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{cache:'no-store',headers:liveId?{'X-Morpheus-Run':liveId}:{}});
  if (!response.ok) {
    const data=await response.json().catch(()=>null);
    throw new Error(data?.error ?? 'Training service unavailable. Check that it’s running on this Mac.');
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
    document.title='Train a robot · Morpheus';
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
  return <main className={'train '+room}>
    <header><a href="/" aria-label="Morpheus home"><Brand/></a><a href="/?view=discover&room=kitchen">Discover skills ↗</a><a href="/"><ArrowLeft size={16}/>Back to rooms</a></header>
    <div className="train-body">
      <section className="train-controls">
        <h1>{custom?preview?.name??'Imported room':kitchen?'Rustic kitchen':'Train a robot'}</h1>
        <p>{custom?'Train G1 or Go2 to visit stops along the route in your room.':kitchen?'Train using mapped stops or check a task that follows a moving object.':'Give your robot a task, then test how it handles a change.'}</p>
        <nav className="room-switch" aria-label="Training environment">
          <a href={trainingUrl('kitchen')} aria-current={kitchen?'page':undefined}>Rustic kitchen</a>
          <a href={trainingUrl('lab',custom?robot:undefined)} aria-current={room==='lab'?'page':undefined}>Practice area</a>
          {kitchen&&<a href={trainingUrl('lab',robot==='stretch'?'g1':robot)}>Import scan</a>}
          {!kitchen&&<button type="button" disabled={locked} onClick={()=>file.current?.click()}>
            <Upload size={14}/>{importing?'Checking room…':'Import room'}
          </button>}
        </nav>
        {!kitchen&&<>
          <ScanImport disabled={locked} onReady={(raw,visual)=>void importRoom(raw,robot,visual)}/>
          <input type="file" id="room-file" aria-label="Import room JSON" ref={file} disabled={locked}
            accept=".json,application/json" onChange={e=>{
              const upload=e.currentTarget.files?.[0];
              e.currentTarget.value='';
              if(upload)void importRoom(upload,robot);
            }}/>
          <p className="hint">Room JSON up to 32 KiB · <a href="/rooms/studio.json" download>Download example</a>
            {robot==='stretch'&&' · Import switches to G1'}</p>
          {custom&&preview&&!source&&<p role="status">Import this room again to edit the task or retrain.</p>}
          {preview?.goals&&!scan&&<p className="hint">Physics view restored. Reopen your scan to see its original appearance.</p>}
        </>}
        {preview&&<div className="room-items">
          {scanFailed&&<p role="status">The original scan could not render. You can still train in the physics view.</p>}
          {scan&&!scanFailed&&<div aria-label="Room display">
            <button type="button" aria-pressed={showScan} onClick={()=>setShowScan(true)}>Original scan</button>
            <button type="button" aria-pressed={!showScan} onClick={()=>setShowScan(false)}>Physics</button>
          </div>}
          <strong>{preview.goals?'Route distance from start':'Stops from the starting point'}</strong>
          <div>{Object.entries(preview.targets).sort((a,b)=>a[1]-b[1]).map(([name,x])=>
            <button type="button" key={name} aria-pressed={selected===name} disabled={locked}
              onClick={()=>{setFocus(name);setInspecting(true);stage.current?.inspect(name);}}>
              {name} · {x.toFixed(2)} m
            </button>)}</div>
          {scan&&showScan?<p className="hint">The gold line shows the planned route. Switch to Physics to inspect obstacles and unmapped areas.</p>:
            <p className="hint room-key"><span>Obstacle</span><span>Unknown area</span><span>Stop</span></p>}
        </div>}
        {kitchen && <div className="room-switch">
          <a href={'/?view=crossing&crowd=right&scenario=case&robot='+(robot==='go2'?'go2':'g1')}>Moving obstacles ↗</a>
          <a href={'/?view=crossing&detour=right&robot='+(robot==='go2'?'go2':'g1')}>Predictive detours ↗</a>
          <a href={'/?view=crossing&robot='+(robot==='go2'?'go2':'g1')}>Avoid a moving cart ↗</a>
          <a href="/?view=vision">Track a moving object in first person ↗</a>
        </div>}
        <form onSubmit={e=>{e.preventDefault();void send();}}>
          <div style={{display:'flex',justifyContent:'space-between'}}><label htmlFor="robot">Robot</label><a href="/?view=robots" target="_blank" rel="noreferrer">3D library ↗</a></div>
          <ReuiSelect id="robot" disabled={locked||(custom&&!source)} value={robot} onChange={e=>{
            if(e.target.value==='so101'){location.assign('/?view=train&robot=so101');return;}
            const value=e.target.value as RobotId;
            if(custom&&source){void importRoom(source,value,scan);return;}
            clear();setRobot(value);setTask(example(value));setFocus('bowl');
          }}>{Object.entries(robots).filter(([key])=>!custom||key!=='stretch').map(([key,r])=><option key={key} value={key}>{r.name}</option>)}{!custom&&<option value="so101">SO-101 · Tabletop</option>}</ReuiSelect>
          <label htmlFor="task">What should it do?</label>
          <textarea id="task" rows={4} aria-invalid={tooLong} disabled={locked||(custom&&!source)} value={task}
            onChange={e=>{if(job)clear();setCameraPlan(null);setCameraError('');setTask(e.target.value);}}/>
          <p className="hint">{custom?'Visit a named stop, wait 1–5 seconds or return home.':kitchen&&robot!=='stretch'?'Use mapped stops, or check a camera-guided task with a floor object.':robots[robot].help} Up to 12 steps.</p>
          {tooLong && <p role="alert">Your full text is still here. Shorten it to 4,096 characters to train.</p>}
          {status==='refine' && <div className="refine" role="status">{last}
            <button type="button" onClick={()=>{clear();setTask(example(robot));}}>Use suggested task</button></div>}
          {!job?.active && !canPlay && <button className="primary" disabled={locked||tooLong||!task.trim()||(kitchen&&(!map||!!sceneError))||(custom&&(!source||!!sceneError))} type="submit">{room!=='lab'?(cameraPlan?'Train from mapped stops':'Train and watch'):'Train in simulation'} <ArrowUp size={18}/></button>}
          {kitchen&&robot!=='stretch'&&<div className="train-actions">
            <button type="button" disabled={locked||tooLong||!task.trim()} onClick={()=>void checkCameraTask()}>Check camera-guided task</button>
            <button type="button" disabled={locked||tooLong||!task.trim()} onClick={()=>void checkCameraTask(true)}>Interpret with OpenAI</button>
            <button type="button" disabled={locked} onClick={()=>{clear();setTask(cameraTaskExample);}}>Use a moving-object example</button>
            <button type="button" disabled={locked} onClick={()=>{clear();setTask(twoTargetExample);}}>Use a two-object example</button>
            {robot==='g1'&&<button type="button" disabled={locked} onClick={()=>{clear();setTask(skillExample);}}>Use a pick-up example</button>}
          </div>}
          {kitchen&&robot!=='stretch'&&<p className="hint">Interpretation may send this task text to OpenAI for up to two calls.</p>}
        </form>
        {interpreting&&<p role="status">Interpreting and checking the task…</p>}
        {cameraError&&<p role="alert">{cameraError}</p>}
        {cameraPlan&&<section className="progress" aria-label="Camera task preview">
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
          <div className="train-actions"><button className="primary" type="button" disabled={locked} onClick={openCameraPreview}>Open first-person view</button></div>
        </section>}
        {canPlay && <><label htmlFor="rate">Simulation speed</label>
          <ReuiSelect id="rate" value={rate} onChange={e=>setRate(Number(e.target.value))}>
            <option value={1}>Real time</option><option value={.5}>Half speed</option><option value={.25}>Quarter speed</option>
          </ReuiSelect><div className="train-actions">
          {!skillTask&&<button className="primary" disabled={locked} onClick={()=>void send('start')}><Play size={16}/>{status==='ready'?'Start live run':'Run again'}</button>}
          <button disabled={locked||(custom&&!source)} onClick={()=>void send()}>Retrain</button>
        </div></>}
        {job?.active && <div className="train-actions">
          {live && <><button disabled={busy} onClick={()=>void send(status==='paused'?'resume':'pause')}>{status==='paused'?<Play size={15}/>:<Pause size={15}/>}{status==='paused'?'Resume':'Pause'}</button>
          <button disabled={busy} onClick={()=>void send('nudge')}><Hand size={15}/>Nudge {robot==='stretch'?'bowl':'robot'}</button></>}
          <button disabled={busy||status==='cancelling'} onClick={()=>void send('cancel')}><Square size={13}/>Cancel</button>
        </div>}
        {live && <form className="train-change" onSubmit={e=>{e.preventDefault();void send(change);}}>
          <label htmlFor="change">Change the run</label>
          <div><input id="change" value={change} aria-invalid={changeTooLong} placeholder="Try “slow down”" onChange={e=>setChange(e.target.value)}/>
          <button type="submit" className="primary" disabled={!change.trim()||busy||changeTooLong} aria-label="Send change"><ArrowUp size={18}/></button></div>
          {changeTooLong && <p role="alert">Keep changes to 120 characters.</p>}
          <p className="hint">Try “{robot==='stretch'?'push it farther':room!=='lab'?'slow down':'stop farther away'}”, “pause” or “normal speed”.</p>
        </form>}
        {map && <div className="room-items">
          <strong>Mapped in this scan</strong>
          <div>{Object.keys(map.items).map(name=><button type="button" key={name} aria-pressed={selected===name}
            disabled={locked} onClick={()=>{setFocus(name);setInspecting(true);stage.current?.inspect(name);}}>{name}</button>)}</div>
          <p className="hint">{item?item.source+(item.confidence?' · '+Math.round(item.confidence*100)+'% confidence':'')+' · '+item.position.slice(0,2).map(n=>n.toFixed(2)).join(', ')+' m':'Starting point'} · Estimated scale</p>
        </div>}
        {error && <p role="alert">{error}</p>}
        {!job && <p className="hint budget">Runs locally in MuJoCo. {custom?'Imported rooms use local commands without model calls.':(kitchen&&robot!=='stretch'?'Camera-guided tasks use local simulation. Mapped training':'Training')+' uses up to 9 OpenAI calls and 2 training attempts.'}</p>}
        {skillTask && job && <section className="progress skill" id="skill-panel" aria-label="Supported pick-up skill">
          <h2 role="status" id="skill-status">{skillTitles[status]??labels[status]}</h2>
          <p className="skill-request">{skillData?.reused?'The supported G1 with torso-mounted Cartesian gripper starts from previously fitted grasp parameters and checks them again in MuJoCo.':'MuJoCo fits grasp parameters for a supported G1 with torso-mounted Cartesian gripper.'}</p>
          {skillData?<>
            <ol className="steps" aria-label="Pick-up stages">{stages.map(([id,label],i)=>
              <li key={id} aria-current={i===skillStep&&!(verified&&i===3)?'step':undefined} className={i<skillStep||verified&&i===3?'verified':''}>
                {i<skillStep||verified&&i===3?<Check size={15} aria-label="Verified"/>:<span>{i+1}</span>}{label}
              </li>)}</ol>
            <div className="skill-trials" id="skill-trials" role="status">
              <progress max={limit??Math.max(1,trials.total)} value={Math.min(trials.total,limit??trials.total)} aria-label="Grasp parameter trials"/>
              <span>{limit?`${trials.total} of ${limit} parameter sets tried`:`${trials.total} parameter sets tried`} · {trials.passed} {trials.passed===1?'set':'sets'} placed the bowl</span>
            </div>
            {checks.length>0&&<ul className="skill-checks" aria-label="Held-out starting positions">{checks.map((ok,i)=>
              <li key={i} className={ok?'passed':'failed'}>{ok?<Check size={13} aria-label="Placed"/>:<X size={13} aria-label="Missed"/>}Held-out start {i+1}</li>)}</ul>}
            {status==='failed'&&skillData.reason&&<p role="alert">{skillData.reason}</p>}
            {series&&<figure className="skill-chart"><svg viewBox="0 0 220 44" preserveAspectRatio="none" role="img" aria-label={`${curveName[series.key]??series.key} per trial`}>
              <polyline fill="none" stroke="#126047" strokeWidth="2" strokeLinejoin="round" points={series.values.length>1?series.values.map((v,i)=>
                `${(i/(series.values.length-1)*220).toFixed(1)},${(40-(v-Math.min(...series.values))/(Math.max(...series.values)-Math.min(...series.values)||1)*36).toFixed(1)}`).join(' '):'0,40 220,40'}/>
            </svg><figcaption>{curveName[series.key]??series.key} per trial · latest {series.values.at(-1)!.toFixed(3)}</figcaption></figure>}
            <dl className="skill-metrics">{Object.entries(skillData.metrics??{}).map(shown).filter((row):row is [string,string]=>!!row).slice(0,8).map(([name,text])=>
              <div key={name}><dt>{metricName[name]??name}</dt><dd>{text}</dd></div>)}</dl>
            <details><summary>Fitted grasp parameters</summary>
              <dl className="skill-metrics">{Object.entries(skillData.params??{}).map(shown).filter((row):row is [string,string]=>!!row).map(([name,text])=>
                <div key={name}><dt>{metricName[name]??name}</dt><dd>{text}</dd></div>)}</dl>
            </details>
            <p className="hint skill-assumptions">{robotMode==='proxy'?'Simulation assumptions: this older recording uses a G1-sized proxy without link meshes.':'Simulation assumptions: supported G1 with torso-mounted Cartesian gripper; walking balance is not simulated.'} The bowl lands on the {place} surface — no door or lid is opened. Recorded MuJoCo trajectory at 20 Hz, not real-robot data.</p>
          </>:<p>{skillTitles[status]??labels[status]} · the recorded trajectory is sent once the task passes.</p>}
        </section>}
        {job && <section className="progress">
          <h2 role="status">{labels[status]}</h2>
          {(map||preview)&&measured&&<p className="learned">{learning} · Training error {measured}</p>}
          <p>{job.qualified?'4 of 4 training checks passed. ':''}{live?'Try a nudge or type a change.':status==='ready'?'Start the run to intervene.':last}</p>
          {job.results.length>0 && <div className="checks">{job.results.map(r=><span key={r.condition} className={r.status}>{r.status==='passed'?<Check size={13}/>:<X size={13}/>}{r.condition}</span>)}</div>}
          {job.archived && <p>Saved report only. Train again to start a new simulation.</p>}
          {job.contract?.steps && <ol className="steps" aria-label="Ordered task">
            {job.contract.steps.map((step,i)=><li key={i} aria-current={live&&i===done?'step':undefined} className={i<done?'verified':''}>
              {i<done?<Check size={15} aria-label="Verified"/>:<span>{i+1}</span>}{describe(step,prop,preview)}
            </li>)}
          </ol>}
          <details open={!live}><summary>Activity · {job.calls} model calls</summary>
            <ol ref={log}>{job.logs.map((entry,i)=><li key={i}><time>{entry.seconds.toFixed(1)}s</time>{entry.message}</li>)}</ol>
          </details>
        </section>}
      </section>
      <section className="train-view" aria-label="Robot simulation">
        <div className="train-canvas" ref={host}/>
        <div className="view-top"><span>{live && job?.frame?.action && job?.contract?.steps?
          Math.min(done+1,job.contract.steps.length)+' / '+job.contract.steps.length+' · '+describe(job.frame.action,prop,preview):
          verified?'Recorded trajectory':job?.active||job?.frame?labels[status]:custom?preview?'Room preview':'Import a room to start':kitchen?'Kitchen preview':'Scene preview'}</span>
        <button title="Reset view" aria-label="Reset view" onClick={()=>{setInspecting(false);stage.current?.reset();stage.current?.highlight(target);}}><RotateCcw size={16}/></button></div>
        {(map||preview)&&job?.active&&!live&&!skillData&&<div className="room-learning" role="status">
          {status==='testing'?'Testing the route · '+job.results.length+' of 4 checks finished':
            status==='training'&&preview?.goals&&job.frame?'Training in MuJoCo · Accelerated trial':
            status==='training'?learning??'Learning from simulated movements':last}
        </div>}
        {skillData&&<div className="skill-bar" role="group" aria-label="Recorded trajectory">
          <div className="skill-phase" role="status"><span id="skill-phase" aria-live="polite">{verified?'Verified trajectory · ':'Fitting · '}{robotMode==='proxy'?'G1-sized proxy · ':''}{skillPhaseLabel(skillPlay.phase,replay?stages[skillStep][1]:'testing grasp parameters',place)}</span>
            <span>Bowl {skillNow?`${skillNow.bowl[2].toFixed(2)} m high · ${Math.hypot(skillNow.bowl[0]-skillData.target[0],skillNow.bowl[1]-skillData.target[1]).toFixed(2)} m from the ${place}`:''}</span></div>
          {verified&&<div className="skill-controls">
            <button type="button" id="skill-replay" onClick={()=>{setRestart(n=>n+1);setReplaying(true);}}><RotateCcw size={15}/>Replay</button>
            <button type="button" id="skill-play" className="primary" aria-pressed={playVerified&&!skillEnded} aria-describedby="skill-phase"
              aria-label={playVerified&&!skillEnded?'Pause the recorded trajectory':skillEnded?'Replay the recorded trajectory':'Play the recorded trajectory'}
              onClick={()=>{if(skillEnded)setRestart(n=>n+1);setReplaying(skillEnded?true:!playVerified);}}>
              {playVerified&&!skillEnded?<Pause size={15}/>:<Play size={15}/>}{playVerified&&!skillEnded?'Pause':skillEnded?'Play again':'Play'}</button>
            <progress id="skill-progress" max={skillDuration(replay!)} value={skillTime} aria-label="Trajectory time"/>
            <span id="skill-time">{skillTime.toFixed(1)} / {skillDuration(replay!).toFixed(1)} s</span>
            <button type="button" id="skill-bowl-view" onClick={()=>stage.current?.skillView('bowl')}>Bowl view</button>
            <button type="button" id="skill-oven-view" onClick={()=>stage.current?.skillView('oven')}>{place==='oven'?'Oven':'Landing'} view</button>
          </div>}
        </div>}
        {(map||preview)&&xy&&!skillData&&<div className="room-position" aria-label="Robot position">
          <span>{robots[robot].name} · X {xy[0].toFixed(2)} · Y {xy[1].toFixed(2)} m</span>
          {job?.frame&&<span>{job.frame.destination?.startsWith('push')?'Bowl':target==='home'?'Start':target}</span>}
        </div>}
        {sceneError && <p className="scene-error" role="alert">{sceneError}</p>}
        <div className="view-bottom"><span>{job?.frame?
          `${job.frame.time.toFixed(1)} s · ${Math.round(job.frame.error*100)} cm from ${job.frame.action==='home'?'start':'target'}`:'Drag to orbit · Scroll to zoom'}</span>
          <span>{job?.version?'MuJoCo '+job.version:'Simulation only'}</span></div>
      </section>
    </div>
    <footer>{custom?'Imported collision geometry · Coordinates relative to the robot’s start · Simulation only':<>
      {kitchen&&<>World Labs · Rustic kitchen · Estimated dimensions · Saved scan detections and simulator pose<br/></>}Object adapted from <a href="https://huggingface.co/datasets/nvidia/simready-assets">NVIDIA SimReady Assets</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a> · Estimated mass and friction</>}</footer>
  </main>;
}
