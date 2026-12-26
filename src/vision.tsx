import {ReuiSelect} from './reui-dropdown';
import React, {useEffect,useRef,useState} from 'react';
import { Eye, EyeOff, Scan } from 'lucide-react';
import { Shell } from './ui/shell';
import { cameraTaskExample, readCameraDraft } from './camera-task';
import { api, createView, type Pose } from './vision-scene';
import './vision.css';

type Detection={label:string;score:number|null;votes:number;box:number[]};
type Result={positionExchange?:boolean;lookalikeOnly?:boolean;lookalikeGap?:boolean;lookalikeProbe?:boolean;recoveryReview?:boolean;missingEye?:boolean;initialMismatch?:boolean;colorOffset?:number|null;shadowVerified?:boolean;floorChanged?:boolean;checkingObstacle?:boolean;sideBlocked?:boolean;repeatedChannel?:'rgb'|'center'|'left'|'right';interrupted:boolean;lostSight:boolean;continuityFrames:number;pose:Pose;sideOffsets?:number[];ticket:string;seq:number;state:string;reason:string;seconds:number;
  robotXY:number[];estimate:number[]|null;replans:number;goalY:number|null;standoff:number;
  detection:Detection|null;detections:Detection[];choices?:number[][];views?:number;
  taughtObjects?:number;teachingTarget?:string|null;canDeferSecond?:boolean;secondDeferred?:boolean;deferredTeaching?:boolean;selectionChanged?:boolean;
  canInspect?:boolean;alternateReview?:boolean;inspectionPending?:boolean;inspectionObstacle?:boolean;inspectionNotice?:string;
  instructions?:string[];step?:number;completed?:{step:number;time:number}[];
  routeChanges?:{step:number;cause:string;fromY:number;toY:number}[];
  operatorPaused?:boolean;routeLimit?:string|null;targetName?:string|null;targetHandoff?:boolean;cameraDirection?:"forward"|"rear";returnTarget?:string|null};
const propNames:Record<string,string>={WaterBottle:'Water bottle',Avocado:'Avocado',Lantern:'Lamp post',ToyCar:'Toy car'};
const states:Record<string,string>={
  replayed:'Camera may be frozen · motion paused',
  occluded:'Objects may overlap · motion paused',separate:'Objects overlapped · separate them to continue',review:'Check which object remains · motion paused',
  turning:'Turn the object in place',capturing:'Checking the second angle',retry:'Couldn’t confirm the same object',
  scanning:'Looking for a floor object',choosing:'Select an outlined object to follow',searching:'Looking for the target',confirming:'Checking the match',
  unverified:'Waiting for a clear depth reading',blocked:'Path blocked · motion paused',lost:'Target lost · motion paused',ambiguous:'Unclear match · leave only the original in place',stale:'Frame expired · motion paused',
  outside:'Outside the aisle · motion paused',tracking:'Following the target',passed:'Reached the stopping point',
  paused:'Paused by you',failed:'Run stopped',fault:'Simulation fault'};
async function post(route:string,data:unknown):Promise<Result>{
  const r=await fetch(api+route,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
  if(!r.headers.get('content-type')?.includes('application/json'))throw Error('Start the local camera worker and try again.');
  const body=await r.json();
  if(!r.ok)throw Error(body.error||'Camera unavailable.');
  return body;
}
export default function Vision(){
  const host=useRef<HTMLDivElement>(null),view=useRef<ReturnType<typeof createView>|null>(null),generation=useRef(0);
  const [draft]=useState(readCameraDraft);
  const [robot,setRobot]=useState<string>(draft?.robot??'g1'),[query,setQuery]=useState('avocado');
  const [task,setTask]=useState(draft?.task??''),[command,setCommand]=useState('');
  const [steps,setSteps]=useState(!!draft),kept=useRef('');
  const [commandPending,setCommandPending]=useState(false),[commandError,setCommandError]=useState('');
  const nextCommand=useRef('');
  const deferRequested=useRef(false);
  const [prop,setProp]=useState('Avocado'),[hidden,setHidden]=useState(false);
  const [firstX,setFirstX]=useState(0);
  const [y,setY]=useState(()=>{
    if(!draft)return 1;
    const [low,high]=draft.plan.targetRange;
    const suggested=low+.05<=1.55&&1.55<=high-.05?1.55:(low+high)/2;
    return Math.round(Math.max(.55,Math.min(1.95,suggested))*20)/20;
  });
  const [second,setSecond]=useState(''),[inPath,setInPath]=useState(false);
  const [third,setThird]=useState(''),[thirdY,setThirdY]=useState(.8),[thirdX,setThirdX]=useState(-.16);
  const [yaw,setYaw]=useState(0),[exposure,setExposure]=useState(0),[light,setLight]=useState(0);
  const [offset,setOffset]=useState(.14),[secondY,setSecondY]=useState(.55);
  const [example,setExample]=useState(false),[selecting,setSelecting]=useState(false);
  const [custom,setCustom]=useState(false),[customSecond,setCustomSecond]=useState(false);
  const [preview,setPreview]=useState('');
  const [first,setFirst]=useState<{image:string;box:number[];yaw:number;position:number}|null>(null);
  const lastViews=useRef(new Map<string,{image:string;box:number[]}>());
  const lesson=useRef<'example'|'pair'|'distance'>('example'),reviewFrames=useRef(0);
  const [reviewing,setReviewing]=useState(false);
  const inspectRequested=useRef(false);
  const [inspectionMessage,setInspectionMessage]=useState('');
  const [ready,setReady]=useState(false),[active,setActive]=useState(false),[error,setError]=useState('');
  const [result,setResult]=useState<Result|null>(null),[fps,setFps]=useState(0);
  useEffect(()=>{
    let disposed=false;
    function fail(msg:string){if(!disposed){generation.current++;setError(msg);setActive(false);setReady(false);}}
    fetch(api+'/room').then(r=>r.json()).then(async map=>{
      if(disposed||!host.current)return;
      const scene=view.current=createView(host.current,map,fail);
      scene.place(1,false);
      await scene.prop('Avocado');
      if(!disposed)setReady(true);
    }).catch(()=>fail('Start the local camera worker and check the kitchen assets.'));
    return ()=>{disposed=true;generation.current++;view.current?.dispose();};
  },[]);
  useEffect(()=>{view.current?.place(y,hidden,0,2.02+firstX);},[y,hidden,firstX,ready]);
  useEffect(()=>{view.current?.place(inPath ? secondY : 1.05,false,1,inPath?2.02+offset:2.415);},[inPath,offset,secondY,ready]);
  useEffect(()=>{view.current?.place(thirdY,false,2,2.02+thirdX);},[thirdY,thirdX,ready]);
  useEffect(()=>{view.current?.conditions(yaw,exposure,light);},[yaw,exposure,light,ready]);
  async function choose(name:string,file?:File,slot=0){
    const scene=view.current;
    if(!scene)return;
    setReady(false);setError('');
    try{
      await scene.prop(name,file,slot);
      if(slot===2){setThird(name);return;}
      if(slot===1){if(file)setCustomSecond(true);setSecond(name);return;}
      if(file&&second==='local')await scene.prop('local',undefined,1);
      if(file)setCustom(true);
      setProp(name);
    }catch{setError('Choose a self-contained GLB under 16 MB with embedded textures.');}
    finally{setReady(true);}
  }
  function start(bySight=false,mode:'example'|'pair'|'distance'='example'){
    const id=++generation.current;
    lastViews.current.clear();lesson.current=mode;reviewFrames.current=0;setReviewing(false);setFirst(null);
    nextCommand.current='';deferRequested.current=false;inspectRequested.current=false;setInspectionMessage('');
    setCommand('');setCommandError('');setCommandPending(false);
    setActive(true);setPreview('');setExample(bySight);setError('');setResult(null);setFps(0);
    const request=task.trim()?{robot,task:reviewedTask??task,...(bySight?{mode}:{})}:
      bySight?{robot,mode}:{robot,query:query.trim()};
    void stream(id,post('/start',request));
  }
  function selectObject(index:number){
    if(!result||selecting||result.state!=='choosing')return;
    if(lesson.current!=='example'&&result.views===0&&result.choices){
      setFirst({image:preview,box:result.choices[index],yaw,position:y});
    }else{
      if(lesson.current==='distance'&&first)setY(first.position);
      setFirst(null);
    }
    setSelecting(true);
    void stream(generation.current,post('/choose',{ticket:result.ticket,index}));
  }
  function angle(action:'capture'|'skip'|'adjust'){
    if(!result||selecting)return;
    if(action==='skip'){
      if(lesson.current==='distance'&&first)setY(first.position);
      setFirst(null);
    }
    setSelecting(true);
    void stream(generation.current,post('/angle',{ticket:result.ticket,action}));
  }
  function deferSecond(){
    if(!result?.canDeferSecond||selecting)return;
    setSelecting(true);
    if(result.state==='choosing')void stream(generation.current,post('/defer',{ticket:result.ticket}));
    else deferRequested.current=true;
  }
  function rescanSecond(){
    if(!result?.deferredTeaching||!['choosing','adjusting'].includes(result.state)||selecting)return;
    setSelecting(true);
    void stream(generation.current,post('/rescan',{ticket:result.ticket}));
  }
  function resolveIdentity(accept:boolean){
    if(!reviewing||!result||selecting)return;
    setSelecting(true);setReviewing(false);
    void stream(generation.current,post(accept?'/resolve':'/dismiss',{ticket:result.ticket}));
  }
  async function stream(id:number,request:Promise<Result>){
    const scene=view.current!;
    let waiting=false;
    try {
      let current=await request;
      if(id!==generation.current)return;
      if(current.views!==undefined)setExample(true);
      setSelecting(false);
      if(current.state!=='choosing')setPreview('');
      let t=performance.now(),n=0;
      while(id===generation.current){
        if(deferRequested.current){
          deferRequested.current=false;
          if(current.canDeferSecond){
            current=await post('/defer',{ticket:current.ticket});
            if(id!==generation.current)return;
            setPreview('');
          }
          setSelecting(false);
        }
        scene.pose(current.pose);
        setResult(current);
        if(['choosing','turning','retry','adjusting'].includes(current.state)){waiting=true;setFps(0);return;}
        if(['passed','failed','fault'].includes(current.state))break;
        await new Promise<void>(resolve=>requestAnimationFrame(()=>resolve()));
        if(id!==generation.current)return;
        if(inspectRequested.current){
          inspectRequested.current=false;
          if(current.canInspect){
            try{current=await post('/inspect',{ticket:current.ticket});}
            catch(e){if(id===generation.current)setInspectionMessage((e as Error).message);}
          }
          if(id!==generation.current)return;
          setSelecting(false);
          continue;
        }
        if(nextCommand.current){
          const text=nextCommand.current;
          nextCommand.current='';
          try{current=await post('/command',{ticket:current.ticket,text});}
          catch(e){if(id===generation.current)setCommandError((e as Error).message);}
          finally{if(id===generation.current)setCommandPending(false);}
          if(id!==generation.current)return;
          if(current.state==='paused'||current.state==='confirming')continue;
        }
        // An in-flight response can still show a copy removed before the click.
        const requestedBeforeCapture=reviewFrames.current>0;
        const frame=scene.capture(current.sideOffsets,current.colorOffset);
        if(!frame)continue;
        current=await post('/frame',{ticket:current.ticket,...frame});
        if(id!==generation.current)return;
        if(current.inspectionNotice)setInspectionMessage(current.inspectionNotice);
        if(current.state==='tracking')setInspectionMessage('');
        if(current.alternateReview){
          setResult(current);setPreview('data:image/jpeg;base64,'+frame.jpeg);
          setReviewing(true);setFps(0);waiting=true;return;
        }
        if(current.state==='tracking'&&!current.continuityFrames&&current.detection&&
            (!current.targetName||current.detection.label===current.targetName)){
          lastViews.current.set(current.targetName??'',{image:'data:image/jpeg;base64,'+frame.jpeg,box:current.detection.box});
        }
        // A click may race a frame captured while the props are changing.
        // Only freeze a fresh review candidate. This never approves it.
        if(requestedBeforeCapture&&reviewFrames.current>0){
          reviewFrames.current--;
          if(current.state==='review'){
            reviewFrames.current=0;
            setResult(current);setPreview('data:image/jpeg;base64,'+frame.jpeg);
            setReviewing(true);setFps(0);waiting=true;return;
          }
        }
        // Bind the choices to the exact camera pixels analyzed by the worker.
        if(current.state==='choosing')setPreview('data:image/jpeg;base64,'+frame.jpeg);
        const now=performance.now();
        n++;
        if(now-t>=750){setFps(Math.round(1000*n/(now-t)));n=0;t=now;}
      }
    }catch(e){
      if(id===generation.current){setError((e as Error).message);setResult(null);setPreview('');}
    }finally{
      if(id===generation.current&&!waiting){setFirst(null);setActive(false);setSelecting(false);}
    }
  }
  const choosing=result?.state==='choosing';
  const turning=result?.state==='turning'||result?.state==='retry';
  const confirmingAngle=choosing&&lesson.current!=='example'&&result.views===1;
  const teaching=turning||confirmingAngle||result?.state==='capturing';
  const distanceLesson=lesson.current==='distance';
  const changedDistance=first?Math.abs(first.position-y):0;
  const rangeSensor=result?.state==='replayed'&&result.repeatedChannel&&result.repeatedChannel!=='rgb'
    ?({center:'Center',left:'Left',right:'Right'} as const)[result.repeatedChannel]:null;
  const sideBlocked=result?.state==='unverified'&&result.sideBlocked;
  const checkingObstacle=result?.state==='unverified'&&result.checkingObstacle;
  const canImport=ready&&(!active||result?.deferredTeaching&&!choosing);
  const floorChanged=result?.state==='unverified'&&result.floorChanged;
  const initialMismatch=result?.state==='unverified'&&result.initialMismatch;
  const missingEye=result?.state==='unverified'&&result.missingEye;
  const teachingAmbiguous=result?.deferredTeaching&&result.state==='ambiguous';
  const taughtTarget=['Selected object','Second selected object'].includes(result?.targetName??'');
  const status=result?.state==='inspecting'?'Checking another angle · motion paused':
    result?.alternateReview?'Review the alternate camera view':
    result?.inspectionObstacle?'Checking the floor where the alternate camera saw an obstacle · motion paused':
    missingEye?'Waiting for a fresh right camera image':
    initialMismatch?(result?.goalY==null?'Checking the aisle before moving':'Checking the longer route · motion paused'):floorChanged?'Unexpected change in the aisle · motion paused':
    sideBlocked?'Side camera sees an obstacle · motion paused':
    checkingObstacle?'Rechecking the obstacle · motion paused':rangeSensor?'Depth readings may be frozen · motion paused':
    result?.lookalikeProbe?'Checking another camera position · motion paused':
    result?.lookalikeGap&&result.state==='separate'?'Clear the camera view · motion paused':
    result?.lookalikeOnly&&['separate','lost'].includes(result.state)?'Lookalike still in view · motion paused':
    result?.targetHandoff&&taughtTarget&&result.state==='separate'?'Looking for the '+result.targetName?.toLowerCase():
    result?.state==='separate'&&result.positionExchange?'Objects may have swapped places · show only the original':
    result?.state==='separate'&&result.lostSight?'Show only the original near its last position':
    result?.state==='separate'&&result.interrupted?'Camera interrupted · show only the original':
    result?.operatorPaused&&result.state!=='review'?'Paused by you':
    result?.state==='passed'&&result.instructions?'Task completed':
    result?.selectionChanged?'Camera selection changed · teaching paused':
    teachingAmbiguous?'Similar objects in view · teaching paused':
    result?.deferredTeaching&&result.state==='scanning'?'Waiting to teach the second object':
    result?.state==='adjusting'?'Waiting for you to adjust the scene':
    result?.targetHandoff&&['lost','tracking','searching'].includes(result.state)?'Looking for the '+
      (taughtTarget?result.targetName?.toLowerCase():result.targetName):
    result?.routeLimit?result.routeLimit:
    distanceLesson&&result?.state==='turning'?'Move the object along the aisle':
    distanceLesson&&result?.state==='capturing'?'Checking the second distance':
    result?.cameraDirection==='rear'&&result.state==='tracking'?
      (result.returnTarget?'Returning to the '+result.returnTarget:'Returning along the aisle'):
    result?states[result.state]:active?'Preparing the policy and camera…':ready?'Ready to track':error?'Kitchen not loaded':'Loading kitchen…';
  const target=result?.targetName??(example?'Selected object':query.trim().toLowerCase());
  const reviewReference=lastViews.current.get(result?.targetName??'');
  const lastMove=result?.routeChanges?.filter(change=>change.cause==='camera target moved').at(-1);
  const matchesDraft=draft&&draft.robot===robot&&draft.task===task;
  const reviewedTask=matchesDraft?draft.plan.runTask:undefined;
  const multiTeach=/\bsecond selected object\b/i.test(reviewedTask??task);
  const canTeach=!multiTeach&&(!task.trim()||/\bselected object\b/i.test(reviewedTask??task));
  const checkedDraft=!active&&!result&&matchesDraft;
  const options=Object.entries(propNames).map(([key,name])=><option key={key} value={key}>{name}</option>);
  const multi=steps||task.length>0;
  return <Shell section="teach" page="vision" title="Follow an object" className="vision" next={{label:'compare robots',href:'/?view=workspace'}}>
    <div className="studio three">
      <form className="panel" aria-label="What to follow" onSubmit={e=>{e.preventDefault();if(!active&&ready&&!(multi&&!task.trim()))void start();}}>
        <div className="panel-body">
          <div className="panel-head"><h1>Follow an object</h1>
          <p>{checkedDraft?'Your task is ready to review. Show the '+draft.plan.target+' in the aisle, then start when you’re ready.':'The robot finds an object on the floor with its camera, walks up to it and stops short.'}</p></div>
          {draft&&<a href={'/?view=train&room=kitchen&draft='+draft.id}>Back to the route page</a>}
          <div className="field"><label htmlFor="vision-robot">Robot</label>
          <ReuiSelect id="vision-robot" value={robot} disabled={active} onChange={e=>setRobot(e.target.value)}>
            <option value="g1">Unitree G1</option><option value="go2">Unitree Go2</option>
          </ReuiSelect></div>
          {active&&example?<div className="vision-help">
            {teaching&&first&&<div className="vision-reference">
              <svg role="img" aria-label="First view of the selected object" viewBox={first.box.join(' ')}>
                <image href={first.image} width="1" height="1"/>
              </svg>
              <span>First view</span>
            </div>}
            {turning?(distanceLesson?<>
              <p>{result?.state==='retry'?'Try another distance or continue with the first view.':'Move the first object 25–95 cm along the aisle. It returns to its first position after you confirm.'}</p>
              <label htmlFor="lesson-distance">Second position <output>{y.toFixed(2)} m</output></label>
              <input id="lesson-distance" type="range" min=".25" max="1.95" step=".05" value={y} disabled={selecting} onChange={e=>setY(+e.target.value)}/>
              <button type="button" disabled={selecting||changedDistance<.249||changedDistance>.951} onClick={()=>angle('capture')}>Check this distance</button>
            </>:<><p>{result?.state==='retry'?'Try another angle in the same spot, or continue with your first view.':'Turn the first object to show its other side. The robot will wait for you.'}</p>
              <label htmlFor="angle">Second angle <output>{yaw}°</output></label>
              <input id="angle" type="range" min="-180" max="180" step="5" value={yaw} disabled={selecting} onChange={e=>setYaw(+e.target.value)}/>
              <button type="button" disabled={selecting||!first||(yaw-first.yaw)%360===0} onClick={()=>angle('capture')}>Check this angle</button>
            </>):<p>{result?.teachingTarget?
              (choosing?'Select the outline for “'+result.teachingTarget.toLowerCase()+'”.':
                result.selectionChanged?'Check the scene and select the object again to continue.':
                teachingAmbiguous?'Leave only the object you want to teach in view.':
                result.deferredTeaching?'Show the second object in the aisle. The robot waits here while you select it.':
                result.secondDeferred?'Show the first object in the aisle.':
                'Show both objects separately so the camera can tell them apart.'):
              confirmingAngle?'Select the outline only if this is the same object.':choosing?
              (result?.instructions?'Select the outline for “selected object” in your task. The robot waits for your choice.':
                'Select the object in the camera view. The robot stays still until you choose.'):
              result?.secondDeferred&&result.views===1?'The robot will stop to learn the second object.':
                result?.taughtObjects===2?'Using both selected objects for this run.':
                result?.views===2?'Following both views of your object for this run.':'The robot uses your visual example for this run only.'}</p>}
            {result?.canDeferSecond&&<button type="button" disabled={selecting} onClick={deferSecond}>Teach the second object later</button>}
            {result?.deferredTeaching&&(choosing||result.state==='adjusting')&&
              <button type="button" disabled={selecting||!ready} onClick={rescanSecond}>
                {choosing?'Adjust the scene':'Check this view'}
              </button>}
            {confirmingAngle&&<button type="button" disabled={selecting} onClick={()=>angle('adjust')}>{distanceLesson?'Try another distance':'Try another angle'}</button>}
            {(turning||confirmingAngle)&&<button type="button" disabled={selecting} onClick={()=>angle('skip')}>Use first view only</button>}
          </div>:<>
          <div className="seg" role="group" aria-label="Kind of task">
            <button type="button" aria-pressed={!multi} disabled={active} onClick={()=>{if(task)kept.current=task;setTask('');setSteps(false);}}>One object</button>
            <button type="button" aria-pressed={multi} disabled={active} onClick={()=>{setSteps(true);if(!task)setTask(kept.current);}}>Multi-step task</button>
          </div>
          {!multi&&<div className="field"><label htmlFor="query">Walk toward the…</label>
          <input id="query" required maxLength={48} value={query} disabled={active} onChange={e=>setQuery(e.target.value)}/>
          <small>Use a plain name, or choose the object in the camera picture instead.</small></div>}
          {multi&&<div className="stack">
            <div className="field"><label htmlFor="camera-task">What should the robot do?</label>
            <textarea id="camera-task" rows={5} value={task} maxLength={4096} disabled={active} onChange={e=>setTask(e.target.value)}/></div>
            {checkedDraft&&<p>Start with the target between {draft.plan.targetRange[0].toFixed(2)} and {draft.plan.targetRange[1].toFixed(2)} m.</p>}
            {checkedDraft&&reviewedTask&&<section aria-label="Reviewed instructions">
              <ol className="steps">{draft.plan.instructions.map((line,i)=><li key={i}>
                <span aria-hidden="true">{i+1}</span><span>{line}</span>
              </li>)}</ol>
            </section>}
            <small>Use “selected object” and “second selected object” to teach two targets from the camera.</small>
            {!active&&<button type="button" onClick={()=>{setTask(cameraTaskExample);setY(1.55);}}>Use the six-step example</button>}
          </div>}
          {!active&&canTeach&&<div className="section ruled"><h3>Show it from two views</h3>
            <p className="hint">Helps when the object looks different from another side or further away. You point to it twice, for this run only.</p>
            <div className="row"><button type="button" className="grow" disabled={!ready} onClick={()=>start(true,'pair')}>Teach two angles</button>
            <button type="button" className="grow" disabled={!ready} onClick={()=>start(true,'distance')}>Teach two distances</button></div></div>}
          </>}
          {error&&<p role="alert">{error}</p>}
        </div>
        <div className="panel-foot"><div className="row vision-start">
          {active?<button key="stop" className="big grow" type="button" onClick={e=>{e.preventDefault();generation.current++;lastViews.current.clear();reviewFrames.current=0;setReviewing(false);setFirst(null);setActive(false);setSelecting(false);setPreview('');setResult(null);setFps(0);}}>Stop run</button>:
            <button key="start" className="primary big grow" type="submit" disabled={!ready||multi&&!task.trim()}>{multi?'Run kitchen task':'Start tracking'}</button>}
          {!active&&!task.trim()&&!multi&&<button type="button" className="big grow" disabled={!ready} onClick={()=>start(true)}>
            <Scan size={17}/>Choose in camera
          </button>}
        </div></div>
      </form>
      <section className="feed-main" aria-label="Robot camera">
        <div className="stage"><div className="feed vision-frame"><div ref={host} className="vision-canvas"/>
          {(choosing||reviewing)&&preview&&<img className="vision-preview" alt="Camera view at selection time" src={preview}/>}
          {result?.choices?.map((box,i)=>
            <button type="button" className="vision-choice" key={i} aria-label={confirmingAngle?'Confirm same object':'Follow object '+(i+1)}
              disabled={selecting} onClick={()=>selectObject(i)}
              style={{left:box[0]*100+'%',top:box[1]*100+'%',width:box[2]*100+'%',height:box[3]*100+'%'}}>
              <span>{i+1}</span>
            </button>)}
          {result?.detections?.map(({box,label},i)=>
            <div key={i} className="vision-box" data-other={label!==target}
              style={{left:box[0]*100+'%',top:box[1]*100+'%',width:box[2]*100+'%',height:box[3]*100+'%'}}>
              <span>{label}</span>
            </div>)}

          <div className="stage-top"><span className="tape">Simulation</span>
            <span className="float vision-who">{result?.cameraDirection==='rear'?'Rear camera':'What the '+(robot==='g1'?'G1':'Go2')+' sees'}</span>
            {active&&fps>0&&<span className="float push">{fps} fps</span>}</div>
        </div></div>
        <div className="feed-state">
        <div className="between"><strong role="status" data-state={result?.state}>{confirmingAngle?'Confirm the same object':status}</strong>
          {!!result?.replans&&<span className="hint">{result.replans===1?'Changed its path once':`Changed its path ${result.replans} times`}</span>}</div>
        {active&&result?.canInspect&&<div className="vision-review">
          <button type="button" disabled={selecting} onClick={()=>{
            reviewFrames.current=0;inspectRequested.current=true;setInspectionMessage('');setSelecting(true);
          }}>Check another angle</button>
        </div>}
        {active&&inspectionMessage&&<p role="status">{inspectionMessage}</p>}
        {result?.inspectionPending&&<p>Keep the confirmed object in place. Clear the view so Morpheus can verify the object and route from the front camera.</p>}
        {result?.state==='review'&&<div className="vision-review">
          {reviewing&&reviewReference&&<div className="vision-reference">
            <svg role="img" aria-label="Last tracked view" viewBox={reviewReference.box.join(' ')}>
              <image href={reviewReference.image} width="1" height="1"/>
            </svg>
            <span>Last tracked view</span>
          </div>}
          <p>{result.alternateReview?'Compare this angle with the last tracked view. The robot stays paused until the front camera verifies the object and route.':
            result.recoveryReview?(reviewing?'Confirm only if this is the original. Morpheus will check this view again before moving.':
            'The object looks different from this position. Compare it with the last tracked view.'):
            reviewing?'Is the outlined object the original? Confirm only if you’re sure.':result.interrupted?
            'The camera feed was interrupted. Check that the original object is still in view before continuing.':
            result.lostSight?'The camera lost track of the target. Check that the object you see now is the original.':
            result.positionExchange?'The target may have swapped places with another object. Check that this is the original.':
            'The objects overlapped. Leave only the original in view, then check it before the robot moves.'}</p>
          {reviewing?<><button type="button" className="primary" disabled={selecting} onClick={()=>resolveIdentity(true)}>Confirm original</button>
            <button type="button" disabled={selecting} onClick={()=>resolveIdentity(false)}>Keep looking</button></>:
            <button type="button" disabled={selecting} onClick={()=>{reviewFrames.current=3;}}>Review object</button>}
        </div>}
        {result?.lookalikeGap&&<p>Remove the visible objects until the floor check finishes, then show only the original. If the camera can’t see the former spots, stop the run and select the original again.</p>}
        {!result?.lookalikeGap&&(result?.lookalikeOnly&&result.state==='separate'||
          (taughtTarget||target==='Selected object')&&result?.state==='lost'&&result.lostSight)&&
          <p>Leave the original object by itself in view so the robot can check it again.</p>}
        {result?.state==='replayed'&&<p>{rangeSensor?
          rangeSensor+' depth readings match an earlier view. Wait for fresh distances before checking the target.':
          'This image looks like an earlier view. Wait for the camera to refresh, then check the target.'}</p>}
        {missingEye&&<p>The robot will stay still until the right camera provides a new view.</p>}
        {initialMismatch&&!missingEye&&<p>The cameras disagree about the floor. Clear the aisle so the robot can check again.</p>}
        {floorChanged&&<p>The floor looks different. The robot is checking another angle. Clear any objects from the aisle.</p>}
        {result?.shadowVerified&&result.state==='tracking'&&<p>Both cameras can still see the floor texture through the darker patch.</p>}
        {checkingObstacle&&<p>Clear the aisle. The robot will wait until the camera image and distance readings both show a change.</p>}
        {sideBlocked&&<p>Clear the aisle. The robot will check the path again before moving.</p>}
        {result?.state==='occluded'&&<p>Move the objects apart so the camera can see each one clearly.</p>}
        {result?.state==='scanning'&&!result.deferredTeaching&&<p>Bring a floor object into view or reset the lighting.</p>}
        {result?.reason&&<p>{result.reason}</p>}

        </div>
      </section>
      <div className="panel vision-side"><div className="panel-body">
        {result?.instructions&&<section className="progress section" aria-label="Task progress">
          <h2>Task progress</h2>
          {active&&!choosing&&!teaching&&result.state!=='scanning'&&result.targetName&&<p>Camera target · {result.targetName}</p>}
          <ol className="steps">{result.instructions.map((instruction,i)=>{
            const done=result.completed?.some(row=>row.step===i+1);
            return <li key={i} aria-current={active&&result.step===i+1?'step':undefined}>
              <span className={done?'verified':undefined} aria-hidden="true">{done?'✓':i+1}</span>
              <span>{instruction}{done?' · verified':''}</span>
            </li>;
          })}</ol>
          {lastMove&&<p>Step {lastMove.step} moved the stop from {lastMove.fromY.toFixed(2)} m to {lastMove.toY.toFixed(2)} m.</p>}
          {active&&!choosing&&!teaching&&!result.deferredTeaching&&result.state!=='scanning'&&<form onSubmit={e=>{
            e.preventDefault();
            if(!command.trim()||commandPending||reviewing)return;
            nextCommand.current=command.trim();
            setCommand('');setCommandPending(true);setCommandError('');
          }}>
            <label htmlFor="camera-command">Change the run</label>
            <input id="camera-command" value={command} maxLength={120} disabled={reviewing} onChange={e=>setCommand(e.target.value)} placeholder="Try “pause” or “slow down”"/>
            <button type="submit" disabled={!command.trim()||commandPending||reviewing}>Send command</button>
            {commandError&&<small role="alert">{commandError}</small>}
          </form>}
        </section>}
        <fieldset className="vision-controls stack" disabled={choosing||teaching||reviewing} aria-label="Change the scene">
          <div className="panel-head"><h2>Change the scene</h2>
          <p>Move or hide the object during the walk to test how the robot responds.</p></div>
          <label htmlFor="prop">Object on the floor</label>
          <ReuiSelect id="prop" value={prop} disabled={!ready} onChange={e=>void choose(e.target.value)}>
            {custom&&<option value="local">Imported object</option>}
            {options}
          </ReuiSelect>
          <label className="vision-upload">Import a local GLB
            <input aria-label="Import a local GLB" type="file" accept=".glb" disabled={!canImport} onChange={e=>{
              const file=e.target.files?.[0];
              if(file)void choose('local',file);
              e.currentTarget.value='';
            }}/>
          </label>
          <small>Props are scaled to 36 cm for visibility. The detector receives color and depth images.</small>
          <label htmlFor="move">Position along the aisle <output>{y.toFixed(2)} m</output></label>
          <input id="move" type="range" min=".55" max="1.95" step=".05" value={y} onChange={e=>setY(+e.target.value)}/>
          <label htmlFor="first-crossing">First object across the aisle <output>{firstX===0?'Center':Math.abs(Math.round(firstX*100))+' cm '+(firstX<0?'left':'right')}</output></label>
          <input id="first-crossing" type="range" min="-.40" max=".40" step=".01" value={firstX} onChange={e=>setFirstX(+e.target.value)}/>
          <button disabled={!ready} onClick={()=>setHidden(!hidden)}>{hidden?<Eye size={16}/>:<EyeOff size={16}/>}{hidden?'Show object':'Hide object'}</button>
          <details className="vision-light fold">
            <summary>Rotation and lighting</summary>
            <label htmlFor="yaw">Turn first object <output>{yaw}°</output></label>
            <input id="yaw" type="range" min="-180" max="180" step="5" value={yaw} onChange={e=>setYaw(+e.target.value)}/>
            <label htmlFor="exposure">Camera exposure <output>{exposure} EV</output></label>
            <input id="exposure" type="range" min="-2" max="1" step=".25" value={exposure} onChange={e=>setExposure(+e.target.value)}/>
            <label htmlFor="light">Light on objects <output>{Math.round(100*2**light)}%</output></label>
            <input id="light" type="range" min="-2" max="1" step=".25" value={light} onChange={e=>setLight(+e.target.value)}/>
            <button type="button" onClick={()=>{setYaw(0);setExposure(0);setLight(0);}}>Reset rotation and lighting</button>
          </details>
          <label htmlFor="distractor">Second object</label>
          <ReuiSelect id="distractor" value={second} disabled={!ready} onChange={e=>void choose(e.target.value,undefined,1)}>
            <option value="">None</option>
            {custom&&<option value="local">Copy of first import</option>}
            {customSecond&&<option value="local-second">Second import</option>}
            {options}
          </ReuiSelect>
          <label className="vision-upload">Import a second GLB
            <input aria-label="Import a second GLB" type="file" accept=".glb" disabled={!canImport} onChange={e=>{
              const file=e.target.files?.[0];
              if(file)void choose('local-second',file,1);
              e.currentTarget.value='';
            }}/>
          </label>
          {second&&<button id="placement" disabled={!ready} onClick={()=>setInPath(!inPath)}>
            {inPath?'Move to the side':'Move into the path'}
          </button>}
          {second&&inPath&&<>
            <label htmlFor="second-position">Second object along the aisle <output>{secondY.toFixed(2)} m</output></label>
            <input id="second-position" type="range" min=".55" max="1.95" step=".05" value={secondY} onChange={e=>setSecondY(+e.target.value)}/>
            <label htmlFor="crossing">Across the aisle <output>{offset===0?'Center':Math.abs(Math.round(offset*100))+' cm '+(offset<0?'left':'right')}</output></label>
            <input id="crossing" type="range" min="-.40" max=".40" step=".01" value={offset} onChange={e=>setOffset(+e.target.value)}/>
          </>}
          <details className="vision-third fold">
            <summary>Third object{third?' · '+propNames[third]:''}</summary>
            <label htmlFor="third-prop">Object in the aisle</label>
            <ReuiSelect id="third-prop" value={third} disabled={!ready} onChange={e=>void choose(e.target.value,undefined,2)}>
              <option value="">None</option>
              {options}
            </ReuiSelect>
            {third&&<>
              <label htmlFor="third-position">Third object along the aisle <output>{thirdY.toFixed(2)} m</output></label>
              <input id="third-position" type="range" min=".55" max="1.95" step=".05" value={thirdY} onChange={e=>setThirdY(+e.target.value)}/>
              <label htmlFor="third-crossing">Third object across the aisle <output>{thirdX===0?'Center':Math.abs(Math.round(thirdX*100))+' cm '+(thirdX<0?'left':'right')}</output></label>
              <input id="third-crossing" type="range" min="-.40" max=".40" step=".01" value={thirdX} onChange={e=>setThirdX(+e.target.value)}/>
              <button type="button" disabled={!ready} onClick={()=>void choose('',undefined,2)}>Remove third object</button>
            </>}
          </details>
        </fieldset>
        <div className="section ruled"><h2>Along the aisle</h2><dl className="facts">{[['Robot',result?.robotXY[1]],['Object',result?.estimate?.[1]],['Stop at',result?.goalY]].map(([label,v])=>
          <div key={label}><dt>{label}</dt><dd>{typeof v==='number'?v.toFixed(2)+' m':'—'}</dd></div>)}</dl>
        <small>Positions use the scan’s estimated scale. Camera images stay on this Mac. Floor targets only.</small></div>
      </div></div>
    </div>
  </Shell>;
}
