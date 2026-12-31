import * as THREE from 'three';
import Robustness, { canImportReplay } from './robustness';
import {ReuiSelect} from './reui-dropdown';
import { Shell } from './ui/shell';
import { Dialog, Fold, Toast } from './ui/kit';
import { HOSTED, ROBUSTNESS_UNAVAILABLE_MESSAGE } from './hosted';
import { useWorker } from './use-worker';
import go2Image from './catalog/unitree-go2-go2.webp';
import g1Image from './catalog/unitree-g1-g1.webp';
import stretchImage from './catalog/hello-robot-stretch-3-stretch.webp';
import React, { useEffect, useRef, useState } from 'react';
import { Activity, ArrowDownToLine, ArrowLeftRight, Check, Crosshair, Expand, Eye, EyeOff, Gamepad2, Info, Layers3, LoaderCircle, Minus, Pause, Play, RotateCcw, Route, Settings2, TriangleAlert, Upload, CircleHelp, X } from 'lucide-react';
import { RoomViewer } from './viewer';
import { RobotScene } from './robot-scene';
import { SavedObjectLayer, parseSavedObjects } from './saved-objects';
import { useBackend } from './use-backend';
import { getJson, parseBackendReplay } from './backend';
import { createPlacedDemoReplay } from './demo-placement';
import { currentEvent, parseReplay, ROBOTS, type Replay, type RobotId, type Verdict } from './replay';
import { RobotPov, POV_INSET, clampInset, insetRect, moveInset, resizeInset, type InsetLayout } from './pov';
import { envQuery, fetchTaskEnvelope, fetchTasks, MAX_TASK_LENGTH, parseTaskEnvelope, planTask, PRESET_TASKS, type TaskSummary } from './tasks';
import { RunReport } from './run-report';
import './workspace.css';

const ASSET_BASE=import.meta.env.DEV?'/samples/':'https://wlt-ai-cdn.art/example_exports/rustic_kitchen_with_natural_light/';
const SPLAT=ASSET_BASE+(import.meta.env.DEV?'rustic-kitchen-500k.spz':'rustic_kitchen_with_natural_light_500k.spz');
const MESH=ASSET_BASE+(import.meta.env.DEV?'rustic-kitchen-collider.glb':'rustic_kitchen_with_natural_light_collider.glb');
const DEMO_CHECKS=['Counter reach','Aisle clearance','Drawer opening'];
const STATUS_LABEL={completed:'Completed',partial:'Partial',failed:'Failed'} as const;
const POV_LAYOUT_KEY='morpheus.pov-layout-2';
const POV_HOME:InsetLayout={...POV_INSET,widthFraction:.3,right:30,bottom:30};
const ROBOT_IMAGE:Record<RobotId,string>={go2:go2Image,g1:g1Image,stretch:stretchImage};
function loadPovLayout():InsetLayout{try{const raw=localStorage.getItem(POV_LAYOUT_KEY);if(raw){const v=JSON.parse(raw);if([v.widthFraction,v.right,v.bottom].every(Number.isFinite))return {...POV_HOME,widthFraction:v.widthFraction,right:v.right,bottom:v.bottom}}}catch{/* storage unavailable */}return {...POV_HOME}}
const TONE={completed:'ok',partial:'warn',failed:'bad'} as const;
function VerdictView({verdict,compact=false}:{verdict:Verdict;compact?:boolean}){return <div className={`verdict ${compact?'compact':''}`}>
  {compact&&<span className="badge" data-tone={TONE[verdict.status]}>{STATUS_LABEL[verdict.status]}</span>}
  <p className="verdict-summary">{verdict.summary}</p>
  <ol className="verdict-steps">{verdict.steps.map((s,i)=><li key={i} className={s.status}><span className="step-mark">{s.status==='done'?<Check size={13} aria-label="Done"/>:s.status==='failed'?<X size={13} aria-label="Failed"/>:<Minus size={13} aria-label="Skipped"/>}</span><span><b>{s.name}</b>{s.note&&<small>{s.note}</small>}</span></li>)}</ol>
  {verdict.planner&&<small className="verdict-planner">Planner: {verdict.planner}</small>}</div>}
function download(data:unknown,name:string){const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
function RobotArt({robot,size=64}:{robot:RobotId;size?:number}){return <img className="robot-art" src={ROBOT_IMAGE[robot]} width={size} height={size} alt=""/>}
export default function App({ownerKey}: {ownerKey?:string}){
 const experiments=useWorker('experiments');
 const host=useRef<HTMLDivElement>(null),viewport=useRef<HTMLElement>(null),viewer=useRef<RoomViewer|null>(null),simulation=useRef<RobotScene|null>(null),importInput=useRef<HTMLInputElement>(null);
 const [mode,setMode]=useState<'backend'|'demo'>('backend');
 const backend=useBackend(mode==='backend'),environment=backend.environment;
 const environmentKey=environment?`${environment.id}:${environment.revision}`:'';
 const [ready,setReady]=useState(false),[error,setError]=useState(''),[loadStatus,setLoadStatus]=useState('Connecting to your environment…'),[retry,setRetry]=useState(0),[visualWarning,setVisualWarning]=useState('');
 const [robot,setRobot]=useState<RobotId>(()=>ROBOTS.find(r=>r.id===new URLSearchParams(location.search).get('robot'))?.id??'stretch'),[replay,setReplay]=useState<Replay|null>(null),[replayStatus,setReplayStatus]=useState('Waiting for environment'),[replayPending,setReplayPending]=useState(false),[replayRetry,setReplayRetry]=useState(0),[replayOrigin,setReplayOrigin]=useState<'api'|'import'|'demo'|null>(null);
 const [playing,setPlaying]=useState(false),[time,setTime]=useState(0),[speed,setSpeed]=useState(1),[layer,setLayer]=useState('scan'),[follow,setFollow]=useState(false),[routeVisible,setRouteVisible]=useState(true),[cutaway,setCutaway]=useState(true),[trimScan,setTrimScan]=useState(true),[exporting,setExporting]=useState(false);
 const [modal,setModal]=useState<'compare'|'help'|'settings'|'report'|null>(null),[toast,setToast]=useState(''),[name,setName]=useState('Environment'),autoPicked=useRef(false);
 const [objectStatus,setObjectStatus]=useState('Checking saved objects…'),[objectCount,setObjectCount]=useState(0);
 const pov=useRef<RobotPov|null>(null),[povSwap,setPovSwap]=useState(false),[povVisible,setPovVisible]=useState(true),[flying,setFlying]=useState(false);
 const [povLayout,setPovLayout]=useState<InsetLayout>(loadPovLayout),[povDrag,setPovDrag]=useState<'move'|'resize'|null>(null),[viewSize,setViewSize]=useState({width:0,height:0});
 const povDragRef=useRef<{kind:'move'|'resize';x:number;y:number;layout:InsetLayout}|null>(null);
 const insetLayout=viewSize.width?clampInset(povLayout,viewSize.width,viewSize.height):povLayout;
 const wide=viewSize.width>=560;
 const inset=viewSize.width?insetRect(viewSize.width,viewSize.height,insetLayout):null;
 function povPointerDown(e:React.PointerEvent<HTMLDivElement>){if(e.button!==0||!viewSize.width)return;const target=e.target as HTMLElement;if(target.closest('button'))return;e.preventDefault();const kind=target.closest('.pov-resize')?'resize':'move';povDragRef.current={kind,x:e.clientX,y:e.clientY,layout:insetLayout};setPovDrag(kind);e.currentTarget.setPointerCapture(e.pointerId)}
 function povPointerMove(e:React.PointerEvent<HTMLDivElement>){const d=povDragRef.current;if(!d)return;const dx=e.clientX-d.x,dy=e.clientY-d.y;setPovLayout(d.kind==='move'?moveInset(d.layout,dx,dy,viewSize.width,viewSize.height):resizeInset(d.layout,dx,viewSize.width,viewSize.height))}
 function povPointerUp(e:React.PointerEvent<HTMLDivElement>){if(!povDragRef.current)return;povDragRef.current=null;setPovDrag(null);if(e.currentTarget.hasPointerCapture(e.pointerId))e.currentTarget.releasePointerCapture(e.pointerId)}
 function toggleFly(){const fly=pov.current?.fly;if(!fly)return;if(fly.enabled)fly.disable();else{setFollow(false);fly.enable();host.current?.focus()}}
 function exitFly(){pov.current?.fly.disable()}
 const [taskText,setTaskText]=useState(PRESET_TASKS[0]),[taskList,setTaskList]=useState<TaskSummary[]>([]),[taskListStatus,setTaskListStatus]=useState(''),[activeTask,setActiveTask]=useState<{slug:string;task:string}|null>(null),[planning,setPlanning]=useState<'one'|'all'|null>(null),[taskNonce,setTaskNonce]=useState(0);
 const envelopeCache=useRef(new Map<string,Replay>());
 const [compareResults,setCompareResults]=useState<Partial<Record<RobotId,Replay|'missing'|'loading'>>>({});
 const [experimentOpen,setExperimentOpen]=useState(false),[experimentOverlay,setExperimentOverlay]=useState(false);
 const experimentRoom=useRef(environmentKey);experimentRoom.current=environmentKey;
 const experimentRegions=useRef<THREE.Group|null>(null);
 function clearRegions(){const group=experimentRegions.current;if(group){group.removeFromParent();group.traverse(o=>{if(o instanceof THREE.Mesh){o.geometry.dispose();(o.material as THREE.Material).dispose()}})}experimentRegions.current=null}
 const experimentOperation=useRef(0);
 const experimentActive=useRef(false);experimentActive.current=experimentOpen;
 const experimentLayer=useRef<SavedObjectLayer|null>(null);
 const savedObjects=useRef<SavedObjectLayer|null>(null);
 const duration=replay?.duration??0;
 const clock=useRef({time:0,playing:false,speed:1,duration:0});clock.current={time,playing,speed,duration};
 const selected=ROBOTS.find(r=>r.id===robot)!;
 const availability=environment?.replays[robot];
 const canPlay=ready&&!!replay&&!replayPending&&(mode==='demo'||!backend.error);
 const statusText=mode==='demo'?'Demo workspace':backend.error?'Backend unavailable':backend.pending&&!environment?'Connecting':'Backend connected';
 useEffect(()=>{let cancelled=false;let animation=0;let last=0;let lastPublish=0;let view:RoomViewer|null=null;
   setReady(false);setError('');setVisualWarning('');setReplay(null);setPlaying(false);setTime(0);
   if(mode==='backend'&&!environment)return;
   try{view=new RoomViewer(host.current!,{onSelect:()=>{},onChange:()=>{},onMeasure:()=>{},onStatus:setLoadStatus},{crop:true});viewer.current=view;
     simulation.current=new RobotScene(view);simulation.current.clearReplay();
     try{pov.current=new RobotPov(view,simulation.current);pov.current.fly.onChange=setFlying}catch(e){console.warn('Robot POV unavailable',e);pov.current=null}
     const env=mode==='backend'?environment:null;
     setName(env?.scene.name??'Sample kitchen');
     const initialize=async()=>{
       const splat=env?env.visual.splatUrl:SPLAT,mesh=env?env.visual.meshUrl:MESH;
       if(splat){
         try{
           const axis=env?.visual.sourceUpAxis==='Z-up'?'z-up':env?.visual.sourceUpAxis==='Y-up'?'y-up':'y-down';
           await view!.load(splat,mesh??undefined,env?.scene.name??'Sample kitchen',env?'upload':'sample',splat.split('/').pop()!.split('?')[0],axis);
           if(cancelled)return;
           if(env)view!.applyWorldTransform(env.visual.transform.matrix);
         }catch(e){if(cancelled)return;if(!env)throw e;view!.unload();setVisualWarning(`Visual scan unavailable; showing saved collision geometry. ${e instanceof Error?e.message:String(e)}`);setLayer('collisions');}
       }else if(env){setVisualWarning('This environment has collision geometry but no visual scan.');setLayer('collisions');}
       if(cancelled)return;
       if(env){view!.setBoxes(env.scene.objects.filter(o=>(o as typeof o&{enabled?:boolean}).enabled!==false));view!.select(null);simulation.current!.hasEnvironmentColliders=true;view!.home();}
       else simulation.current!.home();
       setReady(true);
     };
     void initialize().catch(e=>{if(!cancelled)setError(e instanceof Error?e.message:String(e))});
     const tick=(now:number)=>{const delta=last?Math.min((now-last)/1000,.1):0;last=now;const c=clock.current;
       if(c.playing&&!document.hidden){c.time=Math.min(c.duration,c.time+delta*c.speed);if(c.time>=c.duration){c.playing=false;setPlaying(false);if(c.duration>0)setModal('report')}if(now-lastPublish>70||!c.playing){setTime(c.time);lastPublish=now}}
       simulation.current?.update(c.time);animation=requestAnimationFrame(tick);
     };animation=requestAnimationFrame(tick);
   }catch(e){setError(`3D rendering is unavailable. ${String(e)}`)}
   return()=>{experimentOperation.current++;clearRegions();experimentLayer.current?.dispose();experimentLayer.current=null;cancelled=true;cancelAnimationFrame(animation);pov.current?.dispose();pov.current=null;simulation.current?.dispose();simulation.current=null;view?.dispose();viewer.current=null;};
 },[mode,environmentKey,retry]);
 useEffect(()=>{
   const controller=new AbortController();
   // Clear a stale pending flag from an aborted normal rollout before the experiment guard returns.
   setReplayPending(false);
   // Keep an active experiment trial/replay intact when robot sync changes mid-session.
   if(experimentOpen)return()=>controller.abort();
   setReplay(null);simulation.current?.clearReplay();setPlaying(false);setTime(0);setReplayOrigin(null);
   if(!ready){setReplayStatus('Waiting for environment');return()=>controller.abort()}
   if(mode==='demo'){setReplay(createPlacedDemoReplay(robot,viewer.current?.mesh));setReplayOrigin('demo');setReplayStatus('Illustrative motion');return()=>controller.abort()}
   if(!environment)return()=>controller.abort();
   if(activeTask){
     const key=`${environment.revision}/${activeTask.slug}/${robot}`,cached=envelopeCache.current.get(key),name=ROBOTS.find(r=>r.id===robot)!.name;
     const show=(next:Replay)=>{setReplay(next);setReplayOrigin('api');setReplayStatus(`Planned rollout · “${activeTask.task}”`)};
     if(cached){show(cached);return()=>controller.abort()}
     setReplayPending(true);setReplayStatus(`Loading “${activeTask.task}” for ${name}…`);
     void fetchTaskEnvelope(activeTask.slug,robot,environment,controller.signal).then(env=>{if(controller.signal.aborted)return;envelopeCache.current.set(key,env.replay);show(env.replay)}).catch(e=>{if(controller.signal.aborted)return;const msg=e instanceof Error?e.message:String(e);setReplayStatus(/404|not found|no such|absent/i.test(msg)?`“${activeTask.task}” has not been run on ${name} yet. Use Run on this robot.`:`Task rollout could not load: ${msg}`)}).finally(()=>{if(!controller.signal.aborted)setReplayPending(false)});
     return()=>controller.abort();
   }
   if(availability?.status!=='available'||!availability.url){setReplayStatus(availability?.reason||'No robot rollout has been published for this environment.');return()=>controller.abort()}
   setReplayPending(true);setReplayStatus('Loading robot rollout…');
   void getJson(availability.url,controller.signal).then(data=>{const next=parseBackendReplay(data,environment,robot);if(controller.signal.aborted)return;setReplay(next);setReplayOrigin('api');setReplayStatus('Backend trajectory · preview robot geometry');}).catch(e=>{if(!controller.signal.aborted)setReplayStatus(`Replay could not load: ${e instanceof Error?e.message:String(e)}`)}).finally(()=>{if(!controller.signal.aborted)setReplayPending(false)});
   return()=>controller.abort();
 },[mode,environmentKey,robot,ready,availability?.status,availability?.url,replayRetry,activeTask?.slug,taskNonce,experimentOpen]);
 useEffect(()=>{envelopeCache.current.clear()},[environmentKey]);
 useEffect(()=>{
   if(mode!=='backend'||!ready||!environment)return;const controller=new AbortController();
   void fetchTasks(controller.signal,environment.id).then(list=>{if(controller.signal.aborted)return;setTaskList(list);
     // Open on a real comparison instead of an empty result.
     if(!autoPicked.current&&list.length){autoPicked.current=true;const first=list.find(t=>t.slug==='wipe-the-table-and-move-the-bowl-to-the-sink')??list.find(t=>ROBOTS.every(r=>t.robots[r.id]))??list[0];setActiveTask(old=>old??{slug:first.slug,task:first.task});setTaskText(old=>old===PRESET_TASKS[0]?first.task:old)}
     setTaskListStatus(list.length?'':'No prerendered tasks yet.')}).catch(e=>{if(!controller.signal.aborted){setTaskList([]);setTaskListStatus(/404/.test(String(e))||/not found/i.test(String(e))?'The task service is not available yet.':`Tasks unavailable: ${e instanceof Error?e.message:String(e)}`)}});
   return()=>controller.abort();
 },[mode,ready,environmentKey,taskNonce,replayRetry]);
 useEffect(()=>{
   if(mode!=='backend'||!activeTask||!environment){setCompareResults({});return}
   const controller=new AbortController();const initial:Partial<Record<RobotId,Replay|'missing'|'loading'>>={};
   for(const {id}of ROBOTS){const key=`${environment.revision}/${activeTask.slug}/${id}`,cached=envelopeCache.current.get(key);initial[id]=cached??'loading';
     if(!cached)void fetchTaskEnvelope(activeTask.slug,id,environment,controller.signal).then(env=>{envelopeCache.current.set(key,env.replay);if(!controller.signal.aborted)setCompareResults(r=>({...r,[id]:env.replay}))}).catch(()=>{if(!controller.signal.aborted)setCompareResults(r=>({...r,[id]:'missing'}))});}
   setCompareResults(initial);return()=>controller.abort();
 },[mode,activeTask?.slug,environmentKey,taskNonce]);
 useEffect(()=>{pov.current?.setSwap(povSwap)},[povSwap,ready]);
 useEffect(()=>{pov.current?.setEnabled(povVisible&&wide)},[povVisible,ready,wide]);
 useEffect(()=>{const el=host.current;if(!el)return;const measure=()=>setViewSize({width:el.clientWidth,height:el.clientHeight});measure();const observer=new ResizeObserver(measure);observer.observe(el);return()=>observer.disconnect()},[]);
 useEffect(()=>{pov.current?.setLayout(insetLayout)},[insetLayout.right,insetLayout.bottom,insetLayout.widthFraction,ready]);
 useEffect(()=>{try{localStorage.setItem(POV_LAYOUT_KEY,JSON.stringify({widthFraction:povLayout.widthFraction,right:povLayout.right,bottom:povLayout.bottom}))}catch{/* storage unavailable */}},[povLayout]);
 useEffect(()=>{
   if(mode!=='backend'||!environment||!viewer.current)return;
   // Early Robustness open needs a scan-mask layer before the room finishes loading.
   if(experimentActive.current){
     if(!savedObjects.current){savedObjects.current=new SavedObjectLayer(viewer.current);savedObjects.current.root.visible=layer!=='collisions'&&!experimentOverlay}
     return;
   }
   if(!ready)return;
   const controller=new AbortController(),previous=savedObjects.current,objects=new SavedObjectLayer(viewer.current);
   savedObjects.current=objects;objects.root.visible=layer!=='collisions'&&!experimentOverlay;
   if(previous&&previous!==objects)previous.dispose();
   let revision=-1,busy=false;
   const refresh=async()=>{if(busy||experimentActive.current)return;busy=true;try{const data=parseSavedObjects(await getJson('/api/objects/scene'+envQuery(environment.id),controller.signal),environment);if(controller.signal.aborted||experimentActive.current)return;if(data.revision!==revision){await objects.load(data);if(controller.signal.aborted||experimentActive.current)return;revision=data.revision;simulation.current?.setCarriedObjects(objects)}setObjectCount(data.replacements.length);setObjectStatus(data.replacements.length?`${data.replacements.length} SimReady objects · visual replacements · interactions unvalidated`:'No saved SimReady replacements');}catch(e){if(!controller.signal.aborted)setObjectStatus(`Saved objects unavailable: ${e instanceof Error?e.message:String(e)}`)}finally{busy=false}};
   setObjectStatus('Checking saved objects…');setObjectCount(0);void refresh();const interval=setInterval(()=>void refresh(),15000);
   return()=>{controller.abort();clearInterval(interval);if(experimentActive.current&&savedObjects.current===objects){if(experimentLayer.current)simulation.current?.setCarriedObjects(experimentLayer.current);return}simulation.current?.setCarriedObjects(null);objects.dispose();if(savedObjects.current===objects)savedObjects.current=null};
 },[mode,ready,environmentKey,environment?.visual.sourceSha256,replayRetry,experimentOpen]);
 // Hide saved objects only after an experiment overlay is committed — not merely when the panel opens.
 useEffect(()=>{if(savedObjects.current)savedObjects.current.root.visible=layer!=='collisions'&&!experimentOverlay},[layer,ready,environmentKey,experimentOverlay]);
 useEffect(()=>{if(replay)simulation.current?.setReplay(replay);else simulation.current?.clearReplay()},[replay,ready]);
 useEffect(()=>{simulation.current?.setLayer(layer)},[layer,ready,replay]);
 useEffect(()=>{viewer.current?.setCutaway(cutaway)},[cutaway,ready]);
 useEffect(()=>{viewer.current?.setCrop(trimScan)},[trimScan,ready]);
 useEffect(()=>{if(simulation.current)simulation.current.follow=follow},[follow,ready]);
 useEffect(()=>{if(simulation.current)simulation.current.route.visible=routeVisible},[routeVisible,replay,ready]);
 useEffect(()=>{if(backend.error&&mode==='backend')setPlaying(false)},[backend.error,mode]);
 useEffect(()=>{if(!toast)return;const id=setTimeout(()=>setToast(''),4500);return()=>clearTimeout(id)},[toast]);
 function chooseRobot(id:RobotId){setReplay(null);simulation.current?.clearReplay();setRobot(id);setTime(0);setPlaying(false)}
 async function runTask(scope:'one'|'all'){
   const text=taskText.trim();if(!text||!environment||mode!=='backend')return;setPlanning(scope);setToast(scope==='all'?'Planning for all three robots…':`Planning for ${selected.name}…`);
   try{const result=await planTask(text,scope==='one'?robot:undefined,undefined,environment.id);let loaded=0;
     for(const {id}of ROBOTS){const data=result.results[id];if(!data)continue;try{const env=parseTaskEnvelope(data,environment,id);envelopeCache.current.set(`${environment.revision}/${result.slug}/${id}`,env.replay);loaded++}catch(e){if(id===robot)throw e}}
     if(!loaded)throw new Error('The planner returned no rollout.');
     setActiveTask({slug:result.slug,task:result.task||text});setTaskNonce(v=>v+1);setPlaying(false);setTime(0);setToast(`Planned “${result.task||text}” for ${loaded} robot${loaded>1?'s':''}.`);
   }catch(e){setToast(`Planning failed: ${e instanceof Error?e.message:String(e)}`)}finally{setPlanning(null)}
 }
 function selectTask(item:TaskSummary|null){
   autoPicked.current=true;
   clock.current.time=0;
   setPlaying(false);
   setTime(0);
   if(item)setTaskText(item.task);
   if(item?.slug===activeTask?.slug){
     if(!replay&&!replayPending)setReplayRetry(value=>value+1);
     return;
   }
   setReplay(null);
   simulation.current?.clearReplay();
   setActiveTask(item?{slug:item.slug,task:item.task}:null);
 }
 function clearExperimentReplay(){
   experimentOperation.current++;
   setPlaying(false);setTime(0);setReplay(null);setReplayOrigin(null);
   setReplayStatus('Select a recorded trial to see the geometric result.');
   simulation.current?.clearReplay();
   experimentLayer.current?.dispose();experimentLayer.current=null;setExperimentOverlay(false);
   if(savedObjects.current){
     savedObjects.current.root.visible=layer!=='collisions';
     savedObjects.current.resetPoses();simulation.current?.setCarriedObjects(savedObjects.current);
   }
 }
 function closeExperiment(){experimentActive.current=false;clearRegions();clearExperimentReplay();setExperimentOpen(false)}
 function changeMode(next:'backend'|'demo'){if(experimentOpen){closeExperiment();setReplayRetry(v=>v+1)}setActiveTask(null);setPlaying(false);setReplay(null);simulation.current?.clearReplay();setMode(next);setLayer('scan')}
 function play(){if(!canPlay)return;if(time>=duration)setTime(0);setPlaying(p=>!p)}
 async function report(){
   if(mode==='backend'&&environment){setExporting(true);try{const response=await fetch(`/api/environments/${encodeURIComponent(environment.id)}/bundle.zip`);if(!response.ok)throw new Error('The environment bundle could not be exported.');const url=URL.createObjectURL(await response.blob());const a=document.createElement('a');a.href=url;a.download='morpheus-environment.zip';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);setToast('Backend environment bundle exported.')}catch(e){setToast(String(e))}finally{setExporting(false)}return;}
   download({version:1,room:name,robot:selected.name,source:'demo',tasks:DEMO_CHECKS,evaluationStatus:'not-evaluated',scaleVerified:false,note:'Illustrative UI preview. No robot task evaluation has been performed.'},'morpheus-preview-report.json');setToast('Preview report exported as JSON.');
 }
 async function importReplay(file?:File){if(!file||!canImportReplay(experimentOpen))return;try{if(file.size>20*1024*1024)throw new Error('Use a replay smaller than 20 MB.');const data=JSON.parse(await file.text());const next=mode==='backend'?(environment?parseBackendReplay(data,environment,robot):(()=>{throw new Error('Load a backend environment first.')})()):parseReplay(data);if(mode==='demo'&&next.source!=='demo')throw new Error('Connect to the backend environment to load a real rollout with its revision envelope.');setReplay(next);setRobot(next.robot);setReplayOrigin('import');setReplayStatus('Imported trajectory · matching environment revision');setPlaying(false);setTime(0);setToast('Replay imported.')}catch(e){setToast(e instanceof Error?e.message:'Could not import replay.')}}
 function saveReplay(){if(!replay)return;download(mode==='backend'&&environment?{environmentId:environment.id,environmentRevision:environment.revision,replay}:replay,'morpheus-replay.json');setToast('Replay saved as JSON.')}
 async function fullscreen(){try{if(document.fullscreenElement)await document.exitFullscreen();else await viewport.current?.requestFullscreen()}catch{setToast('Fullscreen is unavailable in this browser.')}}
 const showPov=!!replay&&povVisible&&ready&&wide, event=currentEvent(replay,time);
 const planner=experimentOpen?(replay?'Robustness trial':'Robustness'):mode==='demo'?'Illustrative motion':replay?.physics?'Recorded MuJoCo run':replay?.verdict?'Scripted simulation preview':replay?(replayOrigin==='api'?'Backend trajectory':'Imported trajectory'):'Awaiting rollout';
 const badge=(id:RobotId)=>{if(experimentOpen||mode==='demo'||!activeTask)return null;const result=compareResults[id];
   return result===undefined||result==='loading'?<span className="badge">Loading…</span>:result==='missing'?<span className="badge">Not run</span>:result.verdict?<span className="badge" data-tone={TONE[result.verdict.status]}>{STATUS_LABEL[result.verdict.status]}</span>:<span className="badge">No verdict</span>};
 const shownTask=replay?.task||(experimentOpen?undefined:activeTask?.task);
 const experimentButton=<button disabled={experimentOpen||!!planning||!ready||experiments.state!=='ready'||(HOSTED&&(!ownerKey||environment?.id!=='kitchen'))}
   onClick={()=>{setPlaying(false);setReplay(null);simulation.current?.clearReplay();setTime(0);setReplayStatus('Preview a layout or inspect a recorded trial.');setExperimentOpen(true)}}>Robustness</button>;
 return <Shell section="compare" page="workspace" title="Compare robots" className="workspace" next={mode==='backend'&&replay?{label:'teach the G1 yourself',href:'/?view=discover'}:undefined}>
 <div className="studio three">
  <aside className="panel ws-setup" aria-label={experimentOpen?'Experiment and room':'Chore and room'}>
   {experimentOpen&&<Robustness ownerKey={ownerKey} onStarted={clearExperimentReplay} onSurfaces={surfaces=>{clearRegions();if(!viewer.current)return;const group=new THREE.Group();for(const s of surfaces){const [x0,y0,x1,y1]=s.bounds;if(![x0,y0,x1,y1,s.height].every(Number.isFinite)||x1<=x0||y1<=y0)continue;const mesh=new THREE.Mesh(new THREE.BoxGeometry(x1-x0,y1-y0,.008),new THREE.MeshBasicMaterial({color:s.kind==='sink'?0x348cff:s.reviewed?0x29ad72:0xffa52e,transparent:true,opacity:.35,depthWrite:false}));mesh.position.set((x0+x1)/2,(y0+y1)/2,s.height+.008);group.add(mesh)}viewer.current.scene.add(group);experimentRegions.current=group}} onClose={()=>{closeExperiment();setReplayRetry(v=>v+1)}} onPreview={async data=>{if(!viewer.current||!experimentActive.current)return;const operation=++experimentOperation.current;if(data.config.environmentRevision!==experimentRoom.current.split(':')[1])throw new Error('Room changed; reload configuration');setPlaying(false);setTime(0);setReplay(null);setReplayOrigin(null);setReplayStatus('Seeded layout preview. Run the experiment to evaluate it.');if(!savedObjects.current)savedObjects.current=new SavedObjectLayer(viewer.current);const objects=new SavedObjectLayer(viewer.current);try{await objects.load({revision:0,replacements:data.scenario.objects},undefined,true);if(operation!==experimentOperation.current||!experimentActive.current){objects.dispose();return}if(savedObjects.current&&environment){await savedObjects.current.load(parseSavedObjects(data.config.source,environment));if(operation!==experimentOperation.current||!experimentActive.current){objects.dispose();return}savedObjects.current.root.visible=false}experimentLayer.current?.dispose();experimentLayer.current=objects;simulation.current?.setCarriedObjects(objects);setExperimentOverlay(true)}catch(e){objects.dispose();throw e}}} onTrial={async data=>{if(!viewer.current||!experimentActive.current)return;const operation=++experimentOperation.current;setPlaying(false);setTime(0);if(data.trial.envelope.environmentRevision!==experimentRoom.current.split(':')[1])throw new Error("Trial belongs to another room revision");const next=parseReplay(data.trial.envelope.replay);if(!savedObjects.current)savedObjects.current=new SavedObjectLayer(viewer.current);const objects=new SavedObjectLayer(viewer.current);try{await objects.load({revision:0,replacements:data.scenario.objects},undefined,true);if(operation!==experimentOperation.current||!experimentActive.current){objects.dispose();return}if(savedObjects.current&&environment){await savedObjects.current.load(parseSavedObjects(data.source,environment));if(operation!==experimentOperation.current||!experimentActive.current){objects.dispose();return}savedObjects.current.root.visible=false}experimentLayer.current?.dispose();experimentLayer.current=objects;simulation.current?.setCarriedObjects(objects);setExperimentOverlay(true);setRobot(next.robot);setReplay(next);setReplayStatus('Experiment · geometric feasibility · '+data.trial.status);setReplayOrigin('import')}catch(e){objects.dispose();throw e}}}/>}
   <div className="panel-body">
    <div className="panel-head"><h1>{experimentOpen?'Robustness':'Compare robots'}</h1>
     <p>{experimentOpen?shownTask||replayStatus:'Pick a chore. Three robots try it in the same simulated kitchen.'}</p>
    </div>
    {mode==='demo'&&<div className="notice" data-tone="warn"><Info size={16} aria-hidden="true"/><div>This is the illustrative demo. Its motion and checks are made up to show the screen. <button className="link" onClick={()=>changeMode('backend')}>Go back to real runs</button></div></div>}
    {backend.error&&mode==='backend'&&environment&&<p role="alert">{backend.error}</p>}
    {mode==='backend'&&!experimentOpen&&<div className="section"><h3>Choose a chore</h3>
     <div className="task-list" role="listbox" aria-label="Prerendered tasks">
      {taskList.map(item=>{const count=ROBOTS.filter(r=>item.robots[r.id]).length;return <button role="option" aria-selected={activeTask?.slug===item.slug} key={item.slug} onClick={()=>selectTask(item)}><span>{item.task}</span>{count<ROBOTS.length&&<small>{count?ROBOTS.filter(r=>item.robots[r.id]).map(r=>r.name).join(' · '):'No robots yet'}</small>}</button>})}
      {activeTask&&!taskList.some(t=>t.slug===activeTask.slug)&&<button role="option" aria-selected><span>{activeTask.task}</span><small>Planned this session</small></button>}
      <button role="option" aria-selected={!activeTask} onClick={()=>selectTask(null)}><span>Latest published rollout</span><small>Environment default</small></button>
     </div>{taskListStatus&&<p className="hint">{taskListStatus}</p>}</div>}
    {mode==='backend'&&!experimentOpen&&<fieldset className="section" disabled={!environment||!!planning}><legend>Or describe your own</legend>
      <div className="field"><textarea rows={2} aria-label="Tell the robot what to do" maxLength={MAX_TASK_LENGTH} value={taskText} placeholder="e.g. wipe the table" onChange={e=>setTaskText(e.target.value.slice(0,MAX_TASK_LENGTH))} onKeyDown={e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();void runTask('one')}}}/><small className="ws-count">{taskText.length}/{MAX_TASK_LENGTH}</small></div>
      <div className="stack"><button type="button" className="primary" disabled={!taskText.trim()} onClick={()=>void runTask('all')}>{planning==='all'&&<LoaderCircle className="spin" size={15}/>}Run on all robots</button>
       <button type="button" disabled={!taskText.trim()} onClick={()=>void runTask('one')}>{planning==='one'&&<LoaderCircle className="spin" size={15}/>}Run on {selected.name} only</button></div></fieldset>}
    {mode==='backend'&&HOSTED&&!experimentOpen&&<section className="section stack" aria-label="Experiment worker">
      {experimentButton}
      {experiments.state==='ready' ?
        <p className="hint">{environment&&environment.id!=='kitchen'?'Select the kitchen in Room to run experiments.':
          !ready?'Load the kitchen before opening Robustness.':planning?'Finish planning before opening Robustness.':
          'Test seeded layouts or reopen your last experiment in this browser.'}</p>
        : <p className="hint" role="status">{experiments.state==='checking'?'Checking the experiment worker…':
          experiments.state==='offline'?'Could not reach the experiment worker. Check your connection.':ROBUSTNESS_UNAVAILABLE_MESSAGE}
          {experiments.state!=='checking'&&<> <button className="link" onClick={experiments.retry}>Check again</button> · <a href="https://github.com/bede-lau/Morpheus/blob/main/docs/EXPERIMENTS.md" target="_blank" rel="noreferrer">Local guide</a></>}
        </p>}
    </section>}
    <div>
     <Fold title="Room" value={name}>
      {mode==='backend'&&<div className="field"><label htmlFor="ws-environment">Saved room</label><ReuiSelect id="ws-environment" disabled={experimentOpen} aria-label="Backend environment" value={environment?.id??''} onChange={e=>backend.select(e.target.value)}><option value="" disabled>Select a room</option>{backend.catalogue.map(item=><option key={item.id} value={item.id}>{item.name}</option>)}</ReuiSelect></div>}
      <label className="field">Name on this screen<input aria-label="Room name" value={name} maxLength={40} onChange={e=>setName(e.target.value)} onBlur={()=>{if(!name.trim())setName('Sample kitchen')}}/></label>
      <p className="hint">{mode==='backend'?`${environment?.scene.objects.length??0} collision shapes${objectCount>0?` · ${objectCount} real object${objectCount>1?'s':''}`:''}${environment?` · revision ${environment.revision.slice(0,10)}`:''}`:'500k splats'}</p>
      {mode==='backend'&&<p className="hint">{objectStatus}. <a href="/?view=objects">Swap in objects</a></p>}
      <dl className="facts"><div><dt>MuJoCo compile</dt><dd>{mode==='demo'?'Not run':String(environment?.validation.compile??'Not run')}</dd></div><div><dt>Floor contact probe</dt><dd>{mode==='demo'?'Not run':String((environment?.validation.dropProbe as {status?:string})?.status??'Not run')}</dd></div><div><dt>Physical scale</dt><dd>{mode==='backend'&&environment?.scene.source.scaleConfirmed?'Verified':'Assumed'}</dd></div></dl>
      <button onClick={()=>{if(experimentOpen)closeExperiment();backend.refresh();setReplayRetry(v=>v+1)}}><RotateCcw size={15}/>Refresh from service</button>
      {mode==='backend'&&!HOSTED&&!experimentOpen&&experimentButton}
      <button onClick={()=>changeMode(mode==='backend'?'demo':'backend')}>{mode==='backend'?'Open illustrative demo':'Connect to backend'}</button>
     </Fold>
     <Fold title="Save, export and import">
      <button disabled={!replay} onClick={saveReplay}><ArrowDownToLine size={15}/>Save replay</button>
      <button disabled={!canImportReplay(experimentOpen)} title={experimentOpen?'Close Robustness before importing a replay':undefined} onClick={()=>importInput.current?.click()}><Upload size={15}/>Import replay</button><input ref={importInput} type="file" accept=".json,application/json" hidden onChange={e=>{void importReplay(e.target.files?.[0]);e.target.value=''}}/>
      <button disabled={exporting||(mode==='backend'&&!environment)} onClick={()=>void report()}><ArrowDownToLine size={15}/>{exporting?'Exporting…':mode==='demo'?'Export preview report':'Export environment'}</button>
     </Fold>
    </div>
   </div>
  </aside>
  <section className="ws-main" ref={viewport} aria-label="Interactive 3D environment">
   <div className="stage">
    <div className="ws-viewport" ref={host} tabIndex={0} role="application" aria-label="3D kitchen. Drag to orbit, right drag to pan, scroll to zoom. Press H to reset, T for top view, F to fly." onKeyDown={e=>{if(e.key.toLowerCase()==='f'){e.preventDefault();toggleFly();return}if(e.key.toLowerCase()==='h'){exitFly();simulation.current?.home()}if(e.key.toLowerCase()==='t'){exitFly();simulation.current?.top()}if(e.code==='Space'&&!pov.current?.fly.enabled){e.preventDefault();if(canPlay)play()}}}/>
    <div className="stage-top"><span className="tape">Simulation</span>{event&&<span className="float event-caption" role="status" aria-live="polite">{event.label}</span>}
     <div className="seg push" role="group" aria-label="Scene display">{['scan','collisions','reach'].map(v=><button aria-pressed={layer===v} key={v} onClick={()=>setLayer(v)}>{v==='scan'?'Scan':v==='collisions'?'Collisions':'Reach'}</button>)}</div></div>
    <div className="ws-tools" role="group" aria-label="Camera"><button className="icon" aria-label="Reset camera" title="Reset camera (H)" onClick={()=>{exitFly();simulation.current?.home()}}><RotateCcw size={17}/></button><button className="icon" aria-label="Top view" title="Top view (T)" onClick={()=>{exitFly();simulation.current?.top()}}><Layers3 size={17}/></button><button className="icon" aria-label="Fly camera" aria-pressed={flying} title="Fly camera (F): WASD, Space, Shift, mouse look" onClick={toggleFly}><Gamepad2 size={18}/></button><button className="icon" aria-label="Follow robot" aria-pressed={follow} title="Follow robot" onClick={()=>{exitFly();setFollow(v=>!v);if(!follow)simulation.current?.focus()}}><Crosshair size={18}/></button><button className="icon" aria-label="Show route" aria-pressed={routeVisible} title="Show route" onClick={()=>setRouteVisible(v=>!v)}><Route size={18}/></button><button className="icon" aria-label="Viewer settings" title="Viewer settings" onClick={()=>setModal('settings')}><Settings2 size={17}/></button><button className="icon" aria-label="Help and controls" title="Help and controls" onClick={()=>setModal('help')}><CircleHelp size={17}/></button></div>
    {!ready&&!error&&!(mode==='backend'&&backend.error)&&<div className="stage-message"><LoaderCircle className="spin" size={28}/><h2>Opening the kitchen</h2><p>{loadStatus}</p></div>}
    {(error||(mode==='backend'&&!environment&&backend.error))&&<div className="stage-message" role="alert"><TriangleAlert size={28}/><h2>The room couldn’t load</h2><p>{error||backend.error}</p><div className="row"><button className="primary" onClick={()=>{backend.refresh();setRetry(v=>v+1)}}>Try again</button><button onClick={()=>changeMode('demo')}>Open illustrative demo</button></div></div>}
    {showPov&&<div className={`pov-frame ${povDrag??''}`} title="Drag to move, drag the corner to resize, double-click to reset" style={inset?{left:inset.x,top:viewSize.height-inset.y-inset.height,width:inset.width,height:inset.height}:{right:POV_HOME.right,bottom:POV_HOME.bottom,width:`${POV_HOME.widthFraction*100}%`,aspectRatio:String(POV_HOME.aspect)}} onPointerDown={povPointerDown} onPointerMove={povPointerMove} onPointerUp={povPointerUp} onPointerCancel={povPointerUp} onDoubleClick={e=>{if(!(e.target as HTMLElement).closest('button'))setPovLayout({...POV_HOME})}}><span className="pov-resize" aria-hidden="true"/><span className="pov-label">{povSwap?'Room view':`What ${selected.name} sees`}</span><div className="pov-buttons"><button className="icon" aria-label="Swap robot POV and main view" title="Swap views" onClick={()=>setPovSwap(v=>!v)}><ArrowLeftRight size={15}/></button><button className="icon" aria-label="Hide robot POV" title="Hide robot POV" onClick={()=>{setPovVisible(false);setPovSwap(false)}}><EyeOff size={15}/></button></div></div>}
    <div className="stage-bottom ws-notes">
     <div className="stack">{visualWarning&&<div className="float" role="status">{visualWarning}</div>}
      {mode==='backend'&&ready&&!replay&&!experimentOpen&&<div className="float" role="status"><strong>{replayPending?'Loading the run. ':'No run to show yet. '}</strong>{replayStatus} {!replayPending&&<button className="link" onClick={()=>{backend.refresh();setReplayRetry(v=>v+1)}}>Check again</button>}</div>}
      {flying&&<div className="float"><b>Fly mode.</b> WASD move · Space / Shift up &amp; down · Drag or click to look · Scroll for speed · Esc or F to exit</div>}
      {layer!=='scan'&&<div className="float">{layer==='collisions'?(mode==='backend'?'Backend collision geometry':'Reference mesh'):mode==='demo'?'Illustrative reach envelope':'No reach evaluation supplied'}</div>}</div>
     {replay&&!povVisible&&ready&&wide&&<button onClick={()=>setPovVisible(true)}><Eye size={15}/>What the robot sees</button>}
    </div>
   </div>
   <div className="player replay-bar"><button disabled={!canPlay} className="primary icon play-button" aria-label={playing?'Pause replay':'Play replay'} onClick={play}>{playing?<Pause size={18} fill="currentColor"/>:<Play size={18} fill="currentColor"/>}</button><div className="replay-caption"><strong>{selected.name}</strong><small>{planner}</small></div><input aria-label="Replay timeline" type="range" min="0" disabled={!canPlay} max={duration||1} step=".01" value={time} onChange={e=>{const next=Number(e.target.value);clock.current.time=next;setTime(next)}}/><output className="replay-time">{Math.floor(time)} / {Math.ceil(duration)} s</output><button aria-label={`Playback speed ${speed}x`} onClick={()=>setSpeed(speed===.5?1:speed===1?2:.5)}>{speed}×</button><button className="icon" aria-label="Toggle fullscreen" onClick={fullscreen}><Expand size={17}/></button></div>
  </section>
  <aside className="panel ws-results" aria-label="Results">
   <div className="panel-body">
    <div className="section"><h2>{shownTask?`Who can “${shownTask.charAt(0).toLowerCase()+shownTask.slice(1)}”?`:'Choose a robot'}</h2>
     <div role="radiogroup" aria-label="Choose a robot" className="ws-robots" id="robot-options">{ROBOTS.map(r=><label className="robot-option" key={r.id}><input type="radio" name="robot" disabled={experimentOpen} value={r.id} checked={robot===r.id} onChange={()=>chooseRobot(r.id)}/><RobotArt robot={r.id}/><span>{r.name}<small>{r.type}</small></span>{badge(r.id)}</label>)}</div></div>
    {mode==='demo'?<div className="section"><h3>{selected.name}: illustrative results</h3><p>{selected.description}</p><dl className="facts">{DEMO_CHECKS.map((label,i)=><div key={label}><dt>{label}</dt><dd>{[selected.reach,selected.clearance,selected.drawer][i]}</dd></div>)}</dl></div>
    :<div className="section task-verdict"><h3>{replay?.cleaningKit?`${selected.name} with a simulated arm`:`How ${selected.name} did`}</h3>
      {replay?.verdict?<VerdictView verdict={replay.verdict}/>:<p className="hint">{replayPending?'Loading the run…':experimentOpen||activeTask?replayStatus:replay?'This run came without a verdict.':'Pick or run a chore to see how this robot does.'}</p>}
      <small>{planner}. {replayStatus}</small></div>}
    <p className="hint">Geometry checks do not prove task success. Nothing here ran on a physical robot.</p>
   </div>
   <div className="panel-foot"><div className="row"><button className="grow report-button" aria-label="Open run report" disabled={!replay} onClick={()=>setModal('report')}><Activity size={16}/>Run report</button><button className="grow compare-button" disabled={experimentOpen} onClick={()=>setModal('compare')}>Side by side</button></div></div>
  </aside>
 </div>
 {toast&&<Toast onClose={()=>setToast('')}><span>{toast}</span></Toast>}
 {modal==='report'&&replay&&<Dialog title="Run report" wide onClose={()=>setModal(null)}><RunReport replay={replay}/></Dialog>}
 {modal==='compare'&&<Dialog wide title={activeTask?`Who can “${activeTask.task}”?`:'Find the right robot'} onClose={()=>setModal(null)}><p className="ws-intro">{mode==='demo'?'Compare illustrative sample profiles.':activeTask?'Planned rollouts for the same task, reviewed against the saved collision geometry.':'Choose a robot to load its published replay. Select or run a task to compare verdicts.'}</p><div className="comparison-grid">{ROBOTS.map(r=>{const result=compareResults[r.id];return <div className="comparison-card" key={r.id}><RobotArt robot={r.id} size={120}/><h3>{r.name}</h3><small>{r.type}</small>{mode==='demo'?<dl className="facts"><div><dt>Counter reach</dt><dd>{r.reach}</dd></div><div><dt>Aisle clearance</dt><dd>{r.clearance}</dd></div><div><dt>Drawer opening</dt><dd>Not tested</dd></div></dl>:activeTask?<div className="comparison-verdict">{result==='loading'||result===undefined?<p>Loading…</p>:result==='missing'?<p>Not run</p>:result.verdict?<VerdictView verdict={result.verdict} compact/>:<p>No verdict supplied</p>}</div>:<p>No task selected</p>}<button className={robot===r.id?'':'primary'} onClick={()=>{chooseRobot(r.id);setModal(null)}}>{robot===r.id?'Selected':'Watch '+r.name}</button></div>})}</div></Dialog>}
 {modal==='help'&&<Dialog title="Moving around the kitchen" onClose={()=>setModal(null)}><dl className="facts"><div><dt>Orbit the room</dt><dd>Left drag</dd></div><div><dt>Pan the room</dt><dd>Right drag</dd></div><div><dt>Zoom in or out</dt><dd>Scroll or pinch</dd></div><div><dt>Reset, top view</dt><dd>H, T</dd></div><div><dt>Fly camera</dt><dd>F, then WASD, Space, Shift</dd></div><div><dt>Play or pause</dt><dd>Space in the viewer</dd></div></dl><p className="ws-intro">Choose a robot to load its run, then play or scrub the timeline. Collision view shows the saved collision geometry. Saved SimReady objects are visual replacements; their interactions have not been validated against robot replay. A run must match the exact revision of the room it was made for.</p></Dialog>}
 {modal==='settings'&&<Dialog title="Viewer settings" onClose={()=>setModal(null)}><div className="stack ws-settings"><label className="check"><input type="checkbox" checked={cutaway} onChange={e=>setCutaway(e.target.checked)}/>Cutaway view</label><label className="check"><input type="checkbox" checked={trimScan} onChange={e=>setTrimScan(e.target.checked)}/>Trim scan to room</label><label className="check"><input type="checkbox" checked={routeVisible} onChange={e=>setRouteVisible(e.target.checked)}/>Show robot route</label><label className="check"><input type="checkbox" checked={follow} onChange={e=>{setFollow(e.target.checked);if(e.target.checked)simulation.current?.focus()}}/>Follow robot</label><label className="field">Playback speed<ReuiSelect value={speed} onChange={e=>setSpeed(Number(e.target.value))}><option value="0.5">0.5×</option><option value="1">1×</option><option value="2">2×</option></ReuiSelect></label></div></Dialog>}
 </Shell>
}
