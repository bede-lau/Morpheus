import {ReuiSelect} from './reui-dropdown';
import { Brand } from './brand';
import React, { useEffect, useRef, useState } from 'react';
import { Activity, ArrowDownToLine, ArrowLeftRight, ArrowUpRight, Box, Eye, EyeOff, Gamepad2, Sparkles, Check, ChevronRight, CircleHelp, Crosshair, Expand, Info, Layers3, LoaderCircle, Maximize2, Minus, MousePointer2, Pause, Pencil, Play, RotateCcw, Route, Settings2, SlidersHorizontal, TriangleAlert, Upload, X } from 'lucide-react';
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
const POV_LAYOUT_KEY='morpheus.pov-layout';
function loadPovLayout():InsetLayout{try{const raw=localStorage.getItem(POV_LAYOUT_KEY);if(raw){const v=JSON.parse(raw);if([v.widthFraction,v.right,v.bottom].every(Number.isFinite))return {...POV_INSET,widthFraction:v.widthFraction,right:v.right,bottom:v.bottom}}}catch{/* storage unavailable */}return {...POV_INSET}}
function VerdictView({verdict,compact=false}:{verdict:Verdict;compact?:boolean}){return <div className={`verdict ${compact?'compact':''}`}><span className={`verdict-pill ${verdict.status}`}>{STATUS_LABEL[verdict.status]}</span><p className="verdict-summary">{verdict.summary}</p><ol className="verdict-steps">{verdict.steps.map((s,i)=><li key={i} className={s.status}><span className="step-mark" aria-label={s.status}>{s.status==='done'?'✓':s.status==='failed'?'✗':'–'}</span><span><b>{s.name}</b>{s.note&&<small>{s.note}</small>}</span></li>)}</ol>{verdict.planner&&<span className="verdict-planner">Planner: {verdict.planner}</span>}</div>}
function download(data:unknown,name:string){const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
function RobotArt({robot,large=false}:{robot:RobotId;large?:boolean}){return <svg className={`robot-art ${large?'large':''}`} viewBox="0 0 100 130" role="img" aria-label={`${ROBOTS.find(r=>r.id===robot)!.name} illustration`}>
 <defs><linearGradient id={`metal-${robot}-${large}`}><stop stopColor="#d7dddd"/><stop offset=".4" stopColor="#9ca8a8"/><stop offset="1" stopColor="#e6e9e7"/></linearGradient></defs>
 <ellipse cx="50" cy="120" rx="32" ry="5" fill="#233e3210"/>
 {robot==='stretch'?<g strokeLinejoin="round"><path d="M27 103 64 100 77 110 67 121 28 120 20 111Z" fill="#303737"/><path d="M27 103 64 100 72 108 35 112Z" fill="#8d9998"/><ellipse cx="27" cy="115" rx="6" ry="9" fill="#202727"/><ellipse cx="69" cy="115" rx="5" ry="8" fill="#202727"/><path d="M40 105V13h9v91Z" fill="#333a3a"/><path d="M44 103V17" stroke="#9aa5a4" strokeWidth="2"/><path d="M37 12h16v8H37Z" fill="#252c2c"/><path d="M46 48h12l18-6" fill="none" stroke="#5e6969" strokeWidth="8"/><path d="m57 47 17-5" stroke={`url(#metal-${robot}-${large})`} strokeWidth="5"/><path d="m74 41 9 1 2 5m-8-3 4 5" fill="none" stroke="#242b2a" strokeWidth="4"/><circle cx="49" cy="48" r="5" fill="#aab6b4"/><path d="M40 113h11" stroke="#6fba9a" strokeWidth="2"/></g>:robot==='go2'?<g strokeLinecap="round" strokeLinejoin="round"><path d="m26 68-7 19 9 21m44-40 9 16-5 24" fill="none" stroke="#424c4c" strokeWidth="7"/><path d="m33 73-3 21-8 16m39-36 7 19 13 13" fill="none" stroke="#9da9a7" strokeWidth="7"/><path d="m20 59 48-6 15 9-6 17-52-1Z" fill="#626e6d"/><path d="m23 58 44-5 8 8-48 5Z" fill="#c4ccca"/><path d="m77 60 13 6-3 13-13-3Z" fill="#333e3d"/><circle cx="85" cy="69" r="2" fill="#7ec8a4"/></g>:<g strokeLinecap="round" strokeLinejoin="round"><circle cx="50" cy="16" r="9" fill="#2a3332"/><path d="M38 30h24l4 34H34Z" fill={`url(#metal-${robot}-${large})`}/><path d="M40 64h20l-2 22H42Z" fill="#303838"/><path d="M38 32l-12 26 4 18m32-44 12 26-4 18" fill="none" stroke="#3a4443" strokeWidth="7"/><path d="M42 86l-5 30m21-30 5 30" fill="none" stroke="#3b4544" strokeWidth="9"/><path d="M31 117h12m14 0h12" stroke="#262d2d" strokeWidth="5"/><path d="M45 20h10" stroke="#6fba9a" strokeWidth="2"/></g>}
 </svg>}
function Modal({title,onClose,children}:{title:string;onClose:()=>void;children:React.ReactNode}){
 const ref=useRef<HTMLDialogElement>(null);
 useEffect(()=>{const dialog=ref.current;dialog?.showModal();return()=>dialog?.close()},[]);
 return <dialog ref={ref} className="m-dialog" onCancel={onClose} onClick={e=>{if(e.target===ref.current)onClose()}}><div className="dialog-heading"><h2>{title}</h2><button className="m-icon" aria-label="Close dialog" onClick={onClose}><X size={19}/></button></div>{children}</dialog>
}
export default function App(){
 const host=useRef<HTMLDivElement>(null),viewport=useRef<HTMLElement>(null),viewer=useRef<RoomViewer|null>(null),simulation=useRef<RobotScene|null>(null),importInput=useRef<HTMLInputElement>(null);
 const [mode,setMode]=useState<'backend'|'demo'>('backend');
 const backend=useBackend(mode==='backend'),environment=backend.environment;
 const environmentKey=environment?`${environment.id}:${environment.revision}`:'';
 const [ready,setReady]=useState(false),[error,setError]=useState(''),[loadStatus,setLoadStatus]=useState('Connecting to your environment…'),[retry,setRetry]=useState(0),[visualWarning,setVisualWarning]=useState('');
 const [robot,setRobot]=useState<RobotId>(()=>ROBOTS.find(r=>r.id===new URLSearchParams(location.search).get('robot'))?.id??'stretch'),[replay,setReplay]=useState<Replay|null>(null),[replayStatus,setReplayStatus]=useState('Waiting for environment'),[replayPending,setReplayPending]=useState(false),[replayRetry,setReplayRetry]=useState(0),[replayOrigin,setReplayOrigin]=useState<'api'|'import'|'demo'|null>(null);
 const [playing,setPlaying]=useState(false),[time,setTime]=useState(0),[speed,setSpeed]=useState(1),[layer,setLayer]=useState('scan'),[follow,setFollow]=useState(false),[routeVisible,setRouteVisible]=useState(true),[cutaway,setCutaway]=useState(true),[trimScan,setTrimScan]=useState(true),[exporting,setExporting]=useState(false);
 const [step,setStep]=useState(0),[modal,setModal]=useState<'compare'|'help'|'settings'|'report'|null>(null),[toast,setToast]=useState(''),[name,setName]=useState('Environment'),[renaming,setRenaming]=useState(false),[thumbnail,setThumbnail]=useState('');
 const [objectStatus,setObjectStatus]=useState('Checking saved objects…'),[objectCount,setObjectCount]=useState(0);
 const pov=useRef<RobotPov|null>(null),[povSwap,setPovSwap]=useState(false),[povVisible,setPovVisible]=useState(true),[flying,setFlying]=useState(false);
 const [povLayout,setPovLayout]=useState<InsetLayout>(loadPovLayout),[povDrag,setPovDrag]=useState<'move'|'resize'|null>(null),[viewSize,setViewSize]=useState({width:0,height:0});
 const povDragRef=useRef<{kind:'move'|'resize';x:number;y:number;layout:InsetLayout}|null>(null);
 const insetLayout=viewSize.width?clampInset(povLayout,viewSize.width,viewSize.height):povLayout;
 const inset=viewSize.width?insetRect(viewSize.width,viewSize.height,insetLayout):null;
 function povPointerDown(e:React.PointerEvent<HTMLDivElement>){if(e.button!==0||!viewSize.width)return;const target=e.target as HTMLElement;if(target.closest('button'))return;e.preventDefault();const kind=target.closest('.pov-resize')?'resize':'move';povDragRef.current={kind,x:e.clientX,y:e.clientY,layout:insetLayout};setPovDrag(kind);e.currentTarget.setPointerCapture(e.pointerId)}
 function povPointerMove(e:React.PointerEvent<HTMLDivElement>){const d=povDragRef.current;if(!d)return;const dx=e.clientX-d.x,dy=e.clientY-d.y;setPovLayout(d.kind==='move'?moveInset(d.layout,dx,dy,viewSize.width,viewSize.height):resizeInset(d.layout,dx,viewSize.width,viewSize.height))}
 function povPointerUp(e:React.PointerEvent<HTMLDivElement>){if(!povDragRef.current)return;povDragRef.current=null;setPovDrag(null);if(e.currentTarget.hasPointerCapture(e.pointerId))e.currentTarget.releasePointerCapture(e.pointerId)}
 function toggleFly(){const fly=pov.current?.fly;if(!fly)return;if(fly.enabled)fly.disable();else{setFollow(false);fly.enable();host.current?.focus()}}
 function exitFly(){pov.current?.fly.disable()}
 const [taskText,setTaskText]=useState(PRESET_TASKS[0]),[taskList,setTaskList]=useState<TaskSummary[]>([]),[taskListStatus,setTaskListStatus]=useState(''),[activeTask,setActiveTask]=useState<{slug:string;task:string}|null>(null),[planning,setPlanning]=useState<'one'|'all'|null>(null),[taskNonce,setTaskNonce]=useState(0);
 const envelopeCache=useRef(new Map<string,Replay>());
 const [compareResults,setCompareResults]=useState<Partial<Record<RobotId,Replay|'missing'|'loading'>>>({});
 const savedObjects=useRef<SavedObjectLayer|null>(null);
 const duration=replay?.duration??0;
 const clock=useRef({time:0,playing:false,speed:1,duration:0});clock.current={time,playing,speed,duration};
 const selected=ROBOTS.find(r=>r.id===robot)!;
 const availability=environment?.replays[robot];
 const canPlay=ready&&!!replay&&!replayPending&&(mode==='demo'||!backend.error);
 const statusText=mode==='demo'?'Demo workspace':backend.error?'Backend unavailable':backend.pending&&!environment?'Connecting':'Backend connected';
 useEffect(()=>{let cancelled=false;let animation=0;let last=0;let lastPublish=0;let thumbnailTimer=0;let view:RoomViewer|null=null;
   setReady(false);setError('');setVisualWarning('');setReplay(null);setPlaying(false);setTime(0);setThumbnail('');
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
       thumbnailTimer=window.setTimeout(()=>{if(cancelled)return;view!.renderer.render(view!.scene,view!.camera);setThumbnail(view!.renderer.domElement.toDataURL('image/jpeg',.7));},1200);
     };
     void initialize().catch(e=>{if(!cancelled)setError(e instanceof Error?e.message:String(e))});
     const tick=(now:number)=>{const delta=last?Math.min((now-last)/1000,.1):0;last=now;const c=clock.current;
       if(c.playing&&!document.hidden){c.time=Math.min(c.duration,c.time+delta*c.speed);if(c.time>=c.duration){c.playing=false;setPlaying(false);if(c.duration>0)setModal('report')}if(now-lastPublish>70||!c.playing){setTime(c.time);lastPublish=now}}
       simulation.current?.update(c.time);animation=requestAnimationFrame(tick);
     };animation=requestAnimationFrame(tick);
   }catch(e){setError(`3D rendering is unavailable. ${String(e)}`)}
   return()=>{cancelled=true;clearTimeout(thumbnailTimer);cancelAnimationFrame(animation);pov.current?.dispose();pov.current=null;simulation.current?.dispose();simulation.current=null;view?.dispose();viewer.current=null;};
 },[mode,environmentKey,retry]);
 useEffect(()=>{
   const controller=new AbortController();setReplay(null);simulation.current?.clearReplay();setPlaying(false);setTime(0);setReplayOrigin(null);setReplayPending(false);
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
 },[mode,environmentKey,robot,ready,availability?.status,availability?.url,replayRetry,activeTask?.slug,taskNonce]);
 useEffect(()=>{envelopeCache.current.clear()},[environmentKey]);
 useEffect(()=>{
   if(mode!=='backend'||!ready||!environment)return;const controller=new AbortController();
   void fetchTasks(controller.signal,environment.id).then(list=>{if(controller.signal.aborted)return;setTaskList(list);setTaskListStatus(list.length?'':'No prerendered tasks yet.')}).catch(e=>{if(!controller.signal.aborted){setTaskList([]);setTaskListStatus(/404/.test(String(e))||/not found/i.test(String(e))?'The task service is not available yet.':`Tasks unavailable: ${e instanceof Error?e.message:String(e)}`)}});
   return()=>controller.abort();
 },[mode,ready,environmentKey,taskNonce,replayRetry]);
 useEffect(()=>{
   if(modal!=='compare'||mode!=='backend'||!activeTask||!environment){setCompareResults({});return}
   const controller=new AbortController();const initial:Partial<Record<RobotId,Replay|'missing'|'loading'>>={};
   for(const {id}of ROBOTS){const key=`${environment.revision}/${activeTask.slug}/${id}`,cached=envelopeCache.current.get(key);initial[id]=cached??'loading';
     if(!cached)void fetchTaskEnvelope(activeTask.slug,id,environment,controller.signal).then(env=>{envelopeCache.current.set(key,env.replay);if(!controller.signal.aborted)setCompareResults(r=>({...r,[id]:env.replay}))}).catch(()=>{if(!controller.signal.aborted)setCompareResults(r=>({...r,[id]:'missing'}))});}
   setCompareResults(initial);return()=>controller.abort();
 },[modal,mode,activeTask?.slug,environmentKey,taskNonce]);
 useEffect(()=>{pov.current?.setSwap(povSwap)},[povSwap,ready]);
 useEffect(()=>{pov.current?.setEnabled(povVisible)},[povVisible,ready]);
 useEffect(()=>{const el=host.current;if(!el)return;const measure=()=>setViewSize({width:el.clientWidth,height:el.clientHeight});measure();const observer=new ResizeObserver(measure);observer.observe(el);return()=>observer.disconnect()},[]);
 useEffect(()=>{pov.current?.setLayout(insetLayout)},[insetLayout.right,insetLayout.bottom,insetLayout.widthFraction,ready]);
 useEffect(()=>{try{localStorage.setItem(POV_LAYOUT_KEY,JSON.stringify({widthFraction:povLayout.widthFraction,right:povLayout.right,bottom:povLayout.bottom}))}catch{/* storage unavailable */}},[povLayout]);
 useEffect(()=>{
   if(mode!=='backend'||!ready||!environment||!viewer.current)return;
   const controller=new AbortController(),objects=new SavedObjectLayer(viewer.current);savedObjects.current=objects;objects.root.visible=layer!=='collisions';
   let revision=-1,busy=false;
   const refresh=async()=>{if(busy)return;busy=true;try{const data=parseSavedObjects(await getJson('/api/objects/scene'+envQuery(environment.id),controller.signal),environment);if(controller.signal.aborted)return;if(data.revision!==revision){await objects.load(data);if(controller.signal.aborted)return;revision=data.revision;simulation.current?.setCarriedObjects(objects)}setObjectCount(data.replacements.length);setObjectStatus(data.replacements.length?`${data.replacements.length} SimReady objects · visual replacements · interactions unvalidated`:'No saved SimReady replacements');}catch(e){if(!controller.signal.aborted)setObjectStatus(`Saved objects unavailable: ${e instanceof Error?e.message:String(e)}`)}finally{busy=false}};
   setObjectStatus('Checking saved objects…');setObjectCount(0);void refresh();const interval=setInterval(()=>void refresh(),15000);
   return()=>{controller.abort();clearInterval(interval);simulation.current?.setCarriedObjects(null);objects.dispose();savedObjects.current=null};
 },[mode,ready,environmentKey,environment?.visual.sourceSha256,replayRetry]);
 useEffect(()=>{if(savedObjects.current)savedObjects.current.root.visible=layer!=='collisions'},[layer,ready,environmentKey]);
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
 function changeMode(next:'backend'|'demo'){setActiveTask(null);setPlaying(false);setReplay(null);simulation.current?.clearReplay();setMode(next);setLayer('scan')}
 function play(){if(!canPlay)return;if(time>=duration)setTime(0);setPlaying(p=>!p)}
 function goStep(index:number){setStep(index);if(index===1)document.getElementById('robot-options')?.scrollIntoView({block:'nearest'});if(index===2){setLayer(mode==='demo'?'reach':'collisions');setToast(mode==='demo'?'Showing illustrative checks.': 'Showing saved collision geometry. Robot task evaluation has not been supplied.')}}
 async function report(){
   if(mode==='backend'&&environment){setExporting(true);try{const response=await fetch(`/api/environments/${encodeURIComponent(environment.id)}/bundle.zip`);if(!response.ok)throw new Error('The environment bundle could not be exported.');const url=URL.createObjectURL(await response.blob());const a=document.createElement('a');a.href=url;a.download='morpheus-environment.zip';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);setToast('Backend environment bundle exported.')}catch(e){setToast(String(e))}finally{setExporting(false)}return;}
   download({version:1,room:name,robot:selected.name,source:'demo',tasks:DEMO_CHECKS,evaluationStatus:'not-evaluated',scaleVerified:false,note:'Illustrative UI preview. No robot task evaluation has been performed.'},'morpheus-preview-report.json');setToast('Preview report exported as JSON.');
 }
 async function importReplay(file?:File){if(!file)return;try{if(file.size>20*1024*1024)throw new Error('Use a replay smaller than 20 MB.');const data=JSON.parse(await file.text());const next=mode==='backend'?(environment?parseBackendReplay(data,environment,robot):(()=>{throw new Error('Load a backend environment first.')})()):parseReplay(data);if(mode==='demo'&&next.source!=='demo')throw new Error('Connect to the backend environment to load a real rollout with its revision envelope.');setReplay(next);setRobot(next.robot);setReplayOrigin('import');setReplayStatus('Imported trajectory · matching environment revision');setPlaying(false);setTime(0);setToast('Replay imported.')}catch(e){setToast(e instanceof Error?e.message:'Could not import replay.')}}
 function saveReplay(){if(!replay)return;download(mode==='backend'&&environment?{environmentId:environment.id,environmentRevision:environment.revision,replay}:replay,'morpheus-replay.json');setToast('Replay saved as JSON.')}
 async function fullscreen(){try{if(document.fullscreenElement)await document.exitFullscreen();else await viewport.current?.requestFullscreen()}catch{setToast('Fullscreen is unavailable in this browser.')}}
 return <div className="m-app">
 <header className="m-header"><a href="/" className="m-brand"><Brand inverse/></a><ChevronRight className="header-chevron" size={19}/><a href="/?view=objects" className="objects-link">Replace scan objects<ArrowUpRight size={13}/></a><div className="m-breadcrumb">Spaces <span>/</span><strong>{name}</strong></div><span className="preview-badge"><i/> {statusText}</span><button className="m-icon header-help" aria-label="Help and controls" onClick={()=>setModal('help')}><CircleHelp size={18}/></button></header>
 <aside className="m-sidebar" aria-label="Room and robot configuration">
  <nav className="m-steps" aria-label="Evaluation steps">{['Room','Robots','Evaluate'].map((label,i)=><button key={label} className={step===i?'active':''} onClick={()=>goStep(i)} aria-current={step===i?'step':undefined}><span>0{i+1}</span>{label}{step===i&&<ChevronRight size={15}/>}</button>)}</nav>
  <section className="room-section"><div className="section-title">{renaming?<input autoFocus aria-label="Room name" value={name} maxLength={40} onChange={e=>setName(e.target.value)} onBlur={()=>{setRenaming(false);if(!name.trim())setName('Sample kitchen')}} onKeyDown={e=>{if(e.key==='Enter')e.currentTarget.blur()}}/>:<h2>{name}</h2>}<button className="m-icon" aria-label="Rename room" onClick={()=>setRenaming(true)}><Pencil size={14}/></button></div><span className="demo-badge">{mode==='demo'?'Demo environment':'Saved backend environment'}</span><button className="room-preview" onClick={()=>simulation.current?.home()} aria-label="Reset kitchen view">{thumbnail?<img src={thumbnail} alt="Preview of the rendered kitchen scan"/>:<div className="thumbnail-placeholder"><Box size={32}/></div>}<span><ScanIcon/> 3D room scan</span></button><div className="room-meta"><span><i className="status-dot"/> {ready?'Scene loaded':'Loading scene'}</span><span>{mode==='backend'?`${environment?.scene.objects.length??0} shapes${objectCount>0?` · ${objectCount} real object${objectCount>1?'s':''}`:''}`:'500k splats'}</span></div><div className="backend-controls">{mode==='backend'&&<><label>Environment<ReuiSelect aria-label="Backend environment" value={environment?.id??''} onChange={e=>backend.select(e.target.value)}><option value="" disabled>Select environment</option>{backend.catalogue.map(item=><option key={item.id} value={item.id}>{item.name}</option>)}</ReuiSelect></label>{environment&&<small title={environment.revision}>Revision {environment.revision.slice(0,10)}</small>}<button onClick={()=>{backend.refresh();setReplayRetry(v=>v+1)}}><RotateCcw size={12}/>Refresh backend</button>{backend.error&&<p role="alert">{backend.error}</p>}</>}<button onClick={()=>changeMode(mode==='backend'?'demo':'backend')}>{mode==='backend'?'Open illustrative demo':'Connect to backend'}</button></div></section>
  <section className="robot-section" id="robot-options"><div className="section-title"><h2>Task robots</h2><a className="section-count" href="/?view=robots">3D library ↗</a></div><div role="radiogroup" aria-label="Choose a robot">{ROBOTS.map(r=><label className={`robot-option ${robot===r.id?'selected':''}`} key={r.id}><input type="radio" name="robot" value={r.id} checked={robot===r.id} onChange={()=>chooseRobot(r.id)}/><RobotArt robot={r.id}/><span>{r.name}<small>{r.type}</small></span><i className="radio-mark">{robot===r.id&&<span/>}</i></label>)}</div></section>
  <section className={`tasks-section task-panel ${mode!=='backend'?'disabled':''}`}><div className="section-title"><h2>Task</h2><span className="section-count">{activeTask?'Active':'None'}</span></div>
   {mode!=='backend'&&<p className="task-note">Tasks run against a saved backend environment. Connect to the backend to plan a rollout.</p>}
   <fieldset disabled={mode!=='backend'||!environment||!!planning}><label className="task-input"><span>Tell the robot what to do</span><textarea rows={2} maxLength={MAX_TASK_LENGTH} value={taskText} placeholder="e.g. wipe the table" onChange={e=>setTaskText(e.target.value.slice(0,MAX_TASK_LENGTH))} onKeyDown={e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();void runTask('one')}}}/><small>{taskText.length}/{MAX_TASK_LENGTH}</small></label>
   <div className="task-chips">{PRESET_TASKS.map(t=><button key={t} type="button" className={taskText===t?'selected':''} onClick={()=>setTaskText(t)}>{t}</button>)}</div>
   <div className="task-actions"><button type="button" className="m-button primary" disabled={!taskText.trim()} onClick={()=>void runTask('one')}>{planning==='one'?<LoaderCircle className="spin" size={14}/>:<Sparkles size={14}/>}Run on this robot</button><button type="button" className="m-button outline" disabled={!taskText.trim()} onClick={()=>void runTask('all')}>{planning==='all'?<LoaderCircle className="spin" size={14}/>:null}Run on all robots</button></div></fieldset>
   {mode==='backend'&&<div className="task-list" role="listbox" aria-label="Prerendered tasks"><button role="option" aria-selected={!activeTask} className={!activeTask?'selected':''} onClick={()=>selectTask(null)}><span>Latest published rollout</span><small>Environment default</small></button>{taskList.map(item=><button role="option" aria-selected={activeTask?.slug===item.slug} key={item.slug} className={activeTask?.slug===item.slug?'selected':''} onClick={()=>selectTask(item)}><span>{item.task}</span><small>{ROBOTS.filter(r=>item.robots[r.id]).map(r=>r.name).join(' · ')||'No robots yet'}</small></button>)}{activeTask&&!taskList.some(t=>t.slug===activeTask.slug)&&<button role="option" aria-selected className="selected"><span>{activeTask.task}</span><small>Planned this session</small></button>}{taskListStatus&&<p className="task-note">{taskListStatus}</p>}</div>}
   <button className="m-button primary compare-button" onClick={()=>setModal('compare')}>Compare robots<ArrowUpRight size={16}/></button></section>
  <a className="builder-link" href="/?view=builder"><SlidersHorizontal size={14}/> Prepare environment<ArrowUpRight size={13}/></a>
 </aside>
 <main className={`m-workspace ${replay&&povVisible&&ready?'has-pov':''}`} ref={viewport} aria-label="Interactive 3D environment">
  <div className="m-viewport" ref={host} tabIndex={0} aria-label="3D kitchen. Drag to orbit, right drag to pan, scroll to zoom. Press H to reset, T for top view, F to fly." onKeyDown={e=>{if(e.key.toLowerCase()==='f'){e.preventDefault();toggleFly();return}if(e.key.toLowerCase()==='h'){exitFly();simulation.current?.home()}if(e.key.toLowerCase()==='t'){exitFly();simulation.current?.top()}if(e.code==='Space'&&!pov.current?.fly.enabled){e.preventDefault();if(canPlay)play()}}}/>
  <div className="scene-heading"><span className="eyebrow">YOUR WORKSPACE</span><h1>{name}</h1><span className="scene-subtitle"><i className="status-dot"/> {ready?(mode==='backend'?'Saved environment · live connection':'Demo environment'):'Preparing your environment'}</span></div>
  <div className="view-switch" role="group" aria-label="Scene display">{['scan','collisions','reach'].map(v=><button aria-pressed={layer===v} key={v} className={layer===v?'selected':''} onClick={()=>setLayer(v)}>{v==='scan'?'Scan':v==='collisions'?'Collisions':'Reach'}</button>)}</div>
  <div className="scene-tools"><button className="m-icon" aria-label="Reset camera" title="Reset camera (H)" onClick={()=>{exitFly();simulation.current?.home()}}><RotateCcw size={17}/></button><button className="m-icon" aria-label="Top view" title="Top view (T)" onClick={()=>{exitFly();simulation.current?.top()}}><Layers3 size={17}/></button><span/><button className={`m-icon ${flying?'selected':''}`} aria-label="Fly camera" aria-pressed={flying} title="Fly camera (F): WASD, Space, Shift, mouse look" onClick={toggleFly}><Gamepad2 size={18}/></button><button className={`m-icon ${follow?'selected':''}`} aria-label="Follow robot" aria-pressed={follow} title="Follow robot" onClick={()=>{exitFly();setFollow(v=>!v);if(!follow)simulation.current?.focus()}}><Crosshair size={18}/></button><button className={`m-icon ${routeVisible?'selected':''}`} aria-label="Show route" aria-pressed={routeVisible} title="Show route" onClick={()=>setRouteVisible(v=>!v)}><Route size={18}/></button></div>
  <div className="scene-mode-label" style={inset&&replay&&povVisible&&ready&&inset.y<141?(inset.x>260?{right:viewSize.width-inset.x+14}:{bottom:inset.y+inset.height+10}):undefined}><span className="status-dot"/>{layer==='collisions'?(mode==='backend'?'Backend collision geometry':'Reference mesh'):layer==='reach'?(mode==='demo'?'Illustrative reach envelope':'No reach evaluation supplied'):mode==='demo'?'Sample scan · demo trajectory':replay?'Backend environment · robot rollout':'Backend environment · awaiting replay'}</div>
  {!ready&&!error&&!(mode==='backend'&&backend.error)&&<div className="scene-loading"><LoaderCircle className="spin" size={28}/><h2>Opening your space</h2><p>{loadStatus}</p><div className="loading-bar"/></div>}
  {(error||(mode==='backend'&&!environment&&backend.error))&&<div className="scene-loading error" role="alert"><TriangleAlert size={28}/><h2>The room couldn’t load</h2><p>{error||backend.error}</p><button className="m-button primary" onClick={()=>{backend.refresh();setRetry(v=>v+1)}}>Try again</button><a href="/?view=builder">Open environment builder</a></div>}
  {replay&&povVisible&&ready&&<div className={`pov-frame ${povDrag??''}`} style={inset?{left:inset.x,top:viewSize.height-inset.y-inset.height,width:inset.width,height:inset.height}:{right:POV_INSET.right,bottom:POV_INSET.bottom,width:`${POV_INSET.widthFraction*100}%`,aspectRatio:String(POV_INSET.aspect)}} onPointerDown={povPointerDown} onPointerMove={povPointerMove} onPointerUp={povPointerUp} onPointerCancel={povPointerUp} onDoubleClick={e=>{if(!(e.target as HTMLElement).closest('button'))setPovLayout({...POV_INSET})}}><span className="pov-resize" aria-hidden="true"/><span className="pov-hint">Drag to move · corner to resize · double-click to reset</span><span className="pov-label">{povSwap?'ORBIT VIEW':`ROBOT POV · ${selected.name}`}</span><div className="pov-buttons"><button className="m-icon" aria-label="Swap robot POV and main view" title="Swap views" onClick={()=>setPovSwap(v=>!v)}><ArrowLeftRight size={14}/></button><button className="m-icon" aria-label="Hide robot POV" title="Hide robot POV" onClick={()=>{setPovVisible(false);setPovSwap(false)}}><EyeOff size={14}/></button></div></div>}
  {replay&&!povVisible&&ready&&<button className="pov-show" onClick={()=>setPovVisible(true)}><Eye size={13}/>Robot POV</button>}
  {povSwap&&replay&&povVisible&&<div className="pov-main-label">ROBOT POV · {selected.name}</div>}
  <div className="viewport-bottom">{mode==='backend'&&ready&&<a className="object-status" href="/?view=objects"><Box size={12}/>{objectStatus}<ArrowUpRight size={12}/></a>}{visualWarning&&<div className="visual-warning" role="status">{visualWarning}</div>}{mode==='backend'&&ready&&!replay&&<div className="replay-empty" role="status"><Info size={16}/><div><strong>{replayPending?'Loading robot replay':'Awaiting robot replay'}</strong><span>{replayStatus}</span></div><button onClick={()=>{backend.refresh();setReplayRetry(v=>v+1)}}>Check again</button></div>}{(()=>{const ev=currentEvent(replay,time);return ev?<div className="event-caption" role="status" aria-live="polite" key={ev.label+ev.time}>{ev.label}</div>:null})()}{flying?<div className="orbit-hint fly-hint"><Gamepad2 size={13}/><span><b>Fly mode</b></span><i/><span>WASD move</span><i/><span>Space / Shift up &amp; down</span><i/><span>Drag or click to look</span><i/><span>Scroll for speed</span><i/><span>Esc or F to exit</span></div>:<div className="orbit-hint"><MousePointer2 size={13}/><span>Drag to orbit</span><i/> <span>Scroll to zoom</span><i/><span>Right drag to pan</span><span className="axis-tag">Z ↑</span></div>}<div className="replay-bar"><button disabled={!canPlay} className="play-button" aria-label={playing?'Pause replay':'Play replay'} onClick={play}>{playing?<Pause size={18} fill="currentColor"/>:<Play size={18} fill="currentColor"/>}</button><div className="replay-caption"><strong>{replay?.task?`“${replay.task}”`:'Simulation replay'}</strong><span>{mode==='demo'?'Illustrative motion':replay?.physics?'Recorded MuJoCo run':replay?.verdict?'Scripted simulation preview':replay?(replayOrigin==='api'?'Backend trajectory':'Imported trajectory'):'Awaiting rollout'}</span></div><input aria-label="Replay timeline" type="range" min="0" disabled={!canPlay} max={duration||1} step=".01" value={time} style={{'--progress':`${duration?time/duration*100:0}%`} as React.CSSProperties} onChange={e=>{const next=Number(e.target.value);clock.current.time=next;setTime(next)}}/><span className="replay-time">{Math.floor(time).toString().padStart(2,'0')}<span> / {Math.ceil(duration)}s</span></span><button className="m-icon report-button" aria-label="Open run report" title="Run report: post-run telemetry" disabled={!replay} onClick={()=>setModal('report')}><Activity size={18}/></button><button className="speed-button" aria-label={`Playback speed ${speed}x`} onClick={()=>setSpeed(speed===.5?1:speed===1?2:.5)}>{speed}×</button><button className="m-icon" aria-label="Toggle fullscreen" onClick={fullscreen}><Expand size={18}/></button></div></div>
 </main>
 <aside className="m-results" aria-label="Room compatibility"><div className="results-heading"><span className="eyebrow">ROOM INSIGHTS</span><h2>Room compatibility</h2><p>{mode==='demo'?'Illustrative results':replay?.physics?'Recorded MuJoCo run':replay?.verdict?'Scripted simulation preview':'Backend environment'}</p></div><div className="featured-robot"><RobotArt robot={robot} large/><div><span className="robot-tag">SELECTED ROBOT</span><h3>{selected.name}</h3><p>{replay?.cleaningKit?'Quadruped + simulated arm':selected.type}</p><span className="sample-tag">{replay?'Preview geometry':'No rollout yet'}</span></div></div>
 {mode==='demo'?<div className="compatibility-list">{DEMO_CHECKS.map((label,i)=>{const value=[selected.reach,selected.clearance,selected.drawer][i];const kind=value==='Reachable'?'pass':value==='Tight'||value==='Review'?'warn':'neutral';return <div className="compatibility-row" key={label}><span className="check-icon">{i===0?<span className="counter-icon"/>:i===1?<Maximize2 size={20} strokeWidth={1.2}/>:<span className="drawer-icon"/>}</span><span>{label}</span><strong className={kind}>{kind==='pass'?<Check size={14}/>:kind==='warn'?<TriangleAlert size={15}/>:<Minus size={14}/>}<span>{value}</span></strong></div>})}</div>
 :<div className="compatibility-list task-verdict"><div className="verdict-heading"><span className="eyebrow">TASK</span><h3>{replay?.task||activeTask?.task||'No task selected'}</h3></div>{replay?.verdict?<VerdictView verdict={replay.verdict}/>:<p className="task-note">{replayPending?'Loading rollout…':activeTask?replayStatus:'Pick or run a task to see how this robot does.'}</p>}</div>}
 <section className="why-section"><h3>{mode==='demo'?'Why this robot':'Environment checks'}</h3>{mode==='demo'?<p>{selected.description}</p>:<dl className="backend-checks"><dt>MuJoCo compile</dt><dd>{String(environment?.validation.compile??'Not run')}</dd><dt>Floor contact probe</dt><dd>{String((environment?.validation.dropProbe as {status?:string})?.status??'Not run')}</dd><dt>Physical scale</dt><dd>{environment?.scene.source.scaleConfirmed?'Verified':'Assumed'}</dd></dl>}<div className="demo-note"><Info size={15}/><span>{mode==='demo'?'Demo motion and checks.':replayStatus}</span></div></section>
 <div className="results-bottom"><p><Info size={14}/> Geometry checks do not prove task success.</p><button className="m-button outline" disabled={exporting||(mode==='backend'&&!environment)} onClick={()=>void report()}><ArrowDownToLine size={17}/>{exporting?'Exporting…':mode==='demo'?'Export preview report':'Export environment'}</button><button className="m-button text" disabled={!replay} onClick={saveReplay}>Save replay</button><button className="import-link" onClick={()=>importInput.current?.click()}><Upload size={12}/>Import replay</button><input ref={importInput} type="file" accept=".json,application/json" hidden onChange={e=>{void importReplay(e.target.files?.[0]);e.target.value=''}}/></div>
 </aside>
 <footer className="m-footer"><span><Info size={13}/> {mode==='demo'?'Sample scene':'Backend environment'} <b>·</b> {environment?.scene.source.scaleConfirmed&&mode==='backend'?'Scale verified':'Scale requires verification'}</span><span className="footer-middle"><i className="status-dot"/> {statusText}</span><div><span className="render-label">3D VIEWER</span><button className="m-icon" aria-label="Viewer settings" onClick={()=>setModal('settings')}><Settings2 size={16}/></button></div></footer>
 {toast&&<div className="m-toast" role="status"><Info size={17}/>{toast}<button className="m-icon" aria-label="Dismiss notification" onClick={()=>setToast('')}><X size={15}/></button></div>}
 {modal==='report'&&replay&&<Modal title="Run report" onClose={()=>setModal(null)}><RunReport replay={replay} onClose={()=>setModal(null)}/></Modal>}
 {modal==='compare'&&<Modal title={activeTask?`Who can “${activeTask.task}”?`:'Find the right robot'} onClose={()=>setModal(null)}><p className="dialog-intro">{mode==='demo'?'Compare illustrative sample profiles.':activeTask?'Planned rollouts for the same task, reviewed against the saved collision geometry.':'Choose a robot to load its published replay. Select or run a task to compare verdicts.'}</p><div className="comparison-grid">{ROBOTS.map(r=>{const result=compareResults[r.id];return <div className={`comparison-card ${robot===r.id?'selected':''}`} key={r.id}><RobotArt robot={r.id} large/><h3>{r.name}</h3><p>{r.type}</p>{mode==='demo'?<dl><dt>Counter reach</dt><dd>{r.reach}</dd><dt>Aisle clearance</dt><dd>{r.clearance}</dd><dt>Drawer opening</dt><dd>Not tested</dd></dl>:activeTask?<div className="comparison-verdict">{result==='loading'||result===undefined?<p className="task-note">Loading…</p>:result==='missing'?<p className="task-note">Not run</p>:result.verdict?<VerdictView verdict={result.verdict} compact/>:<p className="task-note">No verdict supplied</p>}</div>:<dl><dt>Task verdict</dt><dd>No task selected</dd></dl>}<button className={`m-button ${robot===r.id?'primary':'outline'}`} onClick={()=>{chooseRobot(r.id);setModal(null)}}>{robot===r.id?'Selected':'Select'}</button></div>})}</div></Modal>}
 {modal==='help'&&<Modal title="Explore your space" onClose={()=>setModal(null)}><div className="help-grid"><span>Orbit the room</span><b>Left drag</b><span>Pan the room</span><b>Right drag</b><span>Zoom in or out</span><b>Scroll / pinch</b><span>Reset / top view</span><b>H / T</b><span>Fly camera (creative mode)</span><b>F, then WASD + Space / Shift</b><span>Play or pause</span><b>Space in the viewer</b></div><p className="dialog-intro">Select a robot to load its backend rollout, then play or scrub the timeline. The demo is available separately through Open illustrative demo. Follow robot keeps it in view. Collision view displays the backend’s saved collision geometry. Saved SimReady objects are visual replacements; their interactions have not been validated against robot replay.</p><p className="dialog-intro">The connected scene is read from the environment backend. Real replays must match its exact revision. Robot geometry remains a preview model until robot assets are supplied. The separate demo uses illustrative motion. The environment builder remains available for geometry preparation.</p></Modal>}
 {modal==='settings'&&<Modal title="Viewer settings" onClose={()=>setModal(null)}><label className="settings-row">Cutaway view<input type="checkbox" checked={cutaway} onChange={e=>setCutaway(e.target.checked)}/></label><label className="settings-row">Trim scan to room<input type="checkbox" checked={trimScan} onChange={e=>setTrimScan(e.target.checked)}/></label><label className="settings-row">Show robot route<input type="checkbox" checked={routeVisible} onChange={e=>setRouteVisible(e.target.checked)}/></label><label className="settings-row">Follow robot<input type="checkbox" checked={follow} onChange={e=>{setFollow(e.target.checked);if(e.target.checked)simulation.current?.focus()}}/></label><label className="settings-row">Playback speed<ReuiSelect value={speed} onChange={e=>setSpeed(Number(e.target.value))}><option value="0.5">0.5×</option><option value="1">1×</option><option value="2">2×</option></ReuiSelect></label><a className="m-button outline" href="/?view=builder">Open environment builder<ArrowUpRight size={16}/></a></Modal>}
 </div>
}
function ScanIcon(){return <Box size={12}/>}
