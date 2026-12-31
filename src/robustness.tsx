import React, { useEffect, useRef, useState } from 'react';
import { getJson } from './backend';

const TASK_DESTINATION:{[t:string]:string}={bowl:'sink',cup:'table',plate:'counter'};
const DEFAULT_ASSET_CATEGORIES=new Set(['bowl','cup','plate','mug','spoon']);

/** Keep destinationIds valid after a supporting region is removed. */
export function destinationsAfterRemove(destinationIds:Record<string,string|null|undefined>,surfaces:{id:string;kind:string}[],removedId:string){
 return Object.fromEntries(Object.entries(destinationIds||{}).map(([task,id])=>[task,id===removedId?(surfaces.find(s=>s.kind===TASK_DESTINATION[task])?.id??null):id]));
}

/** Match the backend default asset pool (bowl/cup/plate/mug/spoon). */
export function defaultAssetIds(assets:{id:string;category:string}[]){
 return assets.filter(a=>DEFAULT_ASSET_CATEGORIES.has(a.category)).map(a=>a.id);
}

/** Normal Import replay must stay off while Robustness owns the workspace scene. */
export function canImportReplay(experimentOpen:boolean){
 return !experimentOpen;
}

/** Intersect saved assetIds with the current catalogue; fall back to defaults when empty. */
export function restoreAssetSelection(savedIds:unknown,assets:{id:string;category:string}[],tasks:string[]){
 const catalogue=new Set(assets.map(a=>a.id));
 const requested=Array.isArray(savedIds)?savedIds.filter((id):id is string=>typeof id==='string'):[];
 const removed=requested.filter(id=>!catalogue.has(id));
 const kept=requested.filter(id=>catalogue.has(id));
 const assetIds=kept.length?kept:defaultAssetIds(assets);
 const missingTasks=tasks.filter(t=>!assets.some(a=>assetIds.includes(a.id)&&a.category===t));
 return {assetIds,removed,missingTasks};
}

function readStored(key:string){
 try{return localStorage.getItem(key)}catch{return null}
}

/** Never restore stale geometry or a damaged draft on top of a fresh room. */
export function experimentConfig(data:any,saved:any){
 const valid=(config:any)=>Array.isArray(config?.tasks)&&config.tasks.every((task:string)=>Object.hasOwn(TASK_DESTINATION,task))&&
  Array.isArray(config.robots)&&config.robots.every((robot:string)=>['stretch','go2','g1'].includes(robot))&&
  config.targetIds&&config.destinationIds&&Array.isArray(config.surfaces)&&config.surfaces.every((s:any)=>
    typeof s?.id==='string'&&typeof s.kind==='string'&&typeof s.reviewed==='boolean'&&Number.isFinite(s.height)&&
    Array.isArray(s.bounds)&&s.bounds.length===4&&s.bounds.every(Number.isFinite));
 if(!valid(data)||!Array.isArray(data.source?.replacements)||!Array.isArray(data.assets)){
  throw new Error('The worker returned invalid experiment settings.');
 }
 if(!valid(saved)||saved.environmentRevision!==data.environmentRevision||saved.source?.revision!==data.source.revision)return data;
 return {...data,...saved,source:data.source,assets:data.assets};
}

export function experimentKeys(ownerKey?:string){
 const suffix=ownerKey===undefined?'':':'+ownerKey;
 return {run:'morpheus-experiment'+suffix,config:'morpheus-experiment-config'+suffix};
}

export function experimentId(value:unknown):string{
 return typeof value==='string'&&/^[0-9a-f]{32}$/.test(value)?value:'';
}

const api='/api/experiments';
const activeStatuses=new Set(['running','queued','cancelling']);
const terminalStatuses=new Set(['completed','cancelled','interrupted','error','failed']);
const replayable=new Set(['completed','partial','failed']);
const message=(reason:unknown)=>reason instanceof Error?reason.message:String(reason);

type Trial={scenario:number;task:string;robot:string;status:string;error?:string};
type Report={
 id:string;status:string;results:Trial[];total?:number;error?:string;resumable?:boolean;errorCode?:string;
 generationExhausted?:number;generationRejections?:number;
 summary?:Record<string,{completed:number;evaluated:number;errors:number;wilson95?:number[]|null}>;
};

export function storageLimitReached(report:Report){
 return report.errorCode==='storage_limit'||report.error==='Experiment storage limit reached';
}

export function experimentHeading(report:Report){
 if(storageLimitReached(report))return 'Storage limit reached';
 if(report.status==='completed'&&!report.results.length&&(report.generationExhausted??0)>0)return 'No valid layouts';
 return report.status;
}

export function canResumeExperiment(report:Report){
 return terminalStatuses.has(report.status)&&report.status!=='completed'&&report.resumable!==false&&!storageLimitReached(report);
}

export function trialPath(id:string,trial:Trial){
 if(!experimentId(id)||!Number.isInteger(trial.scenario)||trial.scenario<0||trial.scenario>9999||
    !Object.hasOwn(TASK_DESTINATION,trial.task)||!['stretch','go2','g1'].includes(trial.robot)){
  throw new Error('Invalid experiment trial.');
 }
 return api+'/'+id+'/trial-'+String(trial.scenario).padStart(4,'0')+'-'+trial.task+'-'+trial.robot;
}

export function checkTrial(data:any,row:Trial){
 const trial=data?.trial;
 if(!replayable.has(row.status)||trial?.scenario!==row.scenario||trial?.task!==row.task||
    trial?.robot!==row.robot||trial?.status!==row.status||data.scenario?.index!==row.scenario||
    !Array.isArray(data.scenario.objects)||trial.envelope?.replay?.robot!==row.robot){
  throw new Error('Replay does not match the selected trial.');
 }
 return data;
}

export function checkReport(data:any,id:string):Report{
 if(!experimentId(id)||data?.id!==id||!Array.isArray(data.results)||
    !(activeStatuses.has(data.status)||terminalStatuses.has(data.status))){
  throw new Error('The worker returned an invalid or mismatched experiment report.');
 }
 for(const row of data.results){
  trialPath(id,row);
  if(!replayable.has(row.status)&&row.status!=='error')throw new Error('The worker returned an invalid trial status.');
 }
 for(const group of Object.values(data.summary??{}) as any[]){
  if(!group||![group.completed,group.evaluated,group.errors].every(Number.isInteger)||
     (group.wilson95!=null&&(!Array.isArray(group.wilson95)||!group.wilson95.every(Number.isFinite)))){
   throw new Error('The worker returned an invalid experiment summary.');
  }
 }
 return data;
}

/** Reopening a panel only reads progress. A failed request stops polling until reconnect. */
export function followExperiment(id:string,update:(report:Report)=>void,failed:(error:string)=>void){
 if(!experimentId(id))throw new Error('Invalid experiment ID.');
 const controller=new AbortController();
 let timer:ReturnType<typeof setTimeout>|undefined;
 async function refresh(){
  try{
   const data=await getJson(api+'/'+id,controller.signal);
   if(controller.signal.aborted)return;
   const next=checkReport(data,id);
   update(next);
   if(activeStatuses.has(next.status))timer=setTimeout(refresh,1500);
  }catch(error){
   if(!controller.signal.aborted)failed(message(error));
  }
 }
 void refresh();
 return ()=>{controller.abort();clearTimeout(timer)};
}

class UnconfirmedStart extends Error{
 constructor(message:string,readonly workerMessage?:string){super(message)}
}

export async function postExperiment(path:string,body:unknown={},signal?:AbortSignal){
 const timeout=AbortSignal.timeout(60000);
 let response:Response;
 try{
  response=await fetch(api+path,{
   method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body),
   signal:signal?AbortSignal.any([signal,timeout]):timeout,
  });
 }catch(error){
  if(path!==''||signal?.aborted)throw error;
  throw new UnconfirmedStart('Could not confirm the start. The experiment may already be running. '+message(error));
 }
 const data=await response.json().catch(()=>null);
 if(!response.ok||!data){
  const problem=data?.error||'Experiment request failed ('+response.status+').';
  const uncertain=path===''&&(response.ok||response.status>=500||response.status===408);
  if(uncertain)throw new UnconfirmedStart(problem+' The experiment may already be running.',typeof data?.error==='string'?data.error:undefined);
  throw new Error(problem);
 }
 if(path===''&&!experimentId(data.id))throw new UnconfirmedStart('The worker did not return a valid experiment ID. A run may already be active.');
 return data;
}

type Launch={id:string;notice?:string}|{pending:string;notice?:string};

export function pendingExperiment(key:string){
 return experimentId(readStored(key+':pending'));
}

export function forgetStart(key:string,requestId:string){
 if(pendingExperiment(key)===requestId)localStorage.removeItem(key+':pending');
}

function saveExperiment(key:string,id:string,requestId?:string):{id:string;notice?:string}{
 try{
  // A delayed response must never replace another tab's newer receipt.
  if(!requestId||pendingExperiment(key)===requestId){
   localStorage.setItem(key,id);
   if(requestId)forgetStart(key,requestId);
  }
  return {id};
 }catch{return {id,notice:'This browser could not save the experiment ID. Keep this panel open to follow the run.'}}
}

/** Reserve a visitor-specific receipt before sending. A stale tab follows the existing job. */
export async function startExperiment(key:string,current:string,config:object,signal:AbortSignal,hosted:boolean):Promise<Launch>{
 if(!hosted)return saveExperiment(key,(await postExperiment('',config,signal)).id);
 function reserve():Launch|{clientRequestId:string}{
  signal.throwIfAborted();
  const pending=pendingExperiment(key);
  if(pending)return {pending};
  const saved=experimentId(readStored(key));
  if(saved&&saved!==current)return {id:saved,notice:'Another tab started an experiment. Showing that run.'};
  const clientRequestId=Array.from(crypto.getRandomValues(new Uint8Array(16)),n=>n.toString(16).padStart(2,'0')).join('');
  try{localStorage.setItem(key+':pending',clientRequestId)}catch{/* verify the write before sending */}
  if(pendingExperiment(key)!==clientRequestId){
   throw new Error('Cannot save a recovery key in this browser. Check browser storage before starting an experiment.');
  }
  return {clientRequestId};
 }
 const unavailable='Cannot coordinate experiment launches across tabs. Use a browser that allows Web Locks to start a new experiment. Saved reports are still available.';
 let claim:ReturnType<typeof reserve>;
 try{
  if(!globalThis.navigator?.locks)throw new Error(unavailable);
  claim=await navigator.locks.request(key,{signal},reserve);
 }catch(error){
  if(error instanceof DOMException&&error.name==='SecurityError')throw new Error(unavailable);
  throw error;
 }
 if(!('clientRequestId' in claim))return claim;
 const {clientRequestId}=claim;
 try{
  const {id}=await postExperiment('',{...config,clientRequestId},signal);
  return saveExperiment(key,id,clientRequestId);
 }catch(error){
  if(signal.aborted)throw error;
  if(error instanceof UnconfirmedStart){
   return error.workerMessage?{pending:clientRequestId,notice:error.workerMessage}:{pending:clientRequestId};
  }
  forgetStart(key,clientRequestId);
  throw error;
 }
}

/** Never resubmit a launch to find out whether its response was lost. */
export async function recoverExperiment(key:string,requestId:string,signal:AbortSignal){
 if(!experimentId(requestId))throw new Error('Invalid experiment recovery key.');
 const data:any=await getJson(api+'/requests/'+requestId,signal);
 signal.throwIfAborted();
 if(!experimentId(data?.id)||!(activeStatuses.has(data.status)||terminalStatuses.has(data.status))){
  throw new Error('The worker did not confirm the experiment.');
 }
 return saveExperiment(key,data.id,requestId);
}

function download(value:unknown,name:string){
 const blob=value instanceof Blob?value:new Blob([JSON.stringify(value,null,2)],{type:'application/json'});
 const url=URL.createObjectURL(blob);
 const a=document.createElement('a');a.href=url;a.download=name;a.click();
 setTimeout(()=>URL.revokeObjectURL(url),1000);
}

type RobustnessProps={
 ownerKey?:string;
 onStarted:()=>void;
 onSurfaces:(surfaces:any[])=>void;
 onPreview:(data:any)=>Promise<void>;
 onTrial:(data:any)=>Promise<void>;
 onClose:()=>void;
};

// A changed visitor must never render the previous visitor's state, even for one frame.
export default function Robustness(props:RobustnessProps){
 return <ExperimentPanel key={experimentKeys(props.ownerKey).run} {...props}/>;
}

function ExperimentPanel({ownerKey,onPreview,onTrial,onClose,onSurfaces,onStarted}:RobustnessProps){
 const keys=experimentKeys(ownerKey);
 const [pending,setPending]=useState(()=>ownerKey===undefined?'':pendingExperiment(keys.run));
 const [lookup,setLookup]=useState(0),[lookupError,setLookupError]=useState('');
 const [startNotice,setStartNotice]=useState('');
 const [config,setConfig]=useState<any>(null);
 const [id,setId]=useState(()=>pending?'':experimentId(readStored(keys.run)));
 const [snapshot,setReport]=useState<Report|null>(null);
 const [error,setError]=useState(''),[busy,setBusy]=useState(false);
 const [loadError,setLoadError]=useState(''),[pollError,setPollError]=useState('');
 const [collapsed,setCollapsed]=useState(false),[pollToken,setPollToken]=useState(0);
 const [defaultsToken,setDefaultsToken]=useState(0);
 const action=useRef<AbortController|null>(null);
 const panel=useRef<HTMLElement>(null);
 useEffect(()=>()=>action.current?.abort(),[]);
 useEffect(()=>{
  const controller=new AbortController();
  void getJson(api+'/defaults',controller.signal).then((data:any)=>{
   if(controller.signal.aborted)return;
   let saved:any=null;
   try{saved=JSON.parse(readStored(keys.config)||'null')}catch{/* ignore invalid storage */}
   const current=experimentConfig(data,saved);
   const restored=restoreAssetSelection(current.assetIds,current.assets||[],current.tasks);
   const notices:string[]=[];
   if(restored.removed.length)notices.push('Removed unavailable assets: '+restored.removed.join(', '));
   if(restored.missingTasks.length)notices.push('No prepared asset remains for: '+restored.missingTasks.join(', '));
   if(notices.length)setError(notices.join('. '));
   setConfig({...current,assetIds:restored.assetIds});
  }).catch(e=>{if(!controller.signal.aborted)setLoadError(message(e))});
  return ()=>controller.abort();
 },[keys.config,defaultsToken]);
 useEffect(()=>{
  if(!config)return;
  onSurfaces(config.surfaces);
  // Refresh the catalogue and scene from the worker on every open.
  const saved=ownerKey===undefined?config:{...config,assets:undefined,source:{revision:config.source.revision}};
  try{localStorage.setItem(keys.config,JSON.stringify(saved))}catch{/* storage unavailable */}
 },[config,keys.config,ownerKey]);

 const report=snapshot?.id===id?snapshot:null;
 const running=!!report&&activeStatuses.has(report.status);
 const awaiting=!!id&&!report;
 // Surface progress or errors even after scrolling through a long configuration.
 useEffect(()=>{
  if(error||loadError||pollError||awaiting||pending)panel.current?.scrollTo({top:0});
 },[error,loadError,pollError,awaiting,pending]);
 useEffect(()=>{
  if(!pending)return;
  const controller=new AbortController();
  void recoverExperiment(keys.run,pending,controller.signal).then(next=>{
   if(controller.signal.aborted)return;
   // A previous trial may have been opened while the first lookup was unavailable.
   onStarted();
   setPending('');setLookupError('');setId(next.id);reconnect();
   if(next.notice)setError(next.notice);
  }).catch(e=>{
   if(controller.signal.aborted)return;
   setLookupError(message(e));
   setId(experimentId(readStored(keys.run)));
  });
  return ()=>controller.abort();
 },[keys.run,pending,lookup]);
 useEffect(()=>{
  if(!id)return;
  return followExperiment(id,next=>{setReport(next);setPollError('')},reason=>{
   setReport(null);setPollError(reason);
  });
 },[id,pollToken]);

 function reconnect(){
  setPollError('');setReport(null);setPollToken(v=>v+1);
 }
 function forget(){
  if(readStored(keys.run)===id)try{localStorage.removeItem(keys.run)}catch{/* storage unavailable */}
  setId('');setPollError('');setReport(null);setError('');onStarted();
 }
 async function act(fn:(signal:AbortSignal)=>Promise<void>){
  if(action.current)return;
  const controller=new AbortController();
  action.current=controller;
  setBusy(true);setError('');
  try{await fn(controller.signal)}
  catch(e){if(!controller.signal.aborted)setError(message(e))}
  finally{action.current=null;if(!controller.signal.aborted)setBusy(false)}
 }
 const selectedAssets=config?.assetIds||defaultAssetIds(config?.assets||[]);
 async function preview(signal:AbortSignal){
  const data=await postExperiment('/preview',{...config,assetIds:selectedAssets},signal);
  if(signal.aborted)return;
  if(data.config?.environmentRevision!==config.environmentRevision||data.config?.source?.revision!==config.source.revision){
   throw new Error('The room or object scene changed. Reload the configuration.');
  }
  if(data.scenario?.status!=='valid'||!Array.isArray(data.scenario.objects))throw new Error('No valid layout found. Adjust reviewed regions or clutter.');
  await onPreview(data);
 }
 async function start(signal:AbortSignal){
  if(pending)return;
  const next=await startExperiment(keys.run,id,{...config,assetIds:selectedAssets},signal,ownerKey!==undefined);
  if(signal.aborted)return;
  if('pending' in next){
   setId('');setLookupError('');setStartNotice(next.notice??'');setPending(next.pending);
  }else{
   if(next.notice)setError(next.notice);
   setId(next.id);
  }
  reconnect();onStarted();
 }
 async function control(command:'cancel'|'resume',signal:AbortSignal){
  try{
   const data=await postExperiment('/'+id+'/'+command,{},signal);
   if(data.id!==id)throw new Error('The worker did not confirm the selected experiment.');
  }finally{
   // A lost control response can still have changed the worker's state.
   if(!signal.aborted)reconnect();
  }
 }
 async function exportResults(kind:'csv'|'export',signal:AbortSignal){
  const path=api+'/'+id+'/'+kind;
  if(kind==='csv'){
   const response=await fetch(path,{signal:AbortSignal.any([signal,AbortSignal.timeout(30000)]),cache:'no-store'});
   if(!response.ok||!response.headers.get('content-type')?.startsWith('text/csv'))throw new Error('CSV unavailable.');
   const blob=await response.blob();
   if(!signal.aborted)download(blob,'morpheus-experiment.csv');
  }else{
   const data:any=await getJson(path,signal);
   if(signal.aborted)return;
   checkReport(data?.report,id);
   download(data,'morpheus-experiment-results.json');
  }
 }
 async function replay(row:Trial,signal:AbortSignal){
  const data=await getJson(trialPath(id,row),signal);
  if(!signal.aborted)await onTrial(checkTrial(data,row));
 }
 return <section ref={panel} className="experiment-panel" data-collapsed={collapsed} aria-label="Robustness experiments"
  onClickCapture={event=>{
   // A fast response can move a different command under the second click.
   if(event.detail>1&&event.target instanceof Element&&event.target.closest('button')){
    event.preventDefault();event.stopPropagation();
   }
  }}>
 <div className="experiment-heading">
  <button aria-expanded={!collapsed} onClick={()=>{
   // On phones and tablets the setup column scrolls with the page.
   if(!collapsed&&window.matchMedia('(max-width:1180px)').matches)window.scrollTo({top:0});
   setCollapsed(!collapsed);
  }}>{collapsed?'Show experiments':'Hide panel'}</button>
  <button disabled={busy} onClick={onClose}>Close and restore room</button>
 </div>
 <div className="stack" hidden={collapsed}>
 <h2>Robustness</h2>
 {error&&<p role="alert">{error}</p>}
 {pending&&(lookupError?<div role="alert">
  {startNotice&&<p>{startNotice}</p>}
  <p>Could not confirm the new experiment. {lookupError} Starting again could duplicate it.</p>
  <button disabled={busy} onClick={()=>{setId('');setLookupError('');setLookup(n=>n+1)}}>Check start again</button>
  <button disabled={busy} onClick={()=>{
   try{forgetStart(keys.run,pending);setPending('');setLookupError('')}
   catch{setLookupError('Could not clear the recovery key. Check browser storage.')}
  }}>Allow a new experiment</button>
  {id&&<p>The report below is from the previous saved experiment.</p>}
 </div>:<p role="status">Checking whether the experiment started…</p>)}
 {busy&&<p role="status">Waiting for the experiment worker…</p>}
 {!config&&!loadError&&<p role="status">Loading experiment settings…</p>}
 {loadError&&<div role="alert">Could not load the experiment settings. {loadError}
  <button onClick={()=>{setLoadError('');setDefaultsToken(n=>n+1)}}>Retry settings</button>
 </div>}
 {awaiting&&!pollError&&<p role="status">Checking experiment progress…</p>}
 {pollError&&<div role="alert">
  <p>Could not verify the saved run. {pollError} The worker may still be running.</p>
  <button disabled={busy} onClick={reconnect}>Reconnect</button>
  <button disabled={busy} onClick={forget}>Forget this run in this browser</button>
  <p>Forgetting a run leaves the experiment on the worker.</p>
 </div>}
 {report&&<>
  <h3 className="experiment-status">{experimentHeading(report)}</h3>
  {experimentHeading(report)==='No valid layouts'&&<p role="status">No trials ran. Change the seed or adjust the support regions, then preview the layout before trying again.</p>}
  {storageLimitReached(report)?<p role="alert">This run cannot resume. {report.error&&report.error!=='Experiment storage limit reached'
    ?report.error:'Export saved results before starting a new experiment with fewer repetitions or objects.'}</p>
   :report.error&&<p role="alert">{report.error}</p>}
  <p role="status">{report.results.length} {report.total!=null?'/ '+report.total:''} trials recorded</p>
  <p>Generation exhausted: {report.generationExhausted??(running?'pending':'unknown')} · rejected placements: {report.generationRejections??(running?'pending':'unknown')}</p>
  {!pending&&(report.status!=='cancelling'&&running||canResumeExperiment(report))&&
   <button disabled={busy} onClick={()=>void act(signal=>control(running?'cancel':'resume',signal))}>
    {running?'Cancel':'Resume pending trials'}
   </button>}
  {running&&ownerKey===undefined&&
   <button disabled={busy} onClick={()=>void act(signal=>control('resume',signal))}>Recover after server restart</button>}
  <button disabled={busy} onClick={()=>void act(signal=>exportResults('export',signal))}>Export JSON</button>
  <button disabled={busy} onClick={()=>void act(signal=>exportResults('csv',signal))}>Export CSV</button>
  <div className="experiment-summary"><table><thead><tr><th>Task / robot</th><th>Complete / evaluated</th><th>95% interval</th><th>Errors</th></tr></thead>
   <tbody>{Object.entries(report.summary||{}).map(([key,r])=>
    <tr key={key}><td>{key}</td><td>{r.completed}/{r.evaluated}</td>
     <td>{r.wilson95?.map(v=>(100*v).toFixed(1)+'%').join('–')||'—'}</td><td>{r.errors}</td></tr>
   )}</tbody>
  </table></div>
  <p className="hint">Intervals apply to the configured layout distribution. Physical reliability remains unverified.</p>
  <details><summary>Failure reasons and metrics by outcome</summary>
   <pre style={{whiteSpace:"pre-wrap"}}>{JSON.stringify(report.summary,null,2)}</pre>
  </details>
  <details><summary>Inspect individual trials</summary>
   {report.results.map(row=><div key={trialPath(id,row)}>
    <button disabled={busy||!replayable.has(row.status)} onClick={()=>void act(signal=>replay(row,signal))}>
     #{row.scenario} {row.task} / {row.robot}: {row.status}
    </button>
    {row.error&&<small>{row.error}</small>}
   </div>)}
  </details>
 </>}
 <p className="hint">These simulations measure geometric feasibility across randomized layouts. They do not validate grasps, full-arm collisions or physical reliability. Only Stretch checks the carried object’s path.</p>
 {config&&<fieldset disabled={busy||running||awaiting} style={{display:'grid',gap:12}}>
 <label>Repetitions per task <input type="number" min={1} max={1000} value={config.repetitions} onChange={e=>setConfig({...config,repetitions:Number(e.target.value)})}/></label>
 <label>Seed <input type="number" min={0} value={config.seed} onChange={e=>setConfig({...config,seed:Number(e.target.value)})}/></label>
 <label>Maximum added clutter <input type="number" min={0} max={10} value={config.distractors} onChange={e=>setConfig({...config,distractors:Number(e.target.value)})}/></label>
 <div>Tasks {['bowl','cup','plate'].map(t=><label key={t} style={{display:'block'}}><input type="checkbox" checked={config.tasks.includes(t)} onChange={e=>setConfig({...config,tasks:e.target.checked?[...config.tasks,t]:config.tasks.filter((v:string)=>v!==t)})}/>{t} → {TASK_DESTINATION[t]}</label>)}</div>
 <div>Robots {['stretch','go2','g1'].map(r=><label key={r} style={{display:'block'}}><input type="checkbox" checked={config.robots.includes(r)} onChange={e=>setConfig({...config,robots:e.target.checked?[...config.robots,r]:config.robots.filter((v:string)=>v!==r)})}/>{r}</label>)}</div>
 <details><summary>Target identities</summary>{config.tasks.map((t:string)=><label key={t} style={{display:'block'}}>{t}<select value={config.targetIds[t]||''} onChange={e=>setConfig({...config,targetIds:{...config.targetIds,[t]:e.target.value||null}})}><option value="">New synthetic instance</option>{config.source.replacements.filter((o:any)=>o.asset?.category===t).map((o:any)=><option key={o.id} value={o.id}>{o.id}</option>)}</select><span> Destination </span><select value={config.destinationIds[t]||''} onChange={e=>setConfig({...config,destinationIds:{...config.destinationIds,[t]:e.target.value}})}>{config.surfaces.filter((s:any)=>s.kind===TASK_DESTINATION[t]).map((s:any)=><option key={s.id} value={s.id}>{s.id}</option>)}</select></label>)}</details><details><summary>Eligible prepared assets</summary>{config.assets.map((a:any)=><label key={a.id} style={{display:'block'}}><input type="checkbox" checked={selectedAssets.includes(a.id)} onChange={e=>{const current=selectedAssets;setConfig({...config,assetIds:e.target.checked?[...current,a.id]:current.filter((v:string)=>v!==a.id)})}}/>{a.name} ({a.category})</label>)}</details>
 <p>Review each supporting region in world metres. Bounds are [min X, min Y, max X, max Y]. Remove unsuitable regions. The sink region is a landing surface, not fluid simulation.</p>
 {config.surfaces.map((s:any,i:number)=><div key={s.id} style={{borderBottom:'1px solid #ddd',paddingBottom:8}}><b>{s.id} ({s.kind})</b><button onClick={()=>{const surfaces=config.surfaces.filter((_:any,n:number)=>n!==i);setConfig({...config,surfaces,destinationIds:destinationsAfterRemove(config.destinationIds,surfaces,s.id)})}}>Remove</button>
 <fieldset className="experiment-bounds"><legend>Bounds in metres</legend>
  {s.bounds.map((v:number,j:number)=><label key={j}>{['Min X','Min Y','Max X','Max Y'][j]}
   <input type="number" step="0.01" value={v} onChange={e=>{const surfaces=[...config.surfaces];const bounds=[...s.bounds];bounds[j]=Number(e.target.value);surfaces[i]={...s,bounds,reviewed:false};setConfig({...config,surfaces})}}/>
  </label>)}
 </fieldset>
 <label>Top height <input type="number" step="0.01" value={s.height} onChange={e=>{const surfaces=[...config.surfaces];surfaces[i]={...s,height:Number(e.target.value),reviewed:false};setConfig({...config,surfaces})}}/></label>
 <label><input type="checkbox" checked={s.reviewed} onChange={e=>{const surfaces=[...config.surfaces];surfaces[i]={...s,reviewed:e.target.checked};setConfig({...config,surfaces})}}/> I reviewed this region</label></div>)}
 <button disabled={!!pending} onClick={()=>void act(preview)}>Preview seed layout</button>
 {pending&&<p className="hint">Review the unconfirmed start above before running another experiment.</p>}
 <button className="primary" disabled={!!pending} onClick={()=>void act(start)}>Run experiment</button>
 <button onClick={()=>download({...config,assetIds:selectedAssets},'morpheus-experiment-config.json')}>Export configuration for CLI</button>
 </fieldset>}
 </div>
 </section>
}
