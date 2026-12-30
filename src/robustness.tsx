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

async function post(path:string,body:unknown={}) {
 const response=await fetch('/api/experiments'+path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
 const data=await response.json(); if(!response.ok)throw new Error(data.error); return data;
}
function download(value:unknown,name:string){const url=URL.createObjectURL(new Blob([JSON.stringify(value,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}
export default function Robustness({onPreview,onTrial,onClose,onSurfaces,onStarted}:{onStarted:()=>void;onSurfaces:(surfaces:any[])=>void;onPreview:(data:any)=>Promise<void>;onTrial:(data:any)=>Promise<void>;onClose:()=>void}){
 const [config,setConfig]=useState<any>(null),[id,setId]=useState(()=>readStored('morpheus-experiment')||''),[report,setReport]=useState<any>(null),[error,setError]=useState(''),[busy,setBusy]=useState(false);
 const [collapsed,setCollapsed]=useState(false),[pollToken,setPollToken]=useState(0);
 const session=useRef(0);
 useEffect(()=>()=>{session.current+=1},[]);
 useEffect(()=>{let live=true;void getJson('/api/experiments/defaults').then(data=>{if(!live)return;let saved:any=null;try{saved=JSON.parse(readStored('morpheus-experiment-config')||'null')}catch{}const current:any=data;const merged=saved?.environmentRevision===current.environmentRevision&&saved?.source?.revision===current.source.revision?{...saved,source:current.source,assets:current.assets}:current;const tasks=Array.isArray(merged.tasks)?merged.tasks:current.tasks;const restored=restoreAssetSelection(merged.assetIds,merged.assets||[],tasks);merged.assetIds=restored.assetIds;const notices:string[]=[];if(restored.removed.length)notices.push(`Removed unavailable assets: ${restored.removed.join(', ')}`);if(restored.missingTasks.length)notices.push(`No prepared asset remains for: ${restored.missingTasks.join(', ')}`);if(notices.length)setError(notices.join('. '));setConfig(merged)}).catch(e=>setError(String(e)));return()=>{live=false}},[]);
 useEffect(()=>{if(config){onSurfaces(config.surfaces);try{localStorage.setItem('morpheus-experiment-config',JSON.stringify(config))}catch{/* storage unavailable */}}},[config]);
 const polling=!report||report.status==='running';
 useEffect(()=>{if(!id)return;let live=true,seq=0,inflight=false,queued=false;
  const refresh=()=>{if(inflight){queued=true;return}inflight=true;const request=++seq;void getJson('/api/experiments/'+id).then(data=>{if(live&&request===seq)setReport(data)}).catch(e=>{if(live&&request===seq)setError(String(e))}).finally(()=>{inflight=false;if(live&&queued){queued=false;refresh()}})};
  refresh();if(!polling)return()=>{live=false};const timer=setInterval(refresh,1500);return()=>{live=false;clearInterval(timer)}},[id,polling,pollToken]);
 async function act(fn:(token:number)=>Promise<void>){const token=session.current;setBusy(true);setError('');try{await fn(token)}catch(e){if(token===session.current)setError(String(e))}finally{if(token===session.current)setBusy(false)}}
 const running=report?.status==='running';
 const selectedAssets=config?.assetIds||defaultAssetIds(config?.assets||[]);
 return <section style={{position:'fixed',right:16,top:108,bottom:collapsed?'auto':20,width:collapsed?'auto':440,maxWidth:'90vw',overflow:'auto',zIndex:50,background:'#fff',color:'#15231c',padding:collapsed?8:16,border:'1px solid #bbb',borderRadius:12,boxShadow:'0 8px 30px #0003'}} aria-label="Robustness experiments">
 <div style={{position:'sticky',top:0,zIndex:1,background:'#fff',display:'flex',gap:8,justifyContent:'space-between',paddingBlock:6}}>
  <button aria-expanded={!collapsed} onClick={()=>setCollapsed(!collapsed)}>{collapsed?'Show experiments':'Hide panel'}</button>
  <button disabled={busy} onClick={onClose}>Close and restore room</button>
 </div>
 <div hidden={collapsed}>
 <h2>Robustness</h2>
 <p>Geometric feasibility across randomized layouts. Grasps, full-arm collisions and physical reliability are unvalidated. Carried-object proxy sweeps are checked for Stretch only.</p>
 {error&&<p role="alert">{error}</p>}
 {config&&<fieldset disabled={busy||running} style={{display:'grid',gap:12}}>
 <label>Repetitions per task <input type="number" min={1} max={1000} value={config.repetitions} onChange={e=>setConfig({...config,repetitions:Number(e.target.value)})}/></label>
 <label>Seed <input type="number" min={0} value={config.seed} onChange={e=>setConfig({...config,seed:Number(e.target.value)})}/></label>
 <label>Maximum added clutter <input type="number" min={0} max={10} value={config.distractors} onChange={e=>setConfig({...config,distractors:Number(e.target.value)})}/></label>
 <div>Tasks {['bowl','cup','plate'].map(t=><label key={t} style={{display:'block'}}><input type="checkbox" checked={config.tasks.includes(t)} onChange={e=>setConfig({...config,tasks:e.target.checked?[...config.tasks,t]:config.tasks.filter((v:string)=>v!==t)})}/>{t} → {TASK_DESTINATION[t]}</label>)}</div>
 <div>Robots {['stretch','go2','g1'].map(r=><label key={r} style={{display:'block'}}><input type="checkbox" checked={config.robots.includes(r)} onChange={e=>setConfig({...config,robots:e.target.checked?[...config.robots,r]:config.robots.filter((v:string)=>v!==r)})}/>{r}</label>)}</div>
 <details><summary>Target identities</summary>{config.tasks.map((t:string)=><label key={t} style={{display:'block'}}>{t}<select value={config.targetIds[t]||''} onChange={e=>setConfig({...config,targetIds:{...config.targetIds,[t]:e.target.value||null}})}><option value="">New synthetic instance</option>{config.source.replacements.filter((o:any)=>o.asset?.category===t).map((o:any)=><option key={o.id} value={o.id}>{o.id}</option>)}</select><span> Destination </span><select value={config.destinationIds[t]||''} onChange={e=>setConfig({...config,destinationIds:{...config.destinationIds,[t]:e.target.value}})}>{config.surfaces.filter((s:any)=>s.kind===TASK_DESTINATION[t]).map((s:any)=><option key={s.id} value={s.id}>{s.id}</option>)}</select></label>)}</details><details><summary>Eligible prepared assets</summary>{config.assets.map((a:any)=><label key={a.id} style={{display:'block'}}><input type="checkbox" checked={selectedAssets.includes(a.id)} onChange={e=>{const current=selectedAssets;setConfig({...config,assetIds:e.target.checked?[...current,a.id]:current.filter((v:string)=>v!==a.id)})}}/>{a.name} ({a.category})</label>)}</details>
 <p>Review each supporting region in world metres. Bounds are [min X, min Y, max X, max Y]. Remove unsuitable regions. The sink region is a landing surface, not fluid simulation.</p>
 {config.surfaces.map((s:any,i:number)=><div key={s.id} style={{borderBottom:'1px solid #ddd',paddingBottom:8}}><b>{s.id} ({s.kind})</b><button onClick={()=>{const surfaces=config.surfaces.filter((_:any,n:number)=>n!==i);setConfig({...config,surfaces,destinationIds:destinationsAfterRemove(config.destinationIds,surfaces,s.id)})}}>Remove</button>
 <label style={{display:'block'}}>Bounds {s.bounds.map((v:number,j:number)=><input key={j} aria-label={`${s.id} bound ${j}`} type="number" step="0.01" style={{width:'24%'}} value={v} onChange={e=>{const surfaces=[...config.surfaces];const bounds=[...s.bounds];bounds[j]=Number(e.target.value);surfaces[i]={...s,bounds,reviewed:false};setConfig({...config,surfaces})}}/>)}</label>
 <label>Top height <input type="number" step="0.01" value={s.height} onChange={e=>{const surfaces=[...config.surfaces];surfaces[i]={...s,height:Number(e.target.value),reviewed:false};setConfig({...config,surfaces})}}/></label>
 <label><input type="checkbox" checked={s.reviewed} onChange={e=>{const surfaces=[...config.surfaces];surfaces[i]={...s,reviewed:e.target.checked};setConfig({...config,surfaces})}}/> I reviewed this region</label></div>)}
 <button onClick={()=>void act(async token=>{const data=await post('/preview',{...config,assetIds:selectedAssets});if(token!==session.current)return;if(data.scenario.status!=='valid')throw new Error('No valid layout found. Adjust reviewed regions or clutter.');await onPreview(data)})}>Preview seed layout</button>
 <button onClick={()=>void act(async token=>{const data=await post('',{...config,assetIds:selectedAssets});try{localStorage.setItem('morpheus-experiment',data.id)}catch{/* storage unavailable */}if(token!==session.current)return;onStarted();setReport(null);setPollToken(v=>v+1);setId(data.id)})}>Run experiment</button>
 <button onClick={()=>download({...config,assetIds:selectedAssets},'morpheus-experiment-config.json')}>Export configuration for CLI</button>
 </fieldset>}
 {report&&<><h3>{report.status}</h3>{report.error&&<p role="alert">{report.error}</p>}<p>{report.results.length} / {report.total} trials recorded</p><p>Generation exhausted: {report.generationExhausted??'pending'}; rejected placements: {report.generationRejections??'pending'}</p>
 {report.status!=='completed'&&<button disabled={busy} onClick={()=>void act(async()=>{await post('/'+id+(running?'/cancel':'/resume'));setPollToken(v=>v+1)})}>{running?'Cancel':'Resume pending trials'}</button>}{running&&<button disabled={busy} onClick={()=>void act(async()=>{await post('/'+id+'/resume');setPollToken(v=>v+1)})}>Recover after server restart</button>}
 <button onClick={()=>void act(async()=>download(await getJson('/api/experiments/'+id+'/export'),'morpheus-experiment-results.json'))}>Export JSON</button>
 <button onClick={()=>void act(async()=>{const response=await fetch('/api/experiments/'+id+'/csv');if(!response.ok)throw new Error('CSV unavailable');const url=URL.createObjectURL(await response.blob());const a=document.createElement('a');a.href=url;a.download='morpheus-experiment.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)})}>Export CSV</button><table><thead><tr><th>Task / robot</th><th>Complete / evaluated</th><th>95% interval</th><th>Errors</th></tr></thead><tbody>{Object.entries(report.summary||{}).map(([key,value])=>{const r:any=value;return <tr key={key}><td>{key}</td><td>{r.completed}/{r.evaluated}</td><td>{r.wilson95?.map((v:number)=>(100*v).toFixed(1)+'%').join('–')||'—'}</td><td>{r.errors}</td></tr>})}</tbody></table>
 <p>Intervals apply to the configured layout distribution, not real-world success.</p>
 <details><summary>Failure reasons and metrics by outcome</summary><pre style={{whiteSpace:"pre-wrap"}}>{JSON.stringify(report.summary,null,2)}</pre></details><details><summary>Inspect individual trials</summary>{(report.results||[]).map((r:any)=><div key={`${r.scenario}-${r.task}-${r.robot}`}><button disabled={busy||!['completed','partial','failed'].includes(r.status)} onClick={()=>void act(async token=>{const data=await getJson(`/api/experiments/${id}/trial-${String(r.scenario).padStart(4,'0')}-${r.task}-${r.robot}`);if(token!==session.current)return;await onTrial(data)})}>#{r.scenario} {r.task} / {r.robot}: {r.status}</button>{r.error&&<small>{r.error}</small>}</div>)}</details></>}
 </div>
 </section>
}
