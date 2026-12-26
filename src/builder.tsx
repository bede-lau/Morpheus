import {ReuiSelect} from './reui-dropdown';
import { Shell } from './ui/shell';
import { Dialog, Facts, Fold, Notice, Offline, Stepper, Toast } from './ui/kit';
import React, { useEffect, useMemo, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Box, Boxes, CircleHelp, Download, Eye, FolderOpen, Layers3, LoaderCircle, Maximize2, Move3d, Plus, Rotate3d, RotateCcw, ScanLine, ShieldCheck, Trash2, TriangleAlert, Undo2, Upload, X } from 'lucide-react';
import { RoomViewer } from './viewer';
import { computeBounds, fitToScan, proposeColliders } from './geometry';
import { createEnvironmentZip } from './export';
import type { Collider, SceneInfo, SceneManifest, Vec3 } from './types';
import { MeasureSteps } from './room-measure';
import { changeRoom, createRoom, fitDistances, isRoomId, measuredWell, readRoom, rescaled, RoomsOffline, scanUrl, uploadScan, type Distance, type RoomRecord, type UpAxis } from './rooms';
import './style.css';

const SAMPLE_SPLAT=import.meta.env.DEV?'/samples/rustic-kitchen-500k.spz':'https://wlt-ai-cdn.art/example_exports/rustic_kitchen_with_natural_light/rustic_kitchen_with_natural_light_500k.spz';
const SAMPLE_MESH=import.meta.env.DEV?'/samples/rustic-kitchen-collider.glb':'https://wlt-ai-cdn.art/example_exports/rustic_kitchen_with_natural_light/rustic_kitchen_with_natural_light_collider.glb';
const SAMPLE_DOCS='https://docs.worldlabs.ai/marble/export/specs';
const upAxes={'y-down':'-y','y-up':'y','z-up':'z'} as const;
const openRoom=new URLSearchParams(location.search).get('room');
type Report={status:string;compile:string;engineVersion?:string;dropProbe?:{status:string;reason?:string;actualRestZ?:number};warnings?:string[];activeObjectCount?:number};
function saveFile(bytes:Uint8Array|string,name:string,type='application/zip'){const blob=new Blob([typeof bytes==='string'?bytes:new Uint8Array(bytes)],{type});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),10000)}
function App(){
 const host=useRef<HTMLDivElement>(null),viewer=useRef<RoomViewer|null>(null),fileInput=useRef<HTMLInputElement>(null),manifestInput=useRef<HTMLInputElement>(null);
 const [info,setInfo]=useState<SceneInfo|null>(null),[loading,setLoading]=useState(false),[status,setStatus]=useState('Choose a room to begin'),[error,setError]=useState('');
 const [boxes,setBoxes]=useState<Collider[]>([]),[selected,setSelected]=useState<string|null>(null),[undo,setUndo]=useState<Collider[]|null>(null);
 const [scale,setScale]=useState(1),[scaleConfirmed,setScaleConfirmed]=useState(false),[reviewed,setReviewed]=useState(false),[cellSize,setCellSize]=useState(.22),[floor,setFloor]=useState(0),[ceiling,setCeiling]=useState(2.6);
 const [scanVisible,setScanVisible]=useState(true),[meshVisible,setMeshVisible]=useState(false),[collidersVisible,setCollidersVisible]=useState(true),[layer,setLayer]=useState('scan'),[geometrySource,setGeometrySource]=useState<'mesh'|'splat'>('mesh'),[cutaway,setCutaway]=useState(true);
 const [measureMode,setMeasureMode]=useState(false),[measured,setMeasured]=useState<[Vec3,Vec3]|null>(null),[references,setReferences]=useState<Distance[]>([]),[check,setCheck]=useState<Distance|null>(null),[saved,setSaved]=useState<RoomRecord|null>(null),[offline,setOffline]=useState(false),[tool,setTool]=useState<'translate'|'scale'|'rotate'>('translate');
 const [busy,setBusy]=useState(''),[report,setReport]=useState<Report|null>(null),[toast,setToast]=useState(''),[help,setHelp]=useState(false),[stage,setStage]=useState(0),[sourceUp,setSourceUp]=useState<'y-down'|'y-up'|'z-up'>('y-down');
 const [generationMeta,setGenerationMeta]=useState<{method:string;cellSize:number;floor:number;ceiling:number}|null>(null);
 const [sessionId,setSessionId]=useState(0),[importedSource,setImportedSource]=useState<Record<string,unknown>|null>(null);
 const scan=useRef<{blob:Blob;name:string;mesh?:File}|null>(null);
 const boxesRef=useRef(boxes);boxesRef.current=boxes;
 const change=(next:Collider[])=>{setUndo(boxesRef.current);setBoxes(next);setReviewed(false);setReport(null)};
 const notify=(text:string)=>{setToast(text)};
 useEffect(()=>{if(!toast)return;const t=setTimeout(()=>setToast(''),6500);return()=>clearTimeout(t)},[toast]);
 useEffect(()=>{
   if(!host.current)return;
   try{viewer.current=new RoomViewer(host.current,{onSelect:id=>{setSelected(id);if(id)setStage(2)},onStatus:setStatus,onMeasure:(_,points)=>{setMeasured(points);setStatus('Two points selected. Enter their real-world distance.')},onChange:(id,p,s,q)=>{setUndo(boxesRef.current);setBoxes(prev=>prev.map(b=>b.id===id?{...b,position:p,source:'manual-adjustment',size:s.map(v=>Math.max(.01,Math.abs(v))) as Vec3,quaternion:q}:b));setReviewed(false);setReport(null)}})}catch(e){setError(`WebGL could not start. Try desktop Chrome. ${String(e)}`)}
   if(isRoomId(openRoom))void openSaved(openRoom);
   return()=>viewer.current?.dispose();
 },[]);
 useEffect(()=>{viewer.current?.setBoxes(boxes)},[boxes]);
 useEffect(()=>{viewer.current?.select(selected)},[selected,boxes]);
 useEffect(()=>{viewer.current?.setLayers(scanVisible,meshVisible,collidersVisible)},[scanVisible,meshVisible,collidersVisible,sessionId]);
 useEffect(()=>{viewer.current?.setTool(tool)},[tool]);
 useEffect(()=>{viewer.current?.setMeasuring(measureMode)},[measureMode]);
 useEffect(()=>{setReport(null)},[scaleConfirmed,reviewed]);
 const active=boxes.find(b=>b.id===selected);
 const manifest=useMemo<SceneManifest>(()=>({version:1,name:info?.name||'Room environment',units:'m',upAxis:'Z',source:importedSource?{...importedSource,reviewed,scaleConfirmed}:{fileName:info?.fileName||'unknown',kind:info?.sourceKind||'upload',synthetic:info?.sourceKind==='sample',...(info?.sourceKind==='sample'?{url:SAMPLE_DOCS,attribution:'World Labs — Rustic kitchen with natural light'}:{}),scaleConfirmed,scaleStatus:scaleConfirmed?'measured':'assumed',reviewed,transform:viewer.current?.getTransform()||{},geometrySource:generationMeta?.method||'manual',approximation:'surface samples to occupied obstacle columns; open space below elevated surfaces is filled',generation:generationMeta||{method:'manual'}},objects:boxes}),[boxes,info,scale,scaleConfirmed,reviewed,cellSize,importedSource,geometrySource,generationMeta]);
 const manifestRef=useRef(manifest);manifestRef.current=manifest;
 async function loadRoom(splat:string,mesh:string|undefined,name:string,kind:'sample'|'upload',filename:string,up=sourceUp){
   if(!viewer.current||loading)return;setLoading(true);setError('');setBoxes([]);setUndo(null);setSelected(null);setReport(null);setReviewed(false);setMeasureMode(false);setMeasured(null);setScale(1);setScaleConfirmed(false);setInfo(null);setImportedSource(null);setGenerationMeta(null);setReferences([]);setCheck(null);setSaved(null);
   try{const next=await viewer.current.load(splat,mesh,name,kind,filename,up);if(next){setInfo(next);setGeometrySource(next.hasMesh?'mesh':'splat');setCutaway(true);const bounds=computeBounds(viewer.current.points,.008);setFloor(0);setCeiling(Math.max(.2,bounds.max[2]));setStage(0);setSessionId(v=>v+1);setScanVisible(true);setMeshVisible(false);setLayer('scan');return next;}}catch(e){setError(`Could not load this room. ${e instanceof Error?e.message:String(e)}. For the sample, run npm run fetch-sample.`);setStatus('Room not loaded');}finally{setLoading(false)}
 }
 function loadSample(){setSourceUp('y-down');scan.current=null;void loadRoom(SAMPLE_SPLAT,SAMPLE_MESH,'Rustic kitchen','sample','rustic-kitchen-500k.spz','y-down')}
 async function loadFiles(files:FileList|null){if(!files?.length)return;const list=Array.from(files),splat=list.find(f=>/\.(spz|ply|splat)$/i.test(f.name)),mesh=list.find(f=>/\.glb$/i.test(f.name));if(!splat){setError('Choose a Gaussian splat (.spz, .ply or .splat), optionally with its aligned .glb mesh.');return}if(splat.size>300*1024*1024){setError('For this demo, use a splat smaller than 300 MB.');return}scan.current={blob:splat,name:splat.name,mesh};await openScan(scan.current,sourceUp)}
 async function openScan({blob,name,mesh}:{blob:Blob;name:string;mesh?:File},up:typeof sourceUp){const urls=[URL.createObjectURL(blob),mesh?URL.createObjectURL(mesh):undefined];try{await loadRoom(urls[0]!,urls[1],name.replace(/\.[^.]+$/,''),'upload',name,up)}finally{urls.forEach(u=>u&&URL.revokeObjectURL(u))}}
 async function generate(){const v=viewer.current;if(!v?.points.length)return;setBusy('generate');setStatus('Finding occupied space…');await new Promise(r=>setTimeout(r,30));try{const seen=v.getGeometryPoints(geometrySource==='mesh'),proposed=fitToScan(proposeColliders(seen,{cellSize,floorZ:floor,ceilingZ:ceiling,maxBoxes:140,minPoints:3,trimFraction:.008}),seen);change(proposed);setGenerationMeta({method:info?.hasMesh&&geometrySource==='mesh'?'companion-mesh':'splat-centers',cellSize,floor,ceiling});setSelected(null);setCollidersVisible(true);setStage(2);setStatus(`${proposed.length} collision shapes proposed · review before export`);notify(`Created ${proposed.length} editable shapes from ${info?.hasMesh&&geometrySource==='mesh'?'the companion mesh':'splat centers'}.`)}catch(e){setError(String(e))}finally{setBusy('')}}
 function applyScale(next:number,confirmed=false){if(!viewer.current||!Number.isFinite(next)||next<=0)return;const ratio=next/scale;viewer.current.setScale(next);setScale(next);setGenerationMeta(g=>g?{...g,cellSize:g.cellSize*ratio,floor:g.floor*ratio,ceiling:g.ceiling*ratio}:null);setFloor(f=>f*ratio);setCeiling(c=>c*ratio);change(boxes.map(b=>({...b,position:b.position.map(v=>v*ratio) as Vec3,size:b.size.map(v=>v*ratio) as Vec3})));setUndo(null);setScaleConfirmed(confirmed);setMeasured(null);setMeasureMode(false);setSessionId(v=>v+1);if(!confirmed)notify('Scale changed. Verify it against a real measurement.');}
 /** Open a room saved earlier, with its measurements and shapes. */
 async function openSaved(id:string){
   try{
     const room=await readRoom(id),response=await fetch(scanUrl(id));if(!response.ok)throw new Error('The scan file of this room is missing.');
     const blob=await response.blob(),url=URL.createObjectURL(blob),up=(Object.keys(upAxes) as (keyof typeof upAxes)[]).find(k=>upAxes[k]===room.source.axes.up)??'z-up';
     scan.current={blob,name:room.source.fileName};setSourceUp(up);
     try{if(!await loadRoom(url,undefined,room.name,'upload',room.source.fileName,up))return}finally{URL.revokeObjectURL(url)}
     const size=room.calibration.scale??1;viewer.current!.applyWorldTransform(room.calibration.matrix??room.calibration.base);
     setScale(size);setReferences(room.calibration.references);setCheck(room.calibration.check);setScaleConfirmed(room.calibration.status==='measured');
     setCeiling(Math.max(.2,computeBounds(viewer.current!.points,.008).max[2]));setBoxes(room.environment.colliders);setReviewed(room.environment.reviewed);setSaved(room);setSessionId(v=>v+1);
     setStage(room.calibration.status==='measured'?2:1);
   }catch(e){if(e instanceof RoomsOffline)setOffline(true);else setError(e instanceof Error?e.message:String(e))}
 }
 function measureAgain(next:Distance[],nextCheck:Distance|null){
   setReferences(next);setCheck(nextCheck);setMeasured(null);setMeasureMode(false);
   const fit=fitDistances(next);if(fit&&Math.abs(fit/scale-1)>1e-9)applyScale(fit,true);else setScaleConfirmed(!!fit);
 }
 async function saveRoom(){
   if(!viewer.current||!info)return;setBusy('save');setError('');setOffline(false);
   try{
     const environment={colliders:boxes,reviewed},calibration={base:viewer.current.getBase(),references,check};
     let room:RoomRecord;
     if(saved){const before=saved.calibration.scale??1,ratio=scale/before;room=await changeRoom(saved,{environment,calibration,...(Math.abs(ratio-1)>1e-9&&saved.objects.length?{objects:rescaled(saved.objects,ratio)}:{})})}
     else{
       const file=scan.current??{blob:await(await fetch(SAMPLE_SPLAT)).blob(),name:'rustic-kitchen-500k.spz'};
       const source=await uploadScan(file.blob,file.name);
       room=await createRoom({name:info.name,source:{...source,fileName:file.name,axes:{up:upAxes[sourceUp] as UpAxis},synthetic:info.sourceKind==='sample'},calibration,environment,objects:[]});
     }
     setSaved(room);history.replaceState(null,'',`/?view=builder&room=${room.id}`);notify(`Saved “${room.name}”, version ${room.revision}.`);
   }catch(e){if(e instanceof RoomsOffline)setOffline(true);else setError(e instanceof Error?e.message:String(e))}finally{setBusy('')}
 }
 function updateBox(field:'position'|'size',axis:number,value:number){if(!active||!Number.isFinite(value)||(field==='size'&&value<=0))return;change(boxes.map(b=>{if(b.id!==active.id)return b;const values=[...b[field]] as Vec3;values[axis]=value;return {...b,[field]:values,source:'manual-adjustment'}}))}
 function addBox(){const id=`box_${Date.now().toString(36)}`;change([...boxes,{id,name:'New obstacle',type:'box',position:[0,0,floor+.5],size:[1,1,1],role:'obstacle',quaternion:[1,0,0,0],source:'manual'}]);setSelected(id);setStage(2);setCollidersVisible(true)}
 function deleteBox(){if(active){change(boxes.filter(b=>b.id!==active.id));setSelected(null)}}
 async function validate(){setBusy('validate');setError('');const snapshot=JSON.stringify(manifest);try{const res=await fetch('/api/validate',{method:'POST',headers:{'Content-Type':'application/json'},body:snapshot,signal:AbortSignal.timeout(20000)});if(!res.ok)throw new Error(await res.text());const data=await res.json();if(snapshot!==JSON.stringify(manifestRef.current)){notify('The environment changed during validation. Validate again.');return}setReport(data);notify(data.status==='passed'?'MuJoCo loaded the scene and the floor contact probe passed.':'Validation finished. Inspect the checks below.')}catch{notify('Native validation is offline. Start the local Python service; schema-checked export still works.');setReport(null)}finally{setBusy('')}}
 async function exportBundle(){
   setBusy('export');setError('');
   try{
     let bytes:Uint8Array;let serverUsed=false;
     if(report?.status==='failed')throw new Error('The environment failed native validation. Correct it and validate again before export.');
     if(report){
       let res:Response|null=null;
       try{res=await fetch('/api/export',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(manifest),signal:AbortSignal.timeout(20000)})}catch{ /* Offline server: browser export remains explicitly unverified. */ }
       if(res){if(!res.ok){const failure=await res.json().catch(()=>({error:'Native export failed'}));throw new Error(failure.error||'Native export failed');}bytes=new Uint8Array(await res.arrayBuffer());serverUsed=true;}
       else bytes=createEnvironmentZip(manifest);
     }else bytes=createEnvironmentZip(manifest);
     saveFile(bytes,'morpheus-environment.zip');
     notify(serverUsed?'Environment exported with the validation report.':'Environment exported. Native physics validation is not included; see validation.json.');
   }catch(e){setError(e instanceof Error?e.message:String(e))}finally{setBusy('')}
 }

 function viewLayer(next:string){setLayer(next);if(next==='scan'){setScanVisible(true);setMeshVisible(false);setCollidersVisible(true)}else if(next==='mesh'){setScanVisible(false);setMeshVisible(true);setCollidersVisible(true)}else{setScanVisible(false);setMeshVisible(false);setCollidersVisible(true)}}
 async function importManifest(file?:File){if(!file)return;try{const text=await file.text();const data=JSON.parse(text);createEnvironmentZip(data);viewer.current?.unload();const normalized=data.objects.filter((b:Collider & {enabled?:boolean})=>b.enabled!==false).map((b:Collider)=>({...b,quaternion:b.quaternion?b.quaternion.map(v=>v/Math.hypot(...b.quaternion!)):[1,0,0,0]}));change(normalized);setSelected(null);setScale(1);setMeasureMode(false);setImportedSource(data.source);setInfo({name:data.name,splats:0,points:0,hasMesh:false,bounds:[0,0,0],floorZ:0,sourceKind:'upload',fileName:file.name});setCollidersVisible(true);setLayer('collision');setScanVisible(false);setMeshVisible(false);setTimeout(()=>viewer.current?.home(),50);setScaleConfirmed(!!data.source?.scaleConfirmed);setReviewed(false);setStage(2);notify('Standalone collision manifest imported; original provenance is preserved. No scan alignment is implied.')}catch(e){setError(`Invalid scene manifest: ${String(e)}`)}}
 const dimensions=info?info.bounds.map(v=>(v*scale).toFixed(1)).join(' × '):'—';
 const measuredFully=measuredWell(references,check,scale);
 const canGenerate=!!info&&!loading&&!busy&&!!viewer.current?.points.length;
 return <Shell section="space" page="builder" title="Room builder" className="builder" next={saved?{label:'swap in objects',href:`/?view=objects&room=${saved.id}`}:boxes.length?{label:'choose a robot',href:'/?view=robots'}:undefined}>
 <div className="studio">
  <aside className="panel" aria-label="Prepare a room">
   <Stepper label="Preparation steps" current={stage} onSelect={setStage} steps={[{title:'Room',done:!!info},{title:'Scale',done:measuredFully||scaleConfirmed&&!references.length,disabled:!info},{title:'Shapes',done:reviewed,disabled:!info},{title:'Save',done:!!saved,disabled:!boxes.length}]}/>
   <div className="panel-body" key={stage}>
    {stage===0&&<><div className="panel-head"><h1>Room builder</h1><p>Turn a 3D scan into a room a robot can bump into. You check every shape before it is used.</p></div>
     {info&&<div className="section"><h2>{info.name}</h2><Facts rows={[['Source',info.sourceKind==='sample'?'Synthetic sample':'Your capture'],['Splats',info.splats.toLocaleString()],['Reference mesh',info.hasMesh?'Included':'None'],['Approx. bounds',dimensions+' m']]}/>
      {info.sourceKind==='sample'&&<small><a href={SAMPLE_DOCS} target="_blank" rel="noreferrer">Sample by World Labs</a></small>}</div>}
     <div className="section"><h3>{info?'Use a different room':'Bring your own scan'}</h3>
      <button disabled={loading} onClick={()=>fileInput.current?.click()}><Upload size={16}/>Import your scan</button><input ref={fileInput} type="file" hidden multiple accept=".spz,.ply,.splat,.glb" onChange={e=>{void loadFiles(e.target.files);e.target.value=''}}/>
      <small>SPZ, PLY or SPLAT, up to 300 MB. Select an aligned GLB mesh in the same go if you have one. Files stay on this computer.</small>
      {info&&<button disabled={loading} onClick={loadSample}><FolderOpen size={16}/>Reload sample kitchen</button>}
      <div><Fold title="Which way is up" value={{'y-down':'Y down','y-up':'Y up','z-up':'Z up'}[sourceUp]}><div className="field"><label htmlFor="source-up">Import up axis</label><ReuiSelect id="source-up" value={sourceUp} disabled={loading} onChange={e=>{const up=e.target.value as typeof sourceUp;setSourceUp(up);if(scan.current)void openScan(scan.current,up)}}><option value="y-down">Y down (World Labs)</option><option value="y-up">Y up</option><option value="z-up">Z up</option></ReuiSelect><small>Change this if your scan lies on its side or upside down.{info&&scan.current&&' It opens again, and your measurements and shapes start over.'}</small></div></Fold>
      <Fold title="Open a saved room"><button onClick={()=>manifestInput.current?.click()}>Import JSON</button><small>Opens a scene.json saved from this page. It holds the shapes, not the scan.</small></Fold></div></div></>}
    {stage===1&&<><div className="panel-head"><h1>Set the scale</h1><p>Scans don’t know how big a metre is. Measure two things you know, then a third to check the result.</p></div>
     {!viewer.current?.points.length?<p className="hint">This room was opened from JSON, so there is no scan to measure.</p>
      :<MeasureSteps references={references} check={check} scale={scale} points={measured} measuring={measureMode} onMeasure={on=>{setMeasureMode(on);setMeasured(null)}} onChange={measureAgain}/>}
     <Fold title="Type the scale instead" value={`${Number(scale.toFixed(4))} m per unit`}><label className="field">Metres per source unit<input type="number" min="0.001" step="0.1" value={scale} disabled={!info||loading||!!importedSource} onChange={e=>{setReferences([]);setCheck(null);applyScale(Number(e.target.value))}}/></label></Fold></>}
    {stage===2&&<><div className="panel-head"><h1>Make it solid</h1><p>{boxes.length?'Click a shape in the room or the list. Fix or remove any that fill open space, such as under a table.':'Morpheus proposes a box for everything that looks solid. You check them next.'}</p></div>
     {active&&<section className="section shape-editor" aria-label="Shape inspector"><div className="between"><h2>Selected shape</h2><button className="icon plain" aria-label="Deselect shape" onClick={()=>setSelected(null)}><X size={17}/></button></div>
      <label className="field">Name<input aria-label="Shape name" value={active.name} onChange={e=>change(boxes.map(b=>b.id===active.id?{...b,name:e.target.value}:b))}/></label>
      <div className="field"><label htmlFor="shape-role">Role</label><ReuiSelect id="shape-role" value={active.role||'obstacle'} onChange={e=>change(boxes.map(b=>b.id===active.id?{...b,role:e.target.value as Collider['role']}:b))}><option value="floor">Floor</option><option value="wall">Wall</option><option value="obstacle">Obstacle</option><option value="surface">Work surface</option></ReuiSelect></div>
      <div className="seg" role="group" aria-label="Edit in the room">{([['translate',Move3d,'Move'],['scale',Maximize2,'Resize'],['rotate',Rotate3d,'Rotate']] as const).map(([id,Icon,label])=><button key={id} aria-pressed={tool===id} onClick={()=>setTool(id)}><Icon size={15}/>{label}</button>)}</div>
      {(['position','size'] as const).map(field=><fieldset key={field}><legend>{field==='position'?'Position':'Full dimensions'} (metres)</legend><div className="xyz">{['X','Y','Z'].map((axis,i)=><label key={axis}>{axis}<input aria-label={`${field} ${axis}`} type="number" step=".05" min={field==='size'?.01:undefined} value={Number(active[field][i].toFixed(3))} onChange={e=>updateBox(field,i,Number(e.target.value))}/></label>)}</div></fieldset>)}
      <button onClick={deleteBox}><Trash2 size={15}/>Remove shape</button></section>}
     {boxes.length>0&&<div className="section"><div className="between"><h2>{boxes.length} shapes</h2><div className="row"><button className="icon plain" title="Undo last change" aria-label="Undo last change" disabled={!undo} onClick={()=>{setBoxes(undo!);setUndo(null);setReport(null);setReviewed(false)}}><Undo2 size={17}/></button><button onClick={addBox}><Plus size={15}/>Add box</button></div></div>
      <div className="shape-list">{boxes.map(b=><button key={b.id} aria-pressed={b.id===selected} onClick={()=>setSelected(b.id===selected?null:b.id)}><Box size={15}/><span>{b.name}</span><small>{b.role||'obstacle'}</small></button>)}</div></div>}
     <Fold key={boxes.length?'has':'none'} title={boxes.length?'Generate again':'How shapes are found'} value={`${cellSize.toFixed(2)} m detail`}>
      <div className="field"><label htmlFor="geometry-input">Geometry input</label><ReuiSelect id="geometry-input" value={geometrySource} onChange={e=>{setGeometrySource(e.target.value as typeof geometrySource);setReport(null)}}><option value="mesh" disabled={!info?.hasMesh}>Reference mesh</option><option value="splat">Gaussian centers</option></ReuiSelect></div>
      <div className="pair"><label className="field">Floor Z (m)<input type="number" step=".05" value={Number(floor.toFixed(3))} onChange={e=>setFloor(Number(e.target.value))}/></label><label className="field">Ceiling Z (m)<input type="number" step=".05" value={Number(ceiling.toFixed(3))} onChange={e=>setCeiling(Number(e.target.value))}/></label></div>
      <label>Detail: {cellSize.toFixed(2)} m<input type="range" min=".12" max=".5" step=".02" value={cellSize} onChange={e=>setCellSize(Number(e.target.value))}/></label><small className="between"><span>Finer</span><span>Simpler</span></small>
      {boxes.length>0?<><button disabled={!canGenerate} onClick={generate}>{busy==='generate'?<LoaderCircle className="spin" size={16}/>:<Boxes size={16}/>}Generate collision shapes</button><small>This replaces the shapes above. Undo brings them back.</small></>:<button onClick={addBox}><Plus size={15}/>Add a box by hand</button>}
     </Fold></>}
    {stage===3&&<><div className="panel-head"><h1>{saved?'Your room is saved':'Save your room'}</h1><p>{saved?`Version ${saved.revision}, on this computer only. Next, put in the objects the robot should handle.`:'Saved rooms stay on this computer. You can then add objects and teach a robot in them.'}</p></div>
     <label className="check"><input type="checkbox" checked={reviewed} disabled={!boxes.length} onChange={e=>setReviewed(e.target.checked)}/><span>I’ve reviewed the collision shapes</span></label>
     {offline&&<Offline onRetry={()=>void saveRoom()}/>}
     <Notice tone={measuredFully?'ok':'warn'}>{measuredFully?'Scale measured, with a separate check.':scaleConfirmed?'Scale measured, but not checked. A robot cannot be taught here until two lengths and a check length are measured.':'The scale is still assumed. A robot cannot be taught here until you measure it.'}</Notice>
     <div className="section"><h2>Physics check</h2><p className="hint">Loads the room in MuJoCo and tests the floor. It does not test any robot task.</p>
      <button disabled={!boxes.length||!!busy} onClick={validate}>{busy==='validate'?<LoaderCircle className="spin" size={16}/>:<ShieldCheck size={16}/>}Validate in MuJoCo</button>
      {report&&<Notice tone={report.status==='passed'?'ok':'bad'}><strong>{report.status==='passed'?'MuJoCo checks passed':'Validation report'}</strong><br/>Scene compilation: {report.compile}<br/>Floor contact probe: {report.dropProbe?.status||'not run'}{report.dropProbe?.reason&&<><br/>{report.dropProbe.reason}</>}{report.warnings?.map(w=><React.Fragment key={w}><br/>{w}</React.Fragment>)}</Notice>}</div>
     <Fold title="Export files instead" value="MuJoCo scene, JSON"><p className="hint">The shapes, where they came from, and the check results. The scan itself is not included.</p><Facts rows={[['Format','MuJoCo MJCF + JSON'],['Coordinates','Metres, Z up'],['Shapes',boxes.length]]}/>
      <button onClick={()=>saveFile(JSON.stringify(manifest,null,2),'scene.json','application/json')} disabled={!boxes.length}>Save scene JSON</button>
      <button disabled={!boxes.length||!!busy} onClick={exportBundle}>{busy==='export'?<LoaderCircle className="spin" size={16}/>:<Download size={16}/>}Export environment</button></Fold></>}
    <input ref={manifestInput} type="file" accept=".json" hidden onChange={e=>{void importManifest(e.target.files?.[0]);e.target.value=''}}/>
   </div>
   <div className="panel-foot">
    {stage===0?(info?<button className="primary big" onClick={()=>setStage(1)}>Next: set the scale</button>:<button className="primary big" disabled={loading} onClick={loadSample}><FolderOpen size={17}/>Open sample kitchen</button>)
    :stage===1?<button className={measuredFully||scaleConfirmed&&!references.length?'primary big':'big'} onClick={()=>setStage(2)}>{measuredFully||scaleConfirmed&&!references.length?'Next: make it solid':scaleConfirmed?'Continue without the check':'Continue with assumed scale'}</button>
    :stage===2?(boxes.length?<button className="primary big" onClick={()=>setStage(3)}>Next: save your room</button>:<button className="primary big" disabled={!canGenerate} onClick={generate}>{busy==='generate'?<LoaderCircle className="spin" size={17}/>:<Boxes size={17}/>}Generate collision shapes</button>)
    :<><button className="primary big" disabled={!boxes.length||!!busy||!viewer.current?.points.length} onClick={saveRoom}>{busy==='save'?<LoaderCircle className="spin" size={17}/>:null}{busy==='save'?'Saving…':saved?'Save changes':'Save to my rooms'}</button>
      {!viewer.current?.points.length?<small>This room was opened from JSON, so there is no scan to save with it. You can still export it.</small>:!reviewed&&<small>Tick the box above once you have checked the shapes. Teaching needs it.</small>}</>}
   </div>
  </aside>
  <section className="stage" aria-label="Room"><div className="builder-view" ref={host} onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();void loadFiles(e.dataTransfer.files)}}/>
   <div className="stage-top"><span className="tape">Simulation</span>{info&&<span className="float builder-name">{info.name} · {boxes.length} shapes</span>}
    <div className="seg push" role="group" aria-label="What to show">{[['scan','Scan'],['mesh','Reference mesh'],['collision','Collisions']].map(([id,label])=><button key={id} aria-pressed={layer===id} onClick={()=>viewLayer(id)} disabled={!info||id==='mesh'&&!info?.hasMesh}>{label}</button>)}</div></div>
   {!info&&!loading&&!error&&<div className="stage-message"><ScanLine size={40}/><h2>Your room appears here</h2><p>Open the sample kitchen, or drop a scan anywhere in this area.</p></div>}
   {loading&&<div className="stage-message"><LoaderCircle className="spin" size={28}/><h2>Opening your room</h2><p>{status}</p></div>}
   {error&&<div className="stage-message"><div className="float builder-error" role="alert"><TriangleAlert size={22}/><h3>That didn’t work</h3><p>{error}</p><button onClick={()=>setError('')}>Dismiss</button></div></div>}
   {info&&!loading&&<div className="ws-tools" role="group" aria-label="Camera"><button className="icon" title="Reset camera" aria-label="Reset camera" onClick={()=>viewer.current?.home()}><RotateCcw size={17}/></button><button className="icon" title="Inside room" aria-label="Inside room" onClick={()=>{viewer.current?.setCutaway(false);setCutaway(false);viewer.current?.interior()}}><Eye size={17}/></button><button className="icon" title="Top view" aria-label="Top view" onClick={()=>{viewer.current?.setCutaway(true);setCutaway(true);viewer.current?.top()}}><Layers3 size={17}/></button><button className="icon" title="How this works" aria-label="How this works" onClick={()=>setHelp(true)}><CircleHelp size={17}/></button></div>}
   {info&&!loading&&<div className="stage-bottom"><span className="float">{measureMode?'Click the two ends of the length':'Drag to orbit · Scroll to zoom · Click a shape to edit'}</span>
    <div className="row"><button aria-pressed={cutaway} onClick={()=>{setCutaway(!cutaway);viewer.current?.setCutaway(!cutaway)}}>Cutaway</button><button aria-label="Toggle scan" aria-pressed={scanVisible} onClick={()=>setScanVisible(!scanVisible)}>Scan</button><button aria-label="Toggle collision shapes" aria-pressed={collidersVisible} onClick={()=>setCollidersVisible(!collidersVisible)}>Shapes</button></div></div>}
   <span className="sr-only" role="status">{status}</span>
  </section>
 </div>
 {toast&&<Toast onClose={()=>setToast('')}><span>{toast}</span></Toast>}
 {help&&<Dialog title="How the room builder works" onClose={()=>setHelp(false)}><div className="stack builder-help"><p>The scan shows how the room looks. The boxes you check here are what a robot can touch.</p><ol><li><strong>Load and measure.</strong> Open the kitchen or your own scan. Measure a known distance so sizes are in real metres.</li><li><strong>Generate and review.</strong> Proposals fill the space below every surface they see. They can close gaps under tables, so edit or remove those boxes. Unknown areas are not guaranteed free.</li><li><strong>Check and export.</strong> MuJoCo checks that the scene loads and the floor holds. Robot behaviour is not tested here.</li></ol><Notice tone="warn">The kitchen is a synthetic World Labs sample. Its real size is not independently known, so keep its scale marked as assumed.</Notice><p>Everything stays on this computer. Saving a room keeps a copy of its scan in the project folder, out of Git.</p></div></Dialog>}
 </Shell>
}
createRoot(document.getElementById('root')!).render(<App/>);
