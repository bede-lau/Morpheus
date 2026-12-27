import {ReuiSelect} from './reui-dropdown';
import { Shell } from './ui/shell';
import { Fold, Notice, Offline, Stepper } from './ui/kit';
import { LoaderCircle, MousePointerClick, RotateCcw, Upload } from 'lucide-react';
import React,{useEffect,useRef,useState} from 'react';
import {RoomViewer} from './viewer';
import {ObjectScene,type Asset,type Selection,type Replacement} from './object-scene';
import {validateManifest} from './export';
import { RoomReview } from './room-review';
import { changeRoom, checkRoom, isRoomId, readRoom, RoomsOffline, scanUrl, type RoomCheck, type RoomObject, type RoomRecord } from './rooms';
import {loadCatalogue,objectFile} from './tour-objects';
import './style.css';
import './object-workspace.css';
type Match={category:string;candidates:{asset:Asset;score:number;confidence:number}[];trace:unknown[];message:string};
const sample='/samples/rustic-kitchen-500k.spz',mesh='/samples/rustic-kitchen-collider.glb';
// `?view=objects&scan=office` opens the office scan instead of the kitchen (used by scripts/discover-objects.py --room office).
const SCANS:Record<string,{url:string;file:string;name:string}>={office:{url:'https://sparkjs.dev/assets/splats/fireplace.spz',file:'spark-fireplace.spz',name:'Office (sparkjs.dev fireplace sample)'}};
// `?view=objects&room=room-…` works on a room saved in the Room builder.
const roomParam=new URLSearchParams(location.search).get('room');
const roomId=isRoomId(roomParam)?roomParam:null;
const scanName=new URLSearchParams(location.search).get('scan')??'';
const scanParam=import.meta.env.DEV&&Object.hasOwn(SCANS,scanName)&&SCANS[scanName];
const say=(e:unknown)=>e instanceof Error?e.message:String(e);
const serviceOff='The object service is not running, so this step was not done. Nothing you swapped is lost. Restart npm run dev, or run python -m pipeline.object_server, then try again.';
async function api(path:string,body?:unknown){const response=await fetch(`/api/objects/${path}`,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:undefined);if(!response.ok){const error=await response.json().catch(()=>({error:serviceOff}));throw new Error(error.error)}return response;}
function save(blob:Blob,name:string){const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),10000)}
export default function ObjectWorkspace(){
 const host=useRef<HTMLDivElement>(null),view=useRef<RoomViewer|null>(null),objects=useRef<ObjectScene|null>(null),selectionVersion=useRef(0),input=useRef<HTMLInputElement>(null),environmentInput=useRef<HTMLInputElement>(null);
 const [step,setStep]=useState(roomId?3:0);
 const [room,setRoom]=useState<RoomRecord|null>(null),[mine,setMine]=useState<RoomObject[]>([]),[check,setCheck]=useState<RoomCheck|null>(null),[offline,setOffline]=useState(false);
 const [ready,setReady]=useState(false),[status,setStatus]=useState(roomId?'Opening your room…':scanParam?'Opening the office…':'Opening the kitchen…'),[error,setError]=useState(''),[busy,setBusy]=useState('');
 const [assets,setAssets]=useState<Asset[]>([]),[catalogueCount,setCatalogueCount]=useState(0),[keyReady,setKeyReady]=useState(false),[service,setService]=useState<'checking'|'on'|'off'>('checking');const revisionRead=useRef(false);
 const [selection,setSelection]=useState<Selection|null>(null),[picking,setPicking]=useState(false),[images,setImages]=useState<string[]>([]),[match,setMatch]=useState<Match|null>(null);
 const [preview,setPreview]=useState<Asset|null>(null),[scale,setScale]=useState(1),[rotation,setRotation]=useState([0,0,0]),[position,setPosition]=useState([0,0,0]),[replacements,setReplacements]=useState<Replacement[]>([]),[filter,setFilter]=useState('all');
 const [source,setSource]=useState('Synthetic World Labs kitchen'),[sourceFile,setSourceFile]=useState('rustic-kitchen-500k.spz'),[sourceSha,setSourceSha]=useState('351f5f2ceb6ee9095a4b4100f864db9780a21cc6bdb8a70c6f88117cbb1d5fe0'),[environment,setEnvironment]=useState<unknown>(null),[sceneRevision,setSceneRevision]=useState(0);
 function selected(s:Selection){selectionVersion.current++;setSelection(s);setPosition(s.position);setImages([]);setMatch(null);setPicking(false);setStep(0);setPreview(null);objects.current?.clearPreview();setError('');setStatus('Adjust the selection box to contain only the object.');}
 useEffect(()=>{let cancelled=false;const v=new RoomViewer(host.current!,{onSelect:()=>{},onChange:()=>{},onMeasure:()=>{},onStatus:setStatus});view.current=v;objects.current=new ObjectScene(v,selected);
  const opened=roomId?openRoom(v,roomId):scanParam?v.load(scanParam.url,undefined,scanParam.name,'sample',scanParam.file,'y-down').then(async()=>{setSource(scanParam.name);setSourceFile(scanParam.file);setSourceSha([...new Uint8Array(await crypto.subtle.digest('SHA-256',await(await fetch(scanParam.url)).arrayBuffer()))].map(x=>x.toString(16).padStart(2,'0')).join(''))}):
  v.load(import.meta.env.DEV?sample:'https://wlt-ai-cdn.art/example_exports/rustic_kitchen_with_natural_light/rustic_kitchen_with_natural_light_500k.spz',import.meta.env.DEV?mesh:'https://wlt-ai-cdn.art/example_exports/rustic_kitchen_with_natural_light/rustic_kitchen_with_natural_light_collider.glb','Kitchen','sample','room.spz');
  void opened.then(()=>{if(cancelled)return;v.setLayers(true,false,false);setReady(true);if(!roomId)setStatus('Select an object in the scan to begin.')}).catch(e=>{if(cancelled)return;if(e instanceof RoomsOffline)setOffline(true);else setError(say(e))});
  void refreshCatalogue();return()=>{cancelled=true;objects.current?.dispose();v.dispose()};
 },[]);
 async function openRoom(v:RoomViewer,id:string){
  const record=await readRoom(id),response=await fetch(scanUrl(id));if(!response.ok)throw new Error('The scan file of this room is missing. Open it in the Room builder and save it again.');
  const url=URL.createObjectURL(await response.blob());
  try{await v.load(url,undefined,record.name,'upload',record.source.fileName,record.source.axes.up==='-y'?'y-down':record.source.axes.up==='y'?'y-up':'z-up')}finally{URL.revokeObjectURL(url)}
  v.applyWorldTransform(record.calibration.matrix??record.calibration.base);setSource(record.name);show(record);
  setStatus(record.objects.length?'Look through the objects in this room.':'Pick an object in the room to start.');
 }
 function show(record:RoomRecord){setRoom(record);setMine(record.objects);objects.current!.show(record.objects);setCheck(null);void checkRoom(record).then(setCheck).catch(e=>setError(say(e)))}
 async function saveRoom(change:Record<string,unknown>={objects:mine,...(replacements.length?{replacements}:{})}){
  if(!room)return;setBusy('save');setError('');setOffline(false);
  try{const record=await changeRoom(room,change);while(objects.current!.undo());setReplacements([]);show(record);setStatus(`Saved version ${record.revision} of ${record.name}.`)}
  catch(e){if(e instanceof RoomsOffline)setOffline(true);else setError(say(e))}finally{setBusy('')}
 }
 async function refreshCatalogue(){setService('checking');try{const data=await loadCatalogue();setAssets(data.assets);setCatalogueCount(data.count);setKeyReady(data.keyReady);setService(data.live?'on':'off');
  // Read the revision once: reading it again would hide a save made in another window.
  if(data.live&&!revisionRead.current){setSceneRevision((await(await api('scene')).json()).revision);revisionRead.current=true}}catch(e){setService('off');setError(say(e))}}
 function editSelection(field:'position'|'size',axis:number,value:number){if(!selection||!Number.isFinite(value)||(field==='size'&&value<=0))return;const next=structuredClone(selection);next[field][axis]=value;objects.current?.setSelection(next);selected(next)}
 function capture(){try{const image=objects.current!.capture();setImages(old=>[...old.slice(-3),image]);setMatch(null);setStatus('View captured. Orbit and add another view, or identify the object.')}catch(e){setError(say(e))}}
 async function identify(){if(!images.length)return;const version=selectionVersion.current;setBusy('match');setError('');try{const result=await(await api('match',{images})).json();if(version!==selectionVersion.current)return;setMatch(result);setStep(1);setStatus(result.message);setKeyReady(true)}catch(e){setError(say(e))}finally{setBusy('')}}
 async function choose(asset:Asset){const version=selectionVersion.current;setBusy('preview');setError('');try{const next=await objects.current!.loadPreview(asset,objectFile(asset.id,'model.glb'));if(next===null||version!==selectionVersion.current)return;setPreview(asset);setStep(2);setScale(next);setPosition(selection!.position);setRotation([0,0,0]);setStatus('Preview loaded. Adjust the fit, then replace the selected splats.')}catch(e){setError(say(e))}finally{setBusy('')}}
 useEffect(()=>{objects.current?.fit(position,rotation,scale)},[position,rotation,scale]);
 function apply(){try{const inferred=!!match?.candidates.some(c=>c.asset.id===preview?.id);const data=objects.current!.apply(inferred?'decisions':'manual',inferred?match:undefined);setReplacements(old=>[...old,data]);selectionVersion.current++;setSelection(null);setPreview(null);setImages([]);setMatch(null);setStep(3);setStatus('Object replaced with a real NVIDIA mesh. Undo restores the original splats.')}catch(e){setError(say(e))}}
 async function saveScene(){setBusy('save');setError('');try{const saved=await(await api('scene',{version:1,kind:'simready-replacements',units:'m',upAxis:'Z',baseRevision:sceneRevision,source:{name:source,fileName:sourceFile,sha256:sourceSha,transform:view.current?.getTransform(),scaleConfirmed:false},replacements})).json();setSceneRevision(saved.revision);setStatus('Saved replacement scene for the simulation workspace.')}catch(e){setError(say(e))}finally{setBusy('')}}
 async function exportScene(){setBusy('export');setError('');try{const response=await api('export',{replacements,environment,source:{name:source,transform:view.current?.getTransform(),scaleConfirmed:false,selectionMethod:'user-reviewed 3D boxes'}});save(await response.blob(),'morpheus-simready-scene.zip');setStatus('Exported meshes, poses, source credits and MuJoCo compilation report.')}catch(e){setError(say(e))}finally{setBusy('')}}
 async function loadFiles(files:FileList|null){if(!files?.length)return;const list=[...files],scan=list.find(f=>/\.(spz|ply|splat)$/i.test(f.name)),companion=list.find(f=>/\.glb$/i.test(f.name));if(!scan)return setError('Choose a SPZ, PLY or SPLAT with an optional aligned GLB.');if(scan.size>300*1024*1024)return setError('Use a scan smaller than 300 MB.');setBusy('load');setReady(false);selectionVersion.current++;objects.current?.dispose();objects.current=new ObjectScene(view.current!,selected);setReplacements([]);setSelection(null);setPreview(null);setImages([]);setMatch(null);setEnvironment(null);setStep(0);const urls=[URL.createObjectURL(scan),companion?URL.createObjectURL(companion):undefined];try{await view.current!.load(urls[0]!,urls[1],scan.name,'upload',scan.name,'y-down');view.current!.setLayers(true,false,false);setSource(scan.name);setSourceFile(scan.name);setSourceSha([...new Uint8Array(await crypto.subtle.digest('SHA-256',await scan.arrayBuffer()))].map(v=>v.toString(16).padStart(2,'0')).join(''));setReady(true)}catch(e){setError(say(e))}finally{urls.forEach(u=>u&&URL.revokeObjectURL(u));setBusy('')}}
 const shown=match?match.candidates.map(c=>c.asset):assets.filter(a=>filter==='all'||a.category===filter);
 const edited=!!room&&(replacements.length>0||JSON.stringify(mine)!==JSON.stringify(room.objects));
 const off=service==='off';
 const offNotice=off&&<Notice tone="warn">The object service is off. You can still pick, fit and swap the models that come with Morpheus. Automatic matching, saving and exporting need it: restart <code>npm run dev</code>, or run <code>python -m pipeline.object_server</code>. <button className="link" onClick={()=>void refreshCatalogue()}>Check again</button></Notice>;
 const pick=()=>{objects.current!.picking=true;setPicking(true);setStep(0);setStatus('Click the object surface. Then adjust its box.')};
 return <Shell section="space" page="objects" title="Swap in objects" className="objects" next={room?{label:'teach a skill here',href:`/?view=discover&room=${room.id}`}:replacements.length?{label:'compare robots',href:'/?view=workspace'}:undefined}>
 <div className="studio">
  <aside className="panel" aria-label="Swap in objects">
   <Stepper label="Steps" current={step} onSelect={setStep} steps={[{title:'Pick',done:!!selection},{title:'Match',done:!!preview},{title:'Fit',disabled:!preview},{title:roomId?'Check':'Save',done:roomId?!!check?.ready&&!edited:!!replacements.length}]}/>
   <div className="panel-body object-controls" key={step}>
    {step===0&&<><div className="panel-head"><h1>Swap in real objects</h1><p>Objects in a scan are only a picture. Replace one with a proper 3D model a robot could handle.</p></div>
     {offNotice}
     {picking?<Notice>Click an object in the scan.</Notice>:selection&&<Notice>The box marks what will disappear. Keep the counter and nearby objects outside it.</Notice>}
     {selection&&<><fieldset><legend>Size of the box (metres)</legend><div className="xyz">{['Width','Depth','Height'].map((axis,i)=><label key={axis}>{axis}<input type="number" step=".01" min=".005" value={selection.size[i]} disabled={!!busy} onChange={e=>editSelection('size',i,+e.target.value)}/></label>)}</div></fieldset>
      <fieldset><legend>Centre of the box (metres)</legend><div className="xyz">{(['X','Y','Z'] as const).map((axis,i)=><label key={axis}>{axis}<input aria-label={`Selection ${axis}`} type="number" step=".01" value={Number(selection.position[i].toFixed(3))} disabled={!!busy} onChange={e=>editSelection('position',i,+e.target.value)}/></label>)}</div></fieldset>
      <div className="row"><button onClick={()=>objects.current?.focus()}>Focus selection</button><button onClick={pick} disabled={!!busy}>Pick again</button></div>
      <div className="section ruled"><h3>Show it to the matcher</h3><p className="hint">Take one to four pictures from different sides, then identify the object. The pictures are sent to OpenAI when you identify. {keyReady?'API key configured.':off?'This needs the object service.':'Configure OPENAI_API_KEY in the local .env file.'}</p>
       <button disabled={!!busy||images.length>=4} onClick={capture}>Capture object view ({images.length}/4)</button>
       {images.length>0&&<div className="object-crops">{images.map((image,i)=><img key={i} src={image} alt={`Object evidence view ${i+1}`}/>)}</div>}
       <button className="link" onClick={()=>{setMatch(null);setStep(1)}}>Or choose from the library yourself</button></div></>}
     {!roomId&&<Fold title="Use another scan" value={source}><button onClick={()=>input.current?.click()} disabled={!!busy}><Upload size={15}/>Import scan</button><small>SPZ, PLY or SPLAT under 300 MB, with an optional aligned GLB. This clears the objects you have swapped here.</small></Fold>}</>}
    {step===1&&<div className="stack object-catalogue"><div className="panel-head"><h1>{match?`${match.category} candidates`:'Choose a model'}</h1><p>{match?'Ranked against your captured views. Scores are model estimates, not validated accuracy.':`${assets.length} prepared NVIDIA SimReady models of ${catalogueCount} indexed.`}</p></div>
     {!selection&&<Notice>Pick an object in the room first, then choose what replaces it.</Notice>}
     {match?<><button onClick={()=>setMatch(null)}>Browse all assets manually</button><Fold title="Decision trace"><pre className="object-trace">{JSON.stringify(match.trace,null,2)}</pre></Fold></>:
      <div className="row"><div className="grow"><ReuiSelect aria-label="Asset category" value={filter} onChange={e=>setFilter(e.target.value)}><option value="all">All prepared objects</option>{[...new Set(assets.map(a=>a.category))].map(c=><option key={c}>{c}</option>)}</ReuiSelect></div><button className="icon" onClick={refreshCatalogue} aria-label="Refresh catalogue and key status" title="Refresh catalogue and key status"><RotateCcw size={16}/></button></div>}
     <div className="object-asset-grid">{shown.map(asset=><button key={asset.id} className="object-asset" aria-pressed={preview?.id===asset.id} disabled={!selection||!!busy} onClick={()=>void choose(asset)}><img src={objectFile(asset.id,'preview.jpg')} alt="" loading="lazy"/><strong>{asset.name}</strong><small>{asset.triangles.toLocaleString()} triangles{match&&` · ${match.candidates.find(c=>c.asset.id===asset.id)?.score.toFixed(2)}/3`}</small></button>)}</div></div>}
    {step===2&&preview&&<><div className="panel-head"><h1>Fit it in place</h1><p>Line {preview.name} up with the object in the scan. Nothing is replaced until you press the button.</p></div>
     <label className="field">Uniform scale<input type="number" min=".01" max="100" step=".05" value={Number(scale.toFixed(3))} onChange={e=>{const n=+e.target.value;if(n>=.01&&n<=100)setScale(n)}}/></label>
     <fieldset><legend>Position (metres)</legend><div className="xyz">{['X','Y','Z'].map((axis,i)=><label key={axis}>{axis}<input aria-label={`Asset ${axis} position`} type="number" step=".01" value={Number(position[i].toFixed(3))} onChange={e=>setPosition(old=>old.map((v,j)=>j===i?+e.target.value:v))}/></label>)}</div></fieldset>
     <fieldset><legend>Rotation (degrees)</legend><div className="xyz">{['X','Y','Z'].map((axis,i)=><label key={axis}>{axis}<input aria-label={`${axis} rotation`} type="number" step="15" value={rotation[i]} onChange={e=>setRotation(old=>old.map((v,j)=>j===i?+e.target.value:v))}/></label>)}</div></fieldset>
     <small><a href={preview.sourceUrl} target="_blank" rel="noreferrer">Source</a> · {preview.license}. The original scan stays intact and you can undo.</small></>}
    {step===3&&roomId&&<><div className="panel-head"><h1>{room?.name??'Your room'}</h1><p>{mine.length||replacements.length?'Check the objects a robot will handle here.':'No objects yet. Pick one in the scan to replace it with a real model.'}</p></div>
     {offline&&<Offline onRetry={()=>location.reload()}/>}
     {room&&<RoomReview room={room} objects={mine} added={replacements} check={edited?null:check} edited={edited} busy={!!busy} onChange={setMine} onRest={id=>void saveRoom({objects:mine,rest:id})}/>}
     {room&&<div className="row"><button className="grow" onClick={pick} disabled={!ready||!!busy}><MousePointerClick size={16}/>Swap an object</button>{replacements.length>0&&<button className="grow" disabled={!!busy} onClick={()=>{objects.current?.undo();setReplacements(old=>old.slice(0,-1));setStatus('Restored the original splats.')}}>Undo last swap</button>}</div>}</>}
    {step===3&&!roomId&&<>{offNotice}<div className="panel-head"><h1>Save your room</h1><p>{replacements.length?'Saved objects appear in the Compare page. Robots have not been tested with them yet.':'Nothing swapped yet. Pick an object in the room to start.'}</p>{!replacements.length&&sceneRevision>0&&<p>Saving now clears the objects saved earlier.</p>}</div>
     {replacements.length>0&&<ol className="object-list">{replacements.map(r=><li key={r.id}><strong>{r.assetId.replaceAll('_',' ')}</strong><small>{r.chosenBy==='manual'?'Chosen by you':`Chosen by ${r.chosenBy}`}</small></li>)}</ol>}
     <div className="row"><button className="grow" onClick={pick} disabled={!ready||!!busy}>Select object in scan</button><button className="grow" disabled={!replacements.length||!!busy} onClick={()=>{objects.current?.undo();setReplacements(old=>old.slice(0,-1));setStatus('Restored the original splats.')}}>Undo last replacement</button></div>
     <div className="section ruled"><h3>Take it to MuJoCo</h3><p className="hint">Exports real meshes and static MuJoCo collision approximations. Robot interaction and compatibility are not yet evaluated.</p>
      <button disabled={!!busy} onClick={()=>environmentInput.current?.click()}>{environment?'Collision environment attached':'Attach collision scene.json'}</button>
      <button disabled={off||!replacements.length||!!busy} onClick={exportScene}>{busy==='export'?'Compiling scene…':'Export object scene'}</button></div></>}
    <input ref={input} hidden type="file" multiple accept=".spz,.ply,.splat,.glb" onChange={e=>void loadFiles(e.target.files)}/>
    <input ref={environmentInput} hidden type="file" accept=".json" onChange={async e=>{try{const file=e.target.files?.[0];if(!file)return;const data=JSON.parse(await file.text());const errors=validateManifest(data);if(errors.length)throw new Error(errors.join('; '));setEnvironment(data);setStatus('Collision environment attached. It must use the same calibrated world frame.')}catch(err){setError(say(err))}}}/>
   </div>
   <div className="panel-foot">
    {step===0?(selection&&off?<button className="primary big" onClick={()=>{setMatch(null);setStep(1)}}>Choose a model</button>:selection?<><button className="primary big" disabled={!images.length||!!busy} onClick={identify}>{busy==='match'?'Comparing with Decisions…':'Identify with Decisions'}</button>{!images.length&&<small>Capture at least one view first.</small>}</>
      :<button className="primary big" disabled={!ready||!!busy} onClick={pick}><MousePointerClick size={17}/>{picking?'Click an object in the scan…':'Select object in scan'}</button>)
    :step===1?(selection?<><small>{busy==='preview'?'Loading the model…':'Choose a model above to try it in the room.'}</small><button onClick={pick} disabled={!!busy}>Pick again</button></>:<button className="primary big" disabled={!ready} onClick={pick}><MousePointerClick size={17}/>Select object in scan</button>)
    :step===2?<button className="primary big" onClick={apply} disabled={!!busy||!preview}>Replace selected splats</button>
    :roomId?<>{edited||!check?.ready?<button className="primary big" disabled={!!busy||!edited} onClick={()=>void saveRoom()}>{busy==='save'?'Saving…':'Save changes'}</button>
       :<a className="btn primary big" href={`/?view=discover&room=${roomId}`}>Teach a skill in this room</a>}{!edited&&!check?.ready&&<small>{!room?'Opening your room…':!check?'Checking the room…':!mine.length?'Swap in at least one object first.':'Nothing to save yet. Fix what is listed above.'}</small>}</>
    :<><button className="primary big" disabled={off||!!busy||!ready||!replacements.length&&!sceneRevision} onClick={saveScene}>{busy==='save'?'Saving…':'Save to simulation workspace'}</button>{!replacements.length&&!sceneRevision&&<small>Replace at least one object first.</small>}</>}
   </div>
  </aside>
  <section className="stage" aria-label="Room scan"><div className="object-viewport" ref={host}/>
   <div className="stage-top"><span className="tape">Simulation</span><div className="seg push" role="group" aria-label="Camera"><button onClick={()=>view.current?.home()}>Room view</button><button onClick={()=>view.current?.interior()}>Inside</button><button onClick={()=>view.current?.top()}>Top</button></div></div>
   {!ready&&!error&&!offline&&<div className="stage-message"><LoaderCircle className="spin" size={28}/><h2>{roomId?'Opening your room':'Opening the kitchen'}</h2></div>}
   <div className="stage-bottom"><div className="stack">{error&&<p className="object-error" role="alert">{error} <button className="link" onClick={()=>setError('')}>Dismiss</button></p>}<div className="float object-status" role="status">{status}</div></div></div>
  </section>
 </div></Shell>
}
