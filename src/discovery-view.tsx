import { useEffect, useReducer, useRef, useState, type FormEvent } from 'react';
import { Brand } from './brand';
import { ReuiSelect } from './reui-dropdown';
import { cameraBackdrop, cameraBackdropSummary, cameraTrace, canReplay, customPropRevision, customScene, discoveryLocation, discoveryUrl, draft, evidenceRows, frameIndex, frameTime, graspSourceSummary, initialDiscoveryPlayer, isManipulationTask, isPlacementTask, policySummary, recognitionSummary, replayFrames, rooms, showDiscoveryScene, stoppedBeforeMotion, taskHelp, updateDiscoveryPlayer, type CameraBackdrop, type Room, type Run, type Scene } from './discovery-player';
import { discoveryScene } from './discovery-scene';
import { CameraFeed } from './discovery-camera';
import './training.css';
import './discovery.css';

const api='/api/training/discovery';
const titles:Record<Room,string>={kitchen:'Kitchen',workshop:'Workshop',studio:'Studio'};
type Preview={rgb:string;depth:string;depth_range_mm:[number,number];depth_colors:[number,number,number][];
  camera_backdrop?:CameraBackdrop};

async function request<T>(path:string,options?:RequestInit):Promise<T>{
  const response=await fetch(api+path,options);
  if(!response.ok){
    const failure=await response.json().catch(()=>null) as {error?:string}|null;
    throw new Error(failure?.error??`The discovery service returned ${response.status}.`);
  }
  return response.json();
}

export default function Discovery(){
  const [initial]=useState(()=>discoveryLocation(location.search));
  const [room,setRoom]=useState<Room>(initial.room),[id,setId]=useState<string|undefined>(initial.run);
  const [run,setRun]=useState<Run|null>(null),[task,setTask]=useState('');
  const [examples,setExamples]=useState<string[]>([]),[layout,setLayout]=useState<Scene>();
  const [experimental,setExperimental]=useState<string[]>([]);
  const [languageLayouts,setLanguageLayouts]=useState<string[]>([]),[languageLayout,setLanguageLayout]=useState('tabletop');
  const [catalogue,setCatalogue]=useState<string[]>([]),[props,setProps]=useState(['','','']);
  const [propLabels,setPropLabels]=useState<Record<string,string>>({}),[maxProps,setMaxProps]=useState(3);
  const [controllers,setControllers]=useState<string[]>([]),[controller,setController]=useState<'search'|'vision'>('search');
  const [stations,setStations]=useState<string[]>([]),[station,setStation]=useState('kitchen');
  const [policyExamples,setPolicyExamples]=useState<string[]>([]);
  const [custom,setCustom]=useState(false),[seed,setSeed]=useState('0'),[attempt,setAttempt]=useState(-1);
  const [preview,setPreview]=useState<(Preview&{key:string})|null>(null),[previewing,setPreviewing]=useState(false);
  const [error,setError]=useState(''),[sceneError,setSceneError]=useState(''),[submitting,setSubmitting]=useState(false);
  const [{playback:{playing,time,origin,epoch,started},camera},playback]=useReducer(updateDiscoveryPlayer,initialDiscoveryPlayer);
  const [changingPause,setChangingPause]=useState(false),[pauseError,setPauseError]=useState('');
  const activeRun=useRef(initial.run);
  const host=useRef<HTMLDivElement>(null), stage=useRef<ReturnType<typeof discoveryScene>>(null);
  const live=submitting||!!id&&(!run||run.status==='refine')&&!error;
  const manipulating=run?.kind==='manipulation'||run?.kind==='semantic-lift';
  const hingeSide=run?.evidence?.hinge?.side??run?.variation?.hinge?.side;
  const placementTask=room==='kitchen'&&isPlacementTask(task);
  const vision=controllers.includes('vision')&&(controller==='vision'||placementTask);
  const manipulationTask=room==='kitchen'&&(manipulating||isManipulationTask(task)||placementTask);
  const languageTask=room==='kitchen'&&(placementTask||/^(?:pick up|lift)\s+(?!(?:the\s+)?unfamiliar\b)\S/i.test(task.trim()));
  const customEnabled=room==='kitchen'&&custom;
  const scene=customEnabled?customScene(props,seed,languageLayout,maxProps):null;
  const configuration=scene?{...scene,...customPropRevision(scene.props)}:null;
  const previewKey=JSON.stringify(configuration);
  const readyPreview=preview?.key===previewKey?preview:null;
  const sceneControlsLocked=live||previewing;
  const frames=replayFrames(run,attempt), end=frameTime(frames,frames.length-1), index=frameIndex(frames,time);
  const drawScene=showDiscoveryScene(customEnabled||!!run?.props,frames);

  useEffect(()=>{
    const abort=new AbortController();
    request<{examples:string[];experimental_examples?:string[];language_examples?:string[];language_layouts?:string[];prop_catalogue?:string[];prop_labels?:Record<string,string>;max_props?:number;controllers?:string[];stations?:string[];policy_examples?:string[];scene:Scene}>('/examples?room='+room,{signal:abort.signal})
      .then(data=>{setExamples(data.examples);setExperimental([...(data.experimental_examples??[]),...(data.language_examples??[])]);setLanguageLayouts(data.language_layouts??[]);setCatalogue(data.prop_catalogue??[]);setPropLabels(data.prop_labels??{});setMaxProps(data.max_props??3);setControllers(data.controllers??[]);setStations(data.stations??[]);setPolicyExamples(data.policy_examples??[]);setLayout(data.scene);})
      .catch(e=>{if(!abort.signal.aborted)setError(e.message);});
    return ()=>abort.abort();
  },[room]);

  useEffect(()=>{
    if(!id)return;
    const abort=new AbortController();
    let timer:number|undefined;
    async function poll(){
      try{
        const result=await request<Run>('/'+id,{cache:'no-store',signal:abort.signal});
        if(abort.signal.aborted||activeRun.current!==id)return;
        if(result.room!==room){
          setLayout(undefined);setExamples([]);setExperimental([]);setRoom(result.room);
          history.replaceState(null,'',discoveryUrl(result.room,result.id));
        }
        setRun(result);setTask(result.task);setLanguageLayout(result.layout??'tabletop');
        setController(result.controller??'search');setStation(result.station??'kitchen');
        if(result.props){setCustom(true);setProps(result.props);setSeed(String(result.seed??0));}
        if(result.status==='refine')timer=window.setTimeout(poll,400);
      }catch(e){if(!abort.signal.aborted&&activeRun.current===id)setError(e instanceof Error?e.message:'Could not read the run.');}
    }
    void poll();
    return ()=>{abort.abort();if(timer!==undefined)clearTimeout(timer);};
  },[id,room]);

  useEffect(()=>{
    if(!drawScene||!layout||!host.current)return;
    setSceneError('');
    try{
      const renderer=discoveryScene(host.current,layout,setSceneError,manipulating);
      stage.current=renderer;
      return ()=>{stage.current=null;renderer.dispose();};
    }catch{setSceneError('WebGL is unavailable. Discovery can still run without the scene.');}
  },[drawScene,layout,manipulating]);

  const goals=run?.goals;
  // First-person record of the same run; null for archives saved before the camera was recorded.
  const trace=attempt<0?cameraTrace(run):null;
  const backdrop=cameraBackdrop(run), backdropSummary=cameraBackdropSummary(run);
  // The workshop station has no scan behind it.
  const needsScan=run?.room==='kitchen'&&run.station!=='workshop';
  const recognition=run&&recognitionSummary(run);
  const graspSource=run&&graspSourceSummary(run);
  const policy=run&&policySummary(run);
  const stopped=run&&stoppedBeforeMotion(run);
  const help=layout&&taskHelp(layout);
  const targets=[...new Set((goals??[]).flatMap(g=>[g.obj,g.object,g.type==='open'&&g.min_angle_deg!==undefined?`door ≥ ${g.min_angle_deg}°`:undefined,g.a,g.b,...(g.objs??[])].filter(Boolean)))];
  const relations=[...new Set((goals??[]).flatMap(g=>g.kind==='left_of'?['left/right order']:
    g.kind==='separate'?['minimum separation']:g.kind==='row'?['row spacing']:[]))];
  useEffect(()=>{stage.current?.draw(index>=0?frames[index]:undefined);},[drawScene,frames,index,layout,manipulating]);
  useEffect(()=>{stage.current?.setGoals(goals);},[drawScene,goals,layout,manipulating]);
  useEffect(()=>{if(manipulating)stage.current?.setCamera(camera,hingeSide);},[drawScene,layout,manipulating,camera,hingeSide]);
  useEffect(()=>{
    if(!playing)return;
    const started=performance.now();
    let raf=0;
    const tick=(now:number)=>{
      const elapsed=(now-started)/1000;
      playback({type:'tick',epoch,elapsed,end});
      if(origin+elapsed<end)raf=requestAnimationFrame(tick);
    };
    raf=requestAnimationFrame(tick);
    return ()=>cancelAnimationFrame(raf);
  },[playing,end,epoch,origin]);

  function switchRoom(next:Room){
    if(next===room||sceneControlsLocked)return;
    editTask('',next);
    setCustom(false);setProps(['','','']);setSeed('0');setPreview(null);setLanguageLayout('tabletop');
    setSceneError('');setError('');setPauseError('');setExamples([]);setExperimental([]);setLayout(undefined);setRoom(next);
  }

  function editTask(value:string,next=room){
    const state=draft(next,value);
    activeRun.current=state.id;
    setTask(state.task);setId(state.id);setRun(state.run);
    setAttempt(-1);
    playback({type:'reset'});setError('');setPauseError('');
    history.replaceState(null,'',state.url);
  }

  async function discover(event:FormEvent<HTMLFormElement>){
    event.preventDefault();
    if(sceneControlsLocked||!task.trim()||customEnabled&&(!configuration||!readyPreview||!languageTask))return;
    editTask(task);setSubmitting(true);
    try{
      const started=await request<{id:string;status:'refine'}>('',{
        method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({
          room,task,...(configuration??(languageTask&&languageLayout!=='tabletop'?{layout:languageLayout}:{})),
          ...(languageTask&&vision?{controller:'vision',...(station!=="kitchen"&&!customEnabled?{station}:{})}:{}),
        }),
      });
      activeRun.current=started.id;setId(started.id);
      history.replaceState(null,'',discoveryUrl(room,started.id));
    }catch(e){setError(e instanceof Error?e.message:'Discovery could not start.');}
    finally{setSubmitting(false);}
  }

  async function capturePreview(){
    if(sceneControlsLocked||!configuration)return;
    setPreviewing(true);setPreview(null);setError('');
    try{
      const result=await request<Preview>('/preview',{
        method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({room,...configuration}),
      });
      setPreview({key:previewKey,...result});
    }catch(e){setError(e instanceof Error?e.message:'Could not preview the kitchen.');}
    finally{setPreviewing(false);}
  }

  async function togglePause(){
    if(!run||run.status!=='refine'||changingPause)return;
    const action=run.paused?'resume':'pause';
    setChangingPause(true);setPauseError('');
    try{
      const {paused}=await request<{paused:boolean}>('/'+run.id+'/'+action,{method:'POST'});
      setRun(current=>current?.id===run.id&&current.status==='refine'?{...current,paused}:current);
    }catch(e){setPauseError(e instanceof Error?e.message:'Could not change the worker state.');}
    finally{setChangingPause(false);}
  }

  return <main className="train discover-page">
    <header><a href="/" aria-label="Morpheus home"><Brand/></a><a href="/?view=train">Back to training</a></header>
    <div className="discover-grid">
      <section className="discover-controls">
        <h1>Discover skills</h1>
        <p>Describe what the supported G1 should do. It searches for physical controls, then checks them from new starts.</p>
        <nav aria-label="Discovery room">{rooms.map(name=><button key={name} type="button" aria-pressed={name===room}
          disabled={sceneControlsLocked} onClick={()=>switchRoom(name)}>{titles[name]}</button>)}</nav>
        <form onSubmit={discover}>
          <label htmlFor="discovery-task">Task</label>
          <textarea id="discovery-task" aria-label="Task" aria-describedby={help?'discovery-task-help':undefined} rows={4} maxLength={500} disabled={live}
            value={task} onChange={e=>editTask(e.currentTarget.value)}/>
          {(languageTask||customEnabled)&&languageLayouts.length>0&&<label htmlFor="discovery-layout">Object layout
            <ReuiSelect id="discovery-layout" aria-label="Object layout" value={languageLayout} disabled={sceneControlsLocked} onChange={e=>{setLanguageLayout(e.currentTarget.value);setPreview(null);editTask(task);}}>
              {languageLayouts.map(name=><option key={name} value={name}>{name}</option>)}
            </ReuiSelect>
          </label>}
          {languageTask&&controllers.length>1&&<label htmlFor="discovery-controller">Controller
            <ReuiSelect id="discovery-controller" aria-label="Controller" value={vision?'vision':'search'} disabled={sceneControlsLocked||placementTask}
              onChange={e=>{setController(e.currentTarget.value as 'search'|'vision');editTask(task);}}>
              <option value="search">Trial search</option>
              <option value="vision">Vision policy</option>
            </ReuiSelect>
          </label>}
          {languageTask&&vision&&!customEnabled&&stations.length>1&&<label htmlFor="discovery-station">Station
            <ReuiSelect id="discovery-station" aria-label="Station" value={station} disabled={sceneControlsLocked}
              onChange={e=>{setStation(e.currentTarget.value);editTask(task);}}>
              {stations.map(name=><option key={name} value={name}>{name}</option>)}
            </ReuiSelect>
          </label>}
          {room==='kitchen'&&catalogue.length>0&&<label className="discover-mixed-toggle"><input type="checkbox" checked={custom}
            disabled={sceneControlsLocked} onChange={e=>{setCustom(e.currentTarget.checked);setPreview(null);editTask(task);}}/> Choose mixed props</label>}
          {customEnabled&&<fieldset className="discover-custom">
            <legend>Custom kitchen scene</legend>
            {props.map((prop,i)=><label key={i} htmlFor={'discovery-prop-'+i}>Prop {i+1}
              <ReuiSelect id={'discovery-prop-'+i} aria-label={'Prop '+(i+1)} value={prop} disabled={sceneControlsLocked}
                onChange={e=>{const value=e.currentTarget.value;setProps(old=>old.map((p,j)=>j===i?value:p));setPreview(null);editTask(task);}}>
                <option value="">Choose a prop</option>
                {catalogue.map(name=><option key={name} value={name} disabled={props.some((p,j)=>i!==j&&p===name)}>{propLabels[name]?propLabels[name]+' (local)':name}</option>)}
              </ReuiSelect>
              {props.length>1&&<button type="button" disabled={sceneControlsLocked} aria-label={'Remove prop '+(i+1)}
                onClick={()=>{setProps(old=>old.filter((_,j)=>j!==i));setPreview(null);editTask(task);}}>Remove</button>}
            </label>)}
            <button type="button" disabled={sceneControlsLocked||props.length>=Math.min(maxProps,catalogue.length)}
              onClick={()=>{setProps(old=>[...old,'']);setPreview(null);editTask(task);}}>Add prop</button>
            <label>Scene seed <input type="number" min={0} max={2**32-1} step={1} required value={seed}
              disabled={sceneControlsLocked} onChange={e=>{setSeed(e.currentTarget.value);setPreview(null);editTask(task);}}/></label>
            <button type="button" disabled={sceneControlsLocked||!configuration} onClick={()=>void capturePreview()}>
              {previewing?'Capturing preview…':'Preview first-person camera'}</button>
            {!languageTask&&<p>Ask to pick up one object, for example “Pick up the small metal lantern.” The prompt does not change the scene.</p>}
          </fieldset>}
          {languageTask&&<p>{placementTask?'Name one object and a direction: left, right, forward or back.':'Describe one object to lift.'} Exclusions, negation, alternatives, lists and extra actions are not supported.</p>}
          <button type="submit" disabled={sceneControlsLocked||!task.trim()||customEnabled&&(!readyPreview||!languageTask)}>Discover</button>
          {help&&<div className="discover-help">
            {manipulationTask
              ? <p id="discovery-task-help">Describe one object to lift from the kitchen counter. The camera can stop if the target is missing or ambiguous. Cupboard targets are minimum angles.</p>
              : <p id="discovery-task-help"><strong>Objects:</strong> {help.objects}<br/>
                <strong>Board bounds:</strong> {help.bounds}. Edges, obstacles and robot reach limit valid targets.</p>}
            <details>
              <summary>Task syntax and learning limits</summary>
              {!manipulationTask&&<><ul>{help.patterns.map(pattern=><li key={pattern}>{pattern}</li>)}</ul>
                <p>Replace A, B and C with object names, x and y with coordinates, and d with a distance in meters.
                  Choose one direction or axis where shown. Join complete goals with “and”.</p></>}
              {room==='kitchen'&&<p>For cupboard and lift goals, try “Open the cupboard to 55 degrees” or
                “Pick up unfamiliar object 314”. Include “inside” with a cupboard-opening goal to lift from the shelf.</p>}
              <p>Up to {run?.progress.budget??192} trials, with 12 control segments for pushing and 18 for
                cupboard and lift tasks. New tasks may not
                converge; the verified examples below are a starting point.</p>
            </details>
          </div>}
        </form>
        {error&&<p role="alert">{error}</p>}
        {run&&<section aria-label="Discovery progress">
          <h2>{run.status==='passed'?(run.kind==='semantic-lift'&&needsScan&&!backdrop?.registered_kitchen?
            'Archived lift · camera backdrop unverified':'Verified'):run.status==='failed'?(stopped?'Stopped before moving':run.progress.stage==='blind'?'Not verified: camera stopped':run.failure_code==='held_starts_failed'?'Not qualified: unseen starts':'Not verified'):run.paused?'Search paused':run.progress.stage==='revalidate'?'Checking unseen starts':policy?'Running the vision policy':'Exploring controls'}</h2>
          {backdropSummary&&<p role={needsScan&&!backdrop?.registered_kitchen?'alert':undefined}>
            Camera backdrop: {backdropSummary}</p>}
          {recognition&&<p aria-label={recognition.refused?'Request refusal':'Camera recognition'}>{recognition.text}</p>}
          <progress max={run.progress.budget} value={run.progress.trial} aria-label={policy?'Grasp attempts':'Discovery trials'}/>
          <p role="status">{policy??`${run.progress.trial} / ${run.progress.budget} trials`}
            {run.progress.best!==null&&!stopped&&` · best score ${run.progress.best.toFixed(3)}`}
            {graspSource&&` · ${graspSource}`}
            {run.progress.segments!=null&&` · ${run.progress.segments} control segments`}
            {run.status!=='refine'&&` · ${run.revalidation.passed}/${run.revalidation.total} unseen starts`}</p>
          {run.status!=='refine'&&run.revalidation.as_is!==undefined&&
            <p>{run.revalidation.as_is} passed {manipulating?'frozen':'as-is'} · {run.revalidation.replanned} passed with replanning</p>}
          {run.kind==='semantic-lift'&&run.revalidation.cases?.some(c=>!c.success)&&
            <ul aria-label="Unseen-start failures">{run.revalidation.cases.filter(c=>!c.success).map(c=>
              <li key={c.pose_seed}>Seed {c.pose_seed}: {c.reason??c.failure_code?.replaceAll('_',' ')??'not verified'}</li>)}</ul>}
          {run.evidence&&<section aria-label="Manipulation evidence">
            <h3>{run.evidence.partial?'Partial physics evidence · before camera stop':'Physics evidence'}</h3>
            <dl className="discover-evidence">{evidenceRows(run.evidence,goals).map(([label,value])=>
              <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>
          </section>}
          {run.status==='refine'&&<button type="button" disabled={changingPause||run.progress.stage==='finalizing'}
            onClick={()=>void togglePause()}>{run.paused?'Resume search':'Pause search'}</button>}
          {pauseError&&<p role="alert">{pauseError}</p>}
          {run.error&&!recognition?.refused&&<p>{run.error}</p>}
          <a href={discoveryUrl(room,run.id)}>Link to this run</a>
        </section>}
        <section aria-label="Example requests"><h2>Examples</h2>
          {[...examples.filter(isManipulationTask),...experimental,...policyExamples,...examples.filter(text=>!isManipulationTask(text))].map(text=>
            <button className="example" key={text} disabled={live} onClick={()=>editTask(text)}>{text}
              {experimental.includes(text)&&' (experimental)'}</button>)}
          {!examples.length&&<p>No verified examples for this room yet.</p>}</section>
      </section>
      <section className="discover-stage" aria-label={titles[room]+' discovery replay'}>
        {!drawScene&&<section aria-label="First-person preview" className="discover-preview">
          <h2>First-person preview · before motion</h2>
          <p>Scene props: {(run?.props??configuration?.props??props.filter(Boolean)).map(name=>propLabels[name]??name).join(', ')||'None selected'}
            {configuration&&` · ${configuration.layout} · seed ${configuration.seed}`}</p>
          {readyPreview?<>{readyPreview.camera_backdrop&&!readyPreview.camera_backdrop.registered_kitchen&&
            <p role="alert">Camera backdrop: {cameraBackdropSummary(readyPreview)}. This preview is not from the registered kitchen.</p>}
          <div className="discover-preview-images">
            <figure><img src={readyPreview.rgb} alt="Initial head camera RGB"/><figcaption>Head camera · RGB</figcaption></figure>
            <figure><img src={readyPreview.depth} alt="Initial head camera depth"/><figcaption>Head camera · depth (mm)</figcaption></figure>
          </div><div className="discover-depth-legend" aria-label="Depth scale in millimeters">
            {readyPreview.depth_range_mm[0]} mm or nearer
            <span style={{backgroundImage:`linear-gradient(to right,${readyPreview.depth_colors.map(c=>`rgb(${c.join(',')})`).join(',')})`}}/>
            {readyPreview.depth_range_mm[1]} mm or farther
          </div><p>Dark gray: no depth reading.</p></>:<p>Select props and preview the scene before discovery.</p>}
        </section>}
        {drawScene&&<div ref={host} className="discover-canvas"/>}
        {targets.length>0&&<div className="discover-target">Target: {targets.join(', ')}
          {relations.length>0&&` · ${relations.join(', ')}`}</div>}
        {drawScene&&sceneError&&<p role="status">{sceneError}</p>}
        {drawScene&&manipulating&&<nav aria-label="Manipulation camera">
          <button type="button" aria-pressed={camera==='overview'} onClick={()=>
            playback({type:'camera',view:'overview'})}>G1 view</button>
          <button type="button" aria-pressed={camera==='close-up'} onClick={()=>
            playback({type:'camera',view:'close-up'})}>Gripper close-up</button>
        </nav>}
        <div className="discover-replay">
          {!!run?.wrist_attempts?.length&&<label htmlFor="discovery-track">Replay track <ReuiSelect id="discovery-track" aria-label="Replay track" value={attempt}
            onChange={e=>{setAttempt(Number(e.currentTarget.value));playback({type:'reset'});}}>
            <option value={-1}>Nominal result</option>
            {run.wrist_attempts.map((_,i)=><option key={i} value={i}>Wrist attempt {i+1}</option>)}
          </ReuiSelect></label>}
          {canReplay(run,attempt)&&<>
            <button type="button" onClick={()=>playback({type:'replay'})} disabled={playing}>Replay</button>
            {(playing||started&&time<end)&&<button type="button" onClick={()=>
              playback(playing?{type:'pause'}:{type:'resume',end})
            }>{playing?'Pause':'Resume'}</button>}
          </>}
          <label>Scrub <input aria-label="Scrub replay" type="range" min={0} max={end} step="any"
            value={time} disabled={!frames.length}
            onChange={e=>playback({type:'scrub',time:e.currentTarget.valueAsNumber})}/></label>
          <output>{time.toFixed(1)} / {end.toFixed(1)} s</output>
        </div>
        {trace&&<CameraFeed trace={trace} time={time} onScrub={value=>playback({type:'scrub',time:value})}/>}
        {drawScene&&room==='kitchen'&&<p>{manipulating?'The manipulation counter uses estimated kitchen registration.':
          'The orange push board uses estimated kitchen registration.'} Drag to orbit.</p>}
      </section>
    </div>
  </main>;
}
