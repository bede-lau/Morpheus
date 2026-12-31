import { useEffect, useReducer, useRef, useState, type FormEvent } from 'react';
import { Box, Hand, Pause, Play, Plus, RotateCcw, Square, X } from 'lucide-react';
import { Shell } from './ui/shell';
import { useActionGuard } from './ui/action-guard';
import { Facts, Fold, Notice, Offline, type Tone } from './ui/kit';
import { readRecent, recentVerdict, saveRecent, type Recent } from './ui/recent';
import { ReuiSelect } from './reui-dropdown';
import { RoomProblems } from './room-review';
import { listRooms, type RoomCheck, type RoomSummary } from './rooms';
import { cameraBackdrop, cameraBackdropSummary, cameraTrace, canReplay, customPropRevision, customScene, fillCounter, kitchenStarters, discoveryLocation, discoveryUrl, draft, evidenceRows, frameIndex, frameTime, graspSourceSummary, initialDiscoveryPlayer, refusedActions, suggestActions, triedActions, type RoomAction, isManipulationTask, isOwnRoom, isPlacementTask, policySummary, recognitionSummary, replayFrames, rooms, showDiscoveryScene, stepsSummary, stoppedBeforeMotion, taskHelp, updateDiscoveryPlayer, type CameraBackdrop, type DiscoveryFrame, type Room, type Run, type Scene } from './discovery-player';
import { interruptedSteps, isStepsTask, stopText, usePlan, type Plan } from './discovery-steps';
import { StepsList } from './discovery-steps-list';
import { discoveryScene } from './discovery-scene';
import { CameraFeed } from './discovery-camera';
import { request, ServiceDown, watchDiscoveryRun } from './discovery-request';
import { CHORE_TASK, choreHref, choreLaunch, hostedChoreLocation, isChoreRunId } from './hosted';
import './discovery.css';

const titles:Record<string,string>={kitchen:'Kitchen',workshop:'Workshop',studio:'Studio','sequence-demo':'Chore'};
type Preview={rgb:string;depth:string;depth_range_mm:[number,number];depth_colors:[number,number,number][];
  camera_backdrop?:CameraBackdrop};

const readPlan=(task:string,signal:AbortSignal)=>request<Omit<Plan,'task'>>('/steps',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({task}),signal});

// On short screens the pinned action bar can cover a newly mounted message.
function revealChoreMessage(message:HTMLElement|null){
  message?.scrollIntoView({block:'nearest'});
}

export default function Discovery({hostedChore=false,ownerKey,launchHosted,replayOrigin}:{hostedChore?:boolean;ownerKey?:string;launchHosted?:()=>Promise<{id:string}>;replayOrigin?:string|false}){
  const [initial]=useState(()=>hostedChore?hostedChoreLocation(location.search):discoveryLocation(location.search));
  const [setupError,setSetupError]=useState(''),[readRetry,setReadRetry]=useState(0);
  const [room,setRoom]=useState<Room>(initial.room),[id,setId]=useState<string|undefined>(initial.run);
  const [run,setRun]=useState<Run|null>(null),[task,setTask]=useState(()=>hostedChore?CHORE_TASK:initial.run?'':new URLSearchParams(location.search).get('task')?.slice(0,500)??'');
  const [examples,setExamples]=useState<string[]>([]),[layout,setLayout]=useState<Scene>();
  const [experimental,setExperimental]=useState<string[]>([]);
  const [languageLayouts,setLanguageLayouts]=useState<string[]>([]),[languageLayout,setLanguageLayout]=useState('tabletop');
  const [catalogue,setCatalogue]=useState<string[]>([]),[props,setProps]=useState(['','','']);
  const [propLabels,setPropLabels]=useState<Record<string,string>>({}),[maxProps,setMaxProps]=useState(3);
  const [controllers,setControllers]=useState<string[]>([]),[controller,setController]=useState<'search'|'vision'|'steps'>('search');
  const [stations,setStations]=useState<string[]>([]),[station,setStation]=useState('kitchen');
  const [policyExamples,setPolicyExamples]=useState<string[]>([]),[stepExamples,setStepExamples]=useState<string[]>([]);
  const [mine,setMine]=useState<RoomSummary[]>([]),[own,setOwn]=useState<{check:RoomCheck;current:boolean;room:{id:string;name:string;revision:number;digest:string}}|null>(null),[solid,setSolid]=useState(false);
  const [actions,setActions]=useState<RoomAction[]>([]);
  const [starter,setStarter]=useState(false);
  const [custom,setCustom]=useState(false),[seed,setSeed]=useState('0'),[attempt,setAttempt]=useState(-1);
  const [preview,setPreview]=useState<(Preview&{key:string})|null>(null),[previewing,setPreviewing]=useState(false);
  const [error,setError]=useState(''),[sceneError,setSceneError]=useState(''),[submitting,setSubmitting]=useState(false);
  const [rendererFailed,setRendererFailed]=useState(false);
  const [{playback:{playing,time,origin,epoch,started},camera},playback]=useReducer(updateDiscoveryPlayer,initialDiscoveryPlayer);
  const [changingPause,setChangingPause]=useState(false),[offline,setOffline]=useState(false),[reconnecting,setReconnecting]=useState<false|(()=>void)>(false),[retry,setRetry]=useState(0),[pauseError,setPauseError]=useState('');
  const [recent,setRecent]=useState<Recent[]>(()=>hostedChore&&!ownerKey?[]:readRecent(ownerKey)),[canceling,setCanceling]=useState(false);
  const activeRun=useRef(initial.run), panel=useRef<HTMLDivElement>(null);
  const guardAction=useActionGuard();
  const host=useRef<HTMLDivElement>(null), stage=useRef<ReturnType<typeof discoveryScene>>(null);
  const live=submitting||!!id&&(!run||run.status==='refine')&&!error&&!(offline&&!run);
  const manipulating=run?.kind==='manipulation'||run?.kind==='semantic-lift'||run?.kind==='steps';
  const stepsTask=run?run.kind==='steps':room==='sequence-demo'?!!task.trim():(isOwnRoom(room)||room==='kitchen'&&stepExamples.length>0)&&isStepsTask(task);
  const previewPlan=stepsTask&&!run&&!live&&!offline&&(!hostedChore||!!layout&&!id);
  const {plan,error:planError}=usePlan(hostedChore?CHORE_TASK:task,previewPlan,readPlan);
  const choreError=setupError||planError||(plan&&(plan.question||plan.steps.length!==2)?plan.message||'The simulator could not prepare both steps.':'');
  const choreReady=!!layout&&!choreError&&plan?.steps?.length===2;
  const hingeSide=run?.evidence?.hinge?.side??run?.variation?.hinge?.side;
  const placementTask=room==='kitchen'&&!stepsTask&&isPlacementTask(task);
  const vision=!stepsTask&&controllers.includes('vision')&&(controller==='vision'||placementTask);
  const manipulationTask=room==='kitchen'&&(manipulating||stepsTask||isManipulationTask(task)||placementTask);
  // Before a run, look at the place the task will use: the counter for lifting, the board for pushing.
  const counterView=!isOwnRoom(room)&&room!=='sequence-demo'&&(manipulating||!run&&room==='kitchen'&&(!task.trim()||manipulationTask));
  const languageTask=room==='kitchen'&&(stepsTask||placementTask||/^(?:pick up|lift)\s+(?!(?:the\s+)?unfamiliar\b)\S/i.test(task.trim()));
  const customEnabled=room==='kitchen'&&custom;
  const scene=customEnabled?customScene(props,seed,languageLayout,maxProps):null;
  const configuration=scene?{...scene,...customPropRevision(scene.props)}:null;
  const previewKey=JSON.stringify(configuration);
  const readyPreview=preview?.key===previewKey?preview:null;
  const sceneControlsLocked=live||previewing;
  const frames=replayFrames(run,attempt), end=frameTime(frames,frames.length-1);
  // An interrupted hosted run can retain only the last part of the recording.
  const start=hostedChore?frameTime(frames,0):0;
  const playhead=run?.kind==='steps'&&!started?end:time, index=frameIndex(frames,playhead);
  const showReplay=frames.length>0&&(!live||run?.kind!=='steps'||canReplay(run,attempt));
  const positionsOnly=hostedChore&&rendererFailed&&!!layout&&showReplay;
  const drawScene=hostedChore||showDiscoveryScene(customEnabled||!!run?.props,frames);
  const replayControl=useRef<HTMLButtonElement>(null);
  const inReplay=playing||started&&time<end;
  const ReplayIcon=playing?Pause:inReplay?Play:RotateCcw;

  function replay(){
    if(window.matchMedia('(max-width:760px) and (max-height:740px)').matches)window.scrollTo({top:0});
    // Restarting from a paused frame disables the separate restart button.
    replayControl.current?.focus({preventScroll:true});
    playback({type:'replay',start});
  }

  // A run keeps the version of the room it used, so its replay stays true after later edits.
  const ownRoom=isOwnRoom(room), ranOn=ownRoom&&run?.room===room?run.room_revision?.digest:undefined;
  const roomName=ownRoom?own?.room.name??run?.room_revision?.name??mine.find(r=>r.id===room)?.name??'Your room':titles[room];
  useEffect(()=>{if(!hostedChore)listRooms().then(setMine).catch(()=>setMine([]));},[hostedChore,retry]);
  useEffect(()=>{
    const abort=new AbortController();
    // Only the built-in tabletop scene is available on a hosted worker.
    if(hostedChore){
      if(initial.run)return;
      request<{scene:Scene}>('/examples?room='+choreLaunch.room,{signal:abort.signal})
        .then(({scene})=>{
          if(abort.signal.aborted)return;
          if(scene?.name!==choreLaunch.room)throw new Error('The Chore scene is unavailable.');
          setLayout(scene);
        })
        .catch(e=>{if(!abort.signal.aborted)setSetupError(e.message||'Could not load the Chore scene.');});
      return ()=>abort.abort();
    }
    setOwn(null);
    request<{check?:RoomCheck;current?:boolean;room?:{id:string;name:string;revision:number;digest:string};examples:string[];experimental_examples?:string[];language_examples?:string[];language_layouts?:string[];prop_catalogue?:string[];prop_labels?:Record<string,string>;max_props?:number;controllers?:string[];stations?:string[];policy_examples?:string[];step_examples?:string[];actions?:RoomAction[];scene:Scene|null}>('/examples?room='+room+(ranOn?'&digest='+ranOn:''),{signal:abort.signal})
      .then(data=>{setExamples(data.examples);setActions(data.actions??[]);setExperimental([...(data.experimental_examples??[]),...(data.language_examples??[])]);setLanguageLayouts(data.language_layouts??[]);setCatalogue(data.prop_catalogue??[]);setPropLabels(data.prop_labels??{});setMaxProps(data.max_props??3);setControllers(data.controllers??[]);setStations(data.stations??[]);setPolicyExamples(data.policy_examples??[]);setStepExamples(data.step_examples??[]);setLayout(data.scene??undefined);setOwn(data.check&&data.room?{check:data.check,room:data.room,current:data.current!==false}:null);setOffline(false);})
      .catch(e=>{if(!abort.signal.aborted){if(e instanceof ServiceDown)setOffline(true);else setError(e.message);}});
    return ()=>abort.abort();
  },[room,retry,ranOn,hostedChore,initial.run]);

  useEffect(()=>{
    if(!id)return;
    let openedScene=false;
    const stop=watchDiscoveryRun(id,{
      onRun(result,reconnected){
        if(activeRun.current!==id)return;
        if(reconnected){setReconnecting(false);if(!hostedChore)setRetry(n=>n+1);}
        if(hostedChore){
          if(!openedScene){
            if(!result.hosted_scene)throw new Error('The saved run is missing its tabletop scene.');
            // A stale tab may have adopted a run from a different setup.
            // Use its archived scene once and keep the renderer during polling.
            setLayout(result.hosted_scene);
            openedScene=true;
          }
          setRun(result);
          if(result.status!=='refine'&&ownerKey)setRecent(saveRecent(result,ownerKey));
          return;
        }
        if(result.room!==room){
          setLayout(undefined);setExamples([]);setExperimental([]);setRoom(result.room);
          history.replaceState(null,'',discoveryUrl(result.room,result.id));
        }
        setRun(result);setTask(result.task);setLanguageLayout(result.layout??'tabletop');
        setController(result.controller??'search');setStation(result.station??'kitchen');
        if(result.props){setCustom(true);setProps(result.props);setSeed(String(result.seed??0));}
        if(result.status!=='refine')setRecent(saveRecent(result));
      },
      onDisconnect(retryNow){
        if(activeRun.current===id)setReconnecting(()=>retryNow);
      },
      onError(message){
        if(activeRun.current!==id)return;
        if(hostedChore){setRun(null);playback({type:'reset'});}
        setReconnecting(false);setError(message);
      },
    });
    return ()=>{stop();setReconnecting(false);};
  },[id,room,hostedChore,ownerKey,readRetry]);

  useEffect(()=>{
    if(!drawScene||!layout||!host.current)return;
    setSceneError('');setRendererFailed(false);
    try{
      const renderer=discoveryScene(host.current,layout,setSceneError,counterView,hostedChore?setRendererFailed:undefined);
      stage.current=renderer;
      return ()=>{stage.current=null;renderer.dispose();};
    }catch{setRendererFailed(true);setSceneError('WebGL is unavailable. Discovery can still run without the scene.');}
  },[drawScene,layout,counterView,hostedChore]);
  useEffect(()=>{stage.current?.setSolid(solid);},[drawScene,layout,counterView,solid]);

  const goals=run?.goals;
  // First-person record of the same run; null for archives saved before the camera was recorded.
  const trace=!hostedChore&&attempt<0?cameraTrace(run):null;
  const backdrop=cameraBackdrop(run), backdropSummary=cameraBackdropSummary(run);
  // The workshop station has no scan behind it.
  const needsScan=run?.room==='kitchen'&&run.station!=='workshop';
  const recognition=run&&recognitionSummary(run);
  const graspSource=run&&graspSourceSummary(run);
  const policy=run&&policySummary(run);
  const several=run&&stepsSummary(run);
  const interruption=run&&interruptedSteps(run);
  const stopped=run&&stoppedBeforeMotion(run);
  const help=!hostedChore&&layout&&taskHelp(layout);
  const targets=[...new Set((goals??[]).flatMap(g=>[g.obj,g.object,g.type==='open'&&g.min_angle_deg!==undefined?`door ≥ ${g.min_angle_deg}°`:undefined,g.a,g.b,...(g.objs??[])].filter(Boolean)))];
  const relations=[...new Set((goals??[]).flatMap(g=>g.kind==='left_of'?['left/right order']:
    g.kind==='separate'?['minimum separation']:g.kind==='row'?['row spacing']:[]))];
  useEffect(()=>{stage.current?.draw(index>=0?frames[index]:undefined);},[drawScene,frames,index,layout,counterView]);
  useEffect(()=>{stage.current?.setGoals(goals);},[drawScene,goals,layout,counterView]);
  useEffect(()=>{if(counterView)stage.current?.setCamera(camera,hingeSide);},[drawScene,layout,counterView,camera,hingeSide]);
  useEffect(()=>{
    if(!hostedChore||!playing)return;
    // A background tab can stop drawing while the replay clock keeps running.
    const pauseWhenHidden=()=>{if(document.hidden)playback({type:'pause'});};
    document.addEventListener('visibilitychange',pauseWhenHidden);
    pauseWhenHidden();
    return ()=>document.removeEventListener('visibilitychange',pauseWhenHidden);
  },[hostedChore,playing]);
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
    setStarter(false);setCustom(false);setProps(['','','']);setSeed('0');setPreview(null);setLanguageLayout('tabletop');setStation('kitchen');
    setSceneError('');setError('');setPauseError('');setExamples([]);setActions([]);setExperimental([]);setLayout(undefined);setRoom(next);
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
    if(hostedChore&&(id||!choreReady||!launchHosted))return;
    if(sceneControlsLocked||!task.trim()||ownRoom&&(!own?.check.ready||!own.current)||customEnabled&&(!configuration||!readyPreview||!languageTask)||stepsTask&&!run&&!plan?.steps.length)return;
    editTask(task);setSubmitting(true);panel.current?.scrollTo({top:0});
    try{
      const started=launchHosted?await launchHosted():await request<{id:string;status:'refine'}>('',{
        method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({
          room,task,...(ownRoom&&own?{room_digest:own.room.digest}:{}),...(configuration??(languageTask&&languageLayout!=='tabletop'?{layout:languageLayout}:{})),
          ...(stepsTask?{controller:'steps',robot:'g1',...(!ownRoom&&room!=='sequence-demo'&&station!=="kitchen"&&!customEnabled?{station}:{})}
            :languageTask&&vision?{controller:'vision',...(station!=="kitchen"&&!customEnabled?{station}:{})}:{}),
        }),
      });
      if(hostedChore&&!isChoreRunId(started.id))throw new Error('The simulator did not return a valid run link.');
      activeRun.current=started.id;setId(started.id);
      history.replaceState(null,'',discoveryUrl(room,started.id));
    }catch(e){
      setError(e instanceof Error?e.message:'Discovery could not start.');
    }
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

  async function cancel(){
    if(!run||run.status!=='refine'||run.progress.stage==='finalizing'||canceling)return;
    setCanceling(true);setPauseError('');
    try{await request('/'+run.id+'/cancel',hostedChore
      ?{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'}
      :{method:'POST'});}
    catch(e){setPauseError(e instanceof Error?e.message:'Could not stop the run.');}
    finally{setCanceling(false);}
  }

  function changeScene(){setStarter(false);setPreview(null);editTask(task);}

  const starters=room==='kitchen'&&(!custom||starter)&&controllers.includes('vision')&&languageLayouts.includes('tabletop')
    ?kitchenStarters(catalogue,maxProps):[];
  function loadStarter(item:ReturnType<typeof kitchenStarters>[number]){
    if(sceneControlsLocked)return;
    setCustom(true);setStarter(true);setProps(item.props);setSeed('0');setLanguageLayout('tabletop');
    setStation('kitchen');setController('vision');setPreview(null);editTask(item.task);
  }

  function fillProps(){
    setProps(old=>fillCounter(old,task,catalogue,propLabels));
    changeScene();
  }

  const refused=refusedActions(actions);
  const allExamples=ownRoom?[...stepExamples,...triedActions(actions).map(a=>a.text),...examples]:[...examples.filter(isManipulationTask),...experimental,...policyExamples,...stepExamples,...examples.filter(text=>!isManipulationTask(text))];
  // Lead with everyday requests; the full list stays one click away.
  const lead=ownRoom?[...stepExamples,...suggestActions(actions,examples)]:[...experimental.filter(t=>/^pick up/i.test(t)).slice(0,1),...policyExamples.slice(0,1),...stepExamples.slice(0,1),...examples.slice(0,stepExamples.length?1:2)].filter(t=>allExamples.includes(t));
  const example=(text:string)=><li key={text}><button type="button" aria-pressed={text===task} disabled={sceneControlsLocked} onClick={()=>{if(starter){setStarter(false);setCustom(false);setPreview(null);}editTask(text);}}>{text}{(experimental.includes(text)||stepExamples.includes(text))&&' (experimental)'}</button></li>;
  const unverifiedBackdrop=needsScan&&!backdrop?.registered_kitchen;
  const archived=run?.kind==='semantic-lift'&&unverifiedBackdrop;
  const heading=!run?'':interruption?interruption.heading:run.status==='passed'?(archived?'Archived lift · camera backdrop unverified':'Verified')
    :run.status==='failed'?(stopped?'Stopped before moving':run.progress.stage==='blind'?'Not verified: camera stopped':run.failure_code==='held_starts_failed'?'Not qualified: unseen starts':several&&run.stop?.step?`Stopped at step ${run.stop.step}`:'Not verified')
    :run.paused?several?'Paused':'Search paused':run.progress.stage==='revalidate'?'Checking unseen starts':several?'Carrying out the steps':policy?'Running the vision policy':'Exploring controls';
  const tone:Tone=!run||run.status==='refine'?'live':run.status==='passed'?archived?'warn':'ok':'bad';
  const setup=configuration?`${configuration.props.length} chosen objects · ${configuration.layout} · seed ${configuration.seed}`:customEnabled?'Not complete':'';
  const blocker=ownRoom&&!own?offline?'Start the simulator first.':'Checking your room…':ownRoom&&!own!.check.ready?'Fix the room first. What to do is listed above.':ownRoom&&!own!.current?'The room has changed since this run.':!task.trim()?'Type a task or pick an example to start.':stepsTask&&!run&&!plan?.steps.length?planError||(plan?.message?plan.question?'Answer the question above first.':'Change the request first. The reason is above.':offline?'Start the simulator first.':'Reading the steps…'):customEnabled&&!languageTask?'Ask to pick up one object, for example “Pick up the small metal lantern.” The prompt does not change the scene.'
    :customEnabled&&!configuration?'Choose every object and a whole-number seed.':customEnabled&&!readyPreview?'Check the robot’s view first, then Discover.':'';

  const title=hostedChore?'G1 tabletop chore':'Discover skills';
  const replayError=hostedChore&&id&&!layout&&error;
  const openingChore=hostedChore&&id&&!run&&!error;
  return <Shell section="teach" page="discover" title={title} next={!hostedChore&&run?.status==='passed'?{label:'Compare robots',href:'/?view=workspace'}:undefined}>
    <div className={'studio discover-grid'+(trace?' with-camera':'')}>
      <section className="panel discover-controls" aria-label="Task and result">
        <div className="panel-body" ref={panel}>
          {hostedChore&&<div className="panel-head"><h1>{title}</h1>
            {!run&&!live&&<p>{CHORE_TASK}</p>}</div>}
          {!hostedChore&&!run&&!live&&<div className="panel-head"><h1>Discover skills</h1>
            <p>Describe one job for the G1. It works out how to do it in simulation, then proves it from starts it has not seen.</p></div>}
          {offline&&<Offline onRetry={()=>setRetry(n=>n+1)}/>}
          {reconnecting&&<Notice tone="warn" role="status">Reconnecting to the simulator. What you see here may be out of date.
            <button type="button" className="link" ref={openingChore?revealChoreMessage:undefined} onClick={hostedChore?reconnecting:()=>setReadRetry(n=>n+1)}>Retry now</button>
          </Notice>}
          {error&&!replayError&&<p role="alert" ref={hostedChore?revealChoreMessage:undefined}>{error}</p>}
          {hostedChore&&choreError&&<Notice tone="warn" role="alert"><p ref={revealChoreMessage}>{choreError}</p></Notice>}
          {!hostedChore&&(run||live)&&<h1 className="sr-only">Discover skills</h1>}
          {live&&!run&&<div role="status" className="discover-verdict" data-tone="live"><h2><span className="dot" data-tone="live"/>{task&&!(hostedChore&&id)?'Starting the run':'Opening the run'}</h2>{task&&<p>“{task}”</p>}</div>}
          {run&&<section aria-label="Discovery progress" className="section">
            <div className="discover-verdict" data-tone={tone}>
              <h2>{run.status==='refine'&&<span className="dot" data-tone={run.paused?'warn':'live'}/>}{heading}</h2>
              <p>“{run.task}”</p>
              {run.status!=='refine'&&(interruption?<p className="hint">{interruption.checks}</p>
                :several&&!run.revalidation.cases?.length?<p className="hint">No unseen starts were tried. The steps have to work here first.</p>:<Starts passed={run.revalidation.passed} total={run.revalidation.total}/>)}
            </div>
            {run.status==='refine'&&<progress max={run.progress.budget} value={several?run.steps?.filter(x=>x.state==='verified').length:run.progress.trial} aria-label={several?'Steps':policy?'Grasp attempts':'Discovery trials'}/>}
            <p role="status">{several??policy??`${run.progress.trial} / ${run.progress.budget} trials`}
              {run.progress.best!==null&&!stopped&&` · best score ${run.progress.best.toFixed(3)}`}
              {graspSource&&` · ${graspSource}`}
              {run.progress.segments!=null&&` · ${run.progress.segments} control segments`}
              {run.status!=='refine'&&!several&&` · ${run.revalidation.passed}/${run.revalidation.total} unseen starts`}</p>
            {run.error&&!recognition?.refused&&<p role="alert">{(several&&!interruption&&run.failure_code!=='held_starts_failed'&&stopText(run.steps??[],run.stop))||run.error}</p>}
            {run.steps&&<StepsList steps={run.steps} ended={run.status!=='refine'}/>}
            {recognition?.refused&&<div className="notice" data-tone="bad"><p aria-label="Request refusal">{recognition.text}</p></div>}
            {backdropSummary&&unverifiedBackdrop&&<p role="alert">Camera backdrop: {backdropSummary}</p>}
            {run.status!=='refine'&&!several&&run.revalidation.as_is!==undefined&&
              <p>{run.revalidation.as_is} passed {manipulating?'frozen':'as-is'} · {run.revalidation.replanned} passed with replanning</p>}
            {(run.kind==='semantic-lift'||several)&&run.revalidation.cases?.some(c=>!c.success)&&
              <ul aria-label="Unseen-start failures" className="discover-failures">{run.revalidation.cases.filter(c=>!c.success).map(c=>
                <li key={c.pose_seed}>Seed {c.pose_seed}: {c.reason??c.failure_code?.replaceAll('_',' ')??'not verified'}</li>)}
                {several&&!interruption&&run.revalidation.cases.length<run.revalidation.total&&<li>{run.revalidation.total-run.revalidation.cases.length} not tried, because an unsafe or unproven move ends the check.</li>}</ul>}
            {pauseError&&<p role="alert">{pauseError}</p>}
            {run.evidence&&<section aria-label="Manipulation evidence">
              <h3>{run.evidence.partial?'Partial physics evidence · before camera stop':'Physics evidence'}</h3>
              <Facts className="discover-evidence" rows={evidenceRows(run.evidence,goals)}/>
            </section>}
            {ownRoom&&run.kind==='manipulation'&&run.frames.length>0&&<p className="hint">The scan is a still picture, so the scanned front of the door stays in place behind the door that opens.</p>}
            {recognition&&!recognition.refused&&<p className="hint" aria-label="Camera recognition">{recognition.text}</p>}
            {backdropSummary&&!unverifiedBackdrop&&<p className="hint">Camera backdrop: {backdropSummary}</p>}
            {hostedChore&&replayOrigin===false
              ?<p className="hint">Site storage is unavailable. Keep this tab open to view your run.</p>
              :hostedChore&&replayOrigin
              ?<a className="hint" href={replayOrigin+'/?chore='+run.id} target="_blank" rel="noopener noreferrer">Link to this run</a>
              :<a className="hint" href={discoveryUrl(room,run.id)}>Link to this run</a>}
          </section>}
          {hostedChore?<form id="discovery-form" className="section" onSubmit={discover}>
            {!id&&!submitting&&choreReady&&plan&&<div className="discover-plan">
              <h2>The plan</h2><StepsList steps={plan.steps} plan/>
            </div>}
            <div className="discover-chore-key">
              <h3>On the tabletop</h3>
              <ul>
                <li><i className="chore-mug"/>Blue cylinder · mug</li>
                <li><i className="chore-sponge"/>Yellow block · sponge</li>
                <li><i className="chore-sink"/>Grey block · sink</li>
                <li><i className="chore-table"/>Brown platform · table</li>
              </ul>
              <p className="hint">The simulated G1 uses a supported gripper at one work surface.</p>
            </div>
            {recent.length>0&&<Fold title="Your recent runs" value={String(recent.length)}>
              <ul className="discover-recent">{recent.map(r=><li key={r.id}>
                <a href={discoveryUrl(choreLaunch.room,r.id)}>{new Date(r.at).toLocaleString()}</a>
                <span className="badge" data-tone={r.status==='passed'?'ok':'bad'}>{recentVerdict(r)}</span>
              </li>)}</ul>
            </Fold>}
          </form>:<>
          <form id="discovery-form" className="section" onSubmit={discover}>
            {(run||live)&&<h2>{live?'What it was asked':'Teach something else'}</h2>}
            <div className="seg" role="group" aria-label="Discovery room">{rooms.map(name=><button key={name} type="button" aria-pressed={name===room}
              disabled={sceneControlsLocked} onClick={()=>switchRoom(name)}>{titles[name]}</button>)}</div>
            {room==='sequence-demo'&&<p className="hint">G1 tabletop simulation. The blue cylinder represents the mug. The grey block marks the sink and the brown platform is the table.</p>}
            <div className="discover-own"><h3>Your rooms</h3>{mine.length>0&&<ul className="chips" aria-label="Your rooms">{mine.slice(0,6).map(r=><li key={r.id}><button type="button" aria-pressed={r.id===room}
              disabled={sceneControlsLocked} onClick={()=>switchRoom(r.id as Room)}>{r.name}</button></li>)}</ul>}<a className="hint" href="/?view=builder">{mine.length?'Measure another room':'Measure and add your own room'}</a></div>
            {ownRoom&&own&&!live&&(!own.current?<Notice tone="warn">This run used version {own.room.revision}. The room has changed since. <a href={discoveryUrl(room)}>Use the newest version</a></Notice>
              :own.check.ready?<Notice tone="ok">Version {own.room.revision} is measured, checked and ready.</Notice>
              :<RoomProblems problems={own.check.problems} id={room}/>)}
            {ownRoom&&own?.check.warnings.length?<Fold title="Good to know about this room" value={String(own.check.warnings.length)}><ul className="room-problems">{own.check.warnings.map(w=><li key={w}>{w}</li>)}</ul></Fold>:null}
            <div className="field">
              <label htmlFor="discovery-task">What should the robot do?</label>
              <textarea id="discovery-task" aria-describedby="discovery-task-help" rows={2} maxLength={500} disabled={live}
                placeholder={room==='kitchen'?'Pick up the cup':allExamples[0]} value={task} onChange={e=>editTask(e.currentTarget.value)}/>
            </div>
            {stepsTask&&!run&&!live&&<div className="discover-plan">
              {plan?.steps.length?<><h3>The plan</h3><StepsList steps={plan.steps} plan/></>:plan?.message&&<Notice tone="warn" role="status">{plan.message}</Notice>}
              <p id="discovery-task-help" className="hint">{plan?.steps.length?'The simulated G1 checks every object and destination before moving. SO-101 and Go2 cannot run this sequence.':'Join the steps with “then”.'}</p>
            </div>}
            {!live&&room==='kitchen'&&stepsTask&&/\bsink\b/i.test(task)&&/\btable\b/i.test(task)&&
              <p className="hint">The kitchen counter lacks these destinations. <a href={discoveryUrl('sequence-demo')+'&task='+encodeURIComponent(task)}>Open this request in Chore</a></p>}
            {!live&&starters.length>0&&<fieldset disabled={sceneControlsLocked}>
              <legend>Start with a standard object</legend>
              <ul className="chips" aria-label="Suggested tasks">{starters.map(item=><li key={item.task}>
                <button type="button" aria-pressed={starter&&task===item.task} onClick={()=>loadStarter(item)}>{item.task}</button>
              </li>)}</ul>
              <p className="hint">Each example sets up three objects. Preview the counter before the robot moves.</p>
            </fieldset>}
            {!live&&!starters.length&&lead.length>0&&<ul className="chips" aria-label="Suggested tasks">{lead.map(example)}</ul>}
            {ownRoom&&stepExamples.length>0&&!live&&<p className="hint">For this sequence, use the blue cylinder as the mug and the yellow block as the sponge. The sink and table are fixed destinations.</p>}
            {languageTask&&!stepsTask&&<p id="discovery-task-help" className="hint">{placementTask?'Name one object and a direction: left, right, forward or back.':'Describe one object to lift.'} Exclusions, negation, alternatives, lists and extra actions are not supported.</p>}
            {!languageTask&&!stepsTask&&<p id="discovery-task-help" className="hint">{room==='kitchen'&&!task.trim()?'Lift one object, open the cupboard, or push the blocks on the board.'
              :manipulationTask?'Describe one object to lift from the kitchen counter. The camera can stop if the target is missing or ambiguous. Cupboard targets are minimum angles.'
              :help?`Objects you can name: ${help.objects}.`:offline?'Start the simulator to see what the robot can do here.':own&&!own.check.ready?'Suggestions appear when the room is ready.':'Loading the room…'}</p>}
            {languageTask&&!stepsTask&&controllers.length>1&&<fieldset disabled={sceneControlsLocked}>
              <legend>How should it learn?</legend>
              <div className="seg">
                <button type="button" aria-pressed={!vision} disabled={sceneControlsLocked||placementTask} onClick={()=>{setController('search');editTask(task);}}>Trial search</button>
                <button type="button" aria-pressed={vision} disabled={sceneControlsLocked} onClick={()=>{setController('vision');editTask(task);}}>Vision policy</button>
              </div>
              <p className="hint">{vision?'Chooses a grasp from the robot’s camera, without trial runs.':'Tries many motions in simulation and keeps the best one.'}{placementTask&&' Moving an object needs the vision policy.'}</p>
            </fieldset>}
            {room==='kitchen'&&(catalogue.length>0||languageTask)&&<fieldset className="discover-custom" disabled={sceneControlsLocked}>
              <legend>What is on the counter?</legend>
              {catalogue.length>0&&<label className="check"><input type="checkbox" checked={custom}
                disabled={sceneControlsLocked} onChange={e=>{setCustom(e.currentTarget.checked);changeScene();}}/>Choose the objects myself</label>}
              {customEnabled&&<div className="discover-props">
                {props.map((prop,i)=><div key={i} className="discover-prop">
                  <ReuiSelect id={'discovery-prop-'+i} aria-label={'Prop '+(i+1)} value={prop} disabled={sceneControlsLocked}
                    onChange={e=>{const value=e.currentTarget.value;setProps(old=>old.map((p,j)=>j===i?value:p));changeScene();}}>
                    <option value="">Choose…</option>
                    {catalogue.map(name=><option key={name} value={name} disabled={props.some((p,j)=>i!==j&&p===name)}>{propLabels[name]?propLabels[name]+' (local)':name}</option>)}
                  </ReuiSelect>
                  {props.length>1&&<button type="button" className="icon plain" disabled={sceneControlsLocked} aria-label={'Remove prop '+(i+1)}
                    onClick={()=>{setProps(old=>old.filter((_,j)=>j!==i));changeScene();}}><X size={16} aria-hidden="true"/></button>}
                </div>)}
                <button type="button" disabled={sceneControlsLocked||props.length>=Math.min(maxProps,catalogue.length)}
                  onClick={()=>{setProps(old=>[...old,'']);changeScene();}}><Plus size={16} aria-hidden="true"/>Add prop</button>
              </div>}
              {customEnabled&&props.some(p=>!p)&&<button type="button" className="link" disabled={sceneControlsLocked} onClick={fillProps}>Fill in the rest for me</button>}
              {(languageTask||customEnabled)&&<div className="pair">
                {languageLayouts.length>0&&<div className="field"><label htmlFor="discovery-layout">Object layout</label>
                  <ReuiSelect id="discovery-layout" aria-label="Object layout" value={languageLayout} disabled={sceneControlsLocked} onChange={e=>{setLanguageLayout(e.currentTarget.value);changeScene();}}>
                    {languageLayouts.map(name=><option key={name} value={name}>{name}</option>)}
                  </ReuiSelect></div>}
                {customEnabled&&<div className="field"><label htmlFor="discovery-seed" title="The same seed always gives the same arrangement">Scene seed</label>
                  <input id="discovery-seed" type="number" min={0} max={2**32-1} step={1} required value={seed}
                    disabled={sceneControlsLocked} onChange={e=>{setSeed(e.currentTarget.value);changeScene();}}/></div>}
                {languageTask&&(vision||stepsTask)&&!customEnabled&&stations.length>1&&<div className="field"><label htmlFor="discovery-station">Station</label>
                  <ReuiSelect id="discovery-station" aria-label="Station" value={station} disabled={sceneControlsLocked}
                    onChange={e=>{setStation(e.currentTarget.value);editTask(task);}}>
                    {stations.map(name=><option key={name} value={name}>{name}</option>)}
                  </ReuiSelect></div>}
              </div>}
            </fieldset>}
          </form>
          <div>
            {!live&&allExamples.length>0&&<Fold title="All example tasks" value={String(allExamples.length)}><ul className="chips">{allExamples.map(example)}</ul></Fold>}
            {ownRoom&&!live&&refused.length>0&&<Fold title="Unavailable single actions" value={String(refused.length)}><ul className="room-problems">{refused.map(r=><li key={r.reason}>{r.reason}</li>)}</ul></Fold>}
            {!allExamples.length&&!offline&&layout&&<p className="hint">No verified examples for this room yet.</p>}
            {recent.length>0&&<Fold title="Your recent runs" value={String(recent.length)}><ul className="discover-recent">{recent.map(r=><li key={r.id}><a href={discoveryUrl(r.room,r.id)}>{r.task}</a>
              <span className="badge" data-tone={r.status==='passed'?undefined:'bad'}>{recentVerdict(r)}</span></li>)}</ul></Fold>}
            {help&&room!=='sequence-demo'&&<Fold title="Task wording and limits">
              {!manipulationTask&&<>
                <p className="hint">Push tasks use exact places on the board: {help.bounds}. Edges, obstacles and robot reach limit valid targets.</p>
                <ul className="discover-patterns">{help.patterns.map(pattern=><li key={pattern}>{pattern}</li>)}</ul>
                <p className="hint">Replace A, B and C with object names, x and y with coordinates, and d with a distance in meters.
                  Choose one direction or axis where shown. Join complete goals with “and”.</p></>}
              {room==='kitchen'&&<p className="hint">For cupboard and lift goals, try “Open the cupboard to 55 degrees” or
                “Pick up unfamiliar object 314”. Include “inside” with a cupboard-opening goal to lift from the shelf.</p>}
              <p className="hint">Up to {run?.progress.budget??96} trials, with 12 control segments for pushing and 18 for
                cupboard and lift tasks. New tasks may not converge; the verified examples are a starting point.</p>
            </Fold>}
          </div>
          </>}
        </div>
        <div className="panel-foot" onClickCapture={hostedChore?guardAction:undefined}>
          {hostedChore&&id&&error?<div className="row">
            <button className="primary grow" type="button" onClick={()=>{setError('');setReadRetry(n=>n+1);}}>Retry loading run</button>
            <a href={choreHref} className="btn">Open Chore</a>
          </div>:openingChore?null:live?<div className="row">
              {!hostedChore&&<button type="button" className="grow" disabled={!run||changingPause||run.progress.stage==='finalizing'} onClick={()=>void togglePause()}>
                {run?.paused?<Play size={16} aria-hidden="true"/>:<Pause size={16} aria-hidden="true"/>}{(run?.paused?'Resume':'Pause')+(several?run?.progress.stage==='revalidate'?' checks':'':' search')}</button>}
              <button type="button" data-cancel="" disabled={!run||canceling||run.progress.stage==='finalizing'} onClick={()=>void cancel()}><Square size={14} aria-hidden="true"/>{canceling?'Stopping…':run?.progress.stage==='finalizing'?'Saving run…':'Stop run'}</button>
            </div>
            :hostedChore?run?<a className="btn" href={choreHref}>Set up another run</a>
            :choreError?<button type="button" className="primary" onClick={()=>{setSetupError('');setLayout(undefined);setRetry(n=>n+1);}}>Retry setup</button>:<>
              {!choreReady&&<p className="hint" role="status">{layout?'Reading the steps…':'Loading the tabletop…'}</p>}
              <button type="submit" form="discovery-form" className="primary" disabled={!choreReady}>
                {error?'Try starting again':'Discover'}
              </button>
            </>:<>{blocker&&<p className="hint" id="discover-blocker">{blocker}</p>}
              {customEnabled&&!blocker&&<p className="hint">Ready: {setup}</p>}
              <div className="row">
                {customEnabled&&<button type="button" className={'grow'+(readyPreview?'':' primary')} disabled={sceneControlsLocked||!configuration} onClick={()=>void capturePreview()}>
                  {previewing?'Capturing preview…':'Preview robot’s view'}</button>}
                <button type="submit" form="discovery-form" className={'grow'+(customEnabled&&!readyPreview?'':' primary')} aria-describedby={blocker?'discover-blocker':undefined}
                  disabled={sceneControlsLocked||!task.trim()||stepsTask&&!run&&!plan?.steps.length||ownRoom&&(!own?.check.ready||!own.current)||customEnabled&&(!readyPreview||!languageTask)}>Discover</button>
              </div></>}
        </div>
      </section>
      <section className="discover-stage" aria-label={roomName+' discovery replay'}>
        <div className={positionsOnly?"stage positions-only":"stage"}>
          {!drawScene&&<section aria-label="First-person preview" className="discover-preview">
            <div className="between"><h2>First-person preview · before motion</h2><span className="tape">Simulation</span></div>
            <p>Scene props: {(run?.props??configuration?.props??props.filter(Boolean)).map(name=>propLabels[name]??name).join(', ')||'None selected'}
              {configuration&&` · ${configuration.layout} · seed ${configuration.seed}`}</p>
            {readyPreview?<>{readyPreview.camera_backdrop&&!readyPreview.camera_backdrop.registered_kitchen&&
              <p role="alert">Camera backdrop: {cameraBackdropSummary(readyPreview)}. This preview is not from the registered kitchen.</p>}
            <div className="discover-preview-images">
              <figure><img src={readyPreview.rgb} alt="Initial head camera RGB"/><figcaption>What the robot sees</figcaption></figure>
              <figure><img src={readyPreview.depth} alt="Initial head camera depth"/><figcaption>How far away things are</figcaption>
                <div className="discover-depth-legend" aria-label="Depth scale in millimeters">
                  {readyPreview.depth_range_mm[0]} mm or nearer
                  <span style={{backgroundImage:`linear-gradient(to right,${readyPreview.depth_colors.map(c=>`rgb(${c.join(',')})`).join(',')})`}}/>
                  {readyPreview.depth_range_mm[1]} mm or farther
                </div><small>Dark gray: no depth reading.</small></figure>
            </div></>:<div className="discover-preview-empty">{previewing?<><RotateCcw className="spin" size={26} aria-hidden="true"/><p>Setting out the objects and opening the robot’s camera…</p></>
              :live?<><RotateCcw className="spin" size={26} aria-hidden="true"/><p>The replay appears here when the run finishes.</p></>
              :<><Box size={30} aria-hidden="true"/><p>Choose the objects, then look through the robot’s camera before it starts.</p></>}</div>}
          </section>}
          {hostedChore&&!layout&&<div className="stage-message">
            {replayError?<p role="alert">{replayError}</p>:<>
              <Box size={32} aria-hidden="true"/>
              <p>{setupError||error?'The tabletop could not load.':reconnecting?'Waiting for the saved run…':'Loading the tabletop…'}</p>
            </>}
          </div>}
          {ownRoom&&!layout&&!offline&&<div className="stage-message"><Box size={36} aria-hidden="true"/><h2>{own?'This room is not ready yet':'Checking your room'}</h2><p>{own?'The list on the left says what to fix.':'Sizes, contact and stability are tested in simulation first.'}</p></div>}
          {drawScene&&!replayError&&<>
            <div ref={host} className="discover-canvas"/>
            <div className="stage-top">
              <span className="tape">Simulation</span>
              {positionsOnly&&<span role="status">3D view unavailable</span>}
              {run?.status==='refine'&&<span className="float"><span className="dot" data-tone={run.paused?'warn':'live'}/> {run.paused?heading:several??policy??heading}</span>}
              {targets.length>0&&<span className="float discover-target">Target: {targets.join(', ')}
                {relations.length>0&&` · ${relations.join(', ')}`}</span>}
              {counterView&&<nav aria-label="Manipulation camera" className="seg push">
                <button type="button" aria-pressed={camera==='overview'} onClick={()=>playback({type:'camera',view:'overview'})}>G1 view</button>
                <button type="button" aria-pressed={camera==='close-up'} onClick={()=>playback({type:'camera',view:'close-up'})}>Gripper close-up</button>
              </nav>}
            </div>
            {positionsOnly?<RecordedPositions frame={frames[index]}/>:<div className="stage-bottom">
              {ownRoom&&layout&&<button type="button" aria-pressed={solid} onClick={()=>setSolid(on=>!on)}>Show what is solid</button>}
              {sceneError?<div className="float"><p role="status">{sceneError}</p></div>:
                room==='kitchen'&&<small className="float"><Hand size={14} aria-hidden="true"/> Drag to look around. {counterView?'The manipulation counter uses estimated kitchen registration.':
                  'The orange push board uses estimated kitchen registration.'}</small>}
            </div>}
          </>}
        </div>
        {trace&&<CameraFeed trace={trace} time={time} onScrub={value=>playback({type:'scrub',time:value})}/>}
        {showReplay&&<div className="player discover-replay">
          {canReplay(run,attempt)&&<>
            {inReplay&&<button type="button" onClick={replay} disabled={playing}>
              <RotateCcw size={16} aria-hidden="true"/>Replay</button>}
            <button ref={replayControl} type="button" className={inReplay?'':'primary'}
              onClick={inReplay?()=>playback(playing?{type:'pause'}:{type:'resume',end}):replay}>
              <ReplayIcon size={16} aria-hidden="true"/>{playing?'Pause':inReplay?'Resume':'Replay'}</button>
          </>}
          {hostedChore&&frames.length===1?<span>One pose recorded at {end.toFixed(1)} s</span>:<>
            <input aria-label="Scrub replay" type="range" min={start} max={end} step="any" value={playhead}
              aria-description="Playback position in seconds"
              onChange={e=>playback({type:'scrub',time:e.currentTarget.valueAsNumber})}/>
            <output aria-live="off">{playhead.toFixed(1)} / {end.toFixed(1)} s</output>
          </>}
          {!hostedChore&&!!run?.wrist_attempts?.length&&<div className="discover-track"><ReuiSelect id="discovery-track" aria-label="Replay track" value={attempt}
            onChange={e=>{setAttempt(Number(e.currentTarget.value));playback({type:'reset'});}}>
            <option value={-1}>Nominal result</option>
            {run.wrist_attempts.map((_,i)=><option key={i} value={i}>Wrist attempt {i+1}</option>)}
          </ReuiSelect></div>}
        </div>}
      </section>
    </div>
  </Shell>;
}

/** Read only the selected frame, including on interrupted runs. */
function RecordedPositions({frame}:{frame:DiscoveryFrame}){
  return <table className="discover-positions">
    <caption>Recorded object positions (m)</caption>
    <thead><tr><th scope="col">Object</th>{['X','Y','Z'].map(axis=><th key={axis} scope="col">{axis}</th>)}</tr></thead>
    <tbody>{frame.objects.length?frame.objects.map(({name,pos},i)=><tr key={i}>
      <th scope="row">{typeof name==='string'&&name||'Unnamed'}</th>
      {Array.isArray(pos)&&pos.length===3&&pos.every(Number.isFinite)
        ?pos.map((value,j)=><td key={j}>{value.toFixed(3)}</td>)
        :<td colSpan={3}>Unavailable</td>}
    </tr>):<tr><td colSpan={4}>No positions in this frame.</td></tr>}</tbody>
  </table>;
}

/** One mark for each unseen start, so 2 of 3 never reads like a pass. */
function Starts({passed,total}:{passed:number;total:number}){
  if(!total)return <p className="hint">No unseen starts were checked.</p>;
  return <div className="starts" role="img" aria-label={`${passed} of ${total} unseen starts passed`}>
    {total<=12&&Array.from({length:total},(_,i)=><i key={i} data-pass={i<passed||undefined}/>)}<span>{passed} of {total} unseen starts passed</span></div>;
}
