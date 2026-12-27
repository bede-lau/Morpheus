import {HOSTED} from './hosted';
import {BrowserRun,pairing} from './web-arm/session';
import {ReuiSelect} from './reui-dropdown';
import {useEffect, useRef, useState} from 'react';
import {unzlibSync} from 'fflate';
import {Download, Play, RotateCcw, Square, Upload, X} from 'lucide-react';
import {Shell} from './ui/shell';
import {Offline} from './ui/kit';
import {armScene, rest} from './so101-scene';
import './training.css';
import './so101-training.css';

const example='Pick up the cube and place it in the bowl.';
const url='/?view=train&robot=so101';
const phases=['Reach','Close','Lift','Carry','Release','Settle'];
type Trial={seed:number;placed:boolean;lifted:boolean;height:number;error:number;bowl:number[];settledMs:number};
type Clip=Trial & {frames:number[][];update:number;camera?:{failure:string|null;snapshots?:string[];readings:{pickupPixels:number;rimPixels:number}[]}};
type Setup={device:string;sensor:string;gpu?:string;environment?:string};
type Choices={cuda:boolean;modal:boolean;image:string;gpus:string[];workers:string[]};
const local:Choices={cuda:false,modal:false,image:'default',gpus:[],workers:[]};
function hardware(setup:Setup){
  return setup.device==='hosted'?'Hosted CPU':setup.device==='browser'?'Browser CPU':setup.device==='cpu'?'Local CPU':setup.device==='cuda'?'Local CUDA':
    (setup.device==='modal'||setup.device==='modal-cloud'||setup.device==='modal-token')?'Modal · '+setup.gpu:setup.device.replace('worker:','');
}
type Point={update:number;episodes:number;placed:number;lifted:number;trials:number;reward:number|null;solverLimitedWorlds?:number};
export type Job={
  id:string;request:string;robot:string;active:boolean;status:string;qualified:boolean;archived?:boolean;
  liveId:string|null;frame:(Trial & {state:number[]})|null;results:Trial[];
  logs:{message:string}[];version:string;
  arm:{policyAvailable?:boolean;setup?:Setup;hardware?:string;workerSeconds?:number;imported?:boolean;history:Point[];updates:number;batch:number;initial?:Clip;preview?:Clip;trial?:Clip;best?:number};
};
const titles:Record<string,string>={checking:'Preparing the arm',training:'Training in MuJoCo',testing:'Testing new starts',
  ready:'Training complete',starting:'Starting trial',running:'Live trial',passed:'Cube placed',failed:'Trial failed',
  cancelled:'Cancelled',cancelling:'Cancelling',refine:'Revise your task',interrupted:'Run interrupted'};

// Only loopback addresses are accepted. Remove the capability from history immediately.
const pair=HOSTED?pairing(location.hash):undefined;
// The optional Connect viewer serves the UI on the helper's own loopback origin.
// Its API only runs paired jobs. Do not mistake that server for Railway.
const hostedCPU=HOSTED&&(!pair||new URL(pair.endpoint).origin!==location.origin);
const modalQuery=new URLSearchParams(location.search);
const modalCallback=HOSTED&&modalQuery.get('compute')==='modal-cloud';
if(modalCallback)history.replaceState(null,'',url);
type CloudSession={enabled:boolean;connection?:string;workspace?:string;gpus?:string[];url?:string};
async function modalSession(body?:object):Promise<CloudSession>{
  const response=await fetch('/api/training/so101/modal',{cache:'no-store',redirect:'error',...(body?{
    method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)
  }:{})});
  const data=await response.json();
  if(!response.ok)throw Error(data.error||'Modal connection failed.');
  return data;
}
const cameraDevice=hostedCPU?'hosted':'cpu';
if(pair)history.replaceState(null,'',location.pathname+location.search);
function transport(path:string,options:RequestInit={},hosted=false){
  if(!HOSTED||hosted)return fetch('/api/training/so101'+path,{...options,redirect:'error'});
  if(!pair)throw Error('Start Morpheus Connect to use this device.');
  const headers=new Headers(options.headers);
  headers.set('Authorization','Bearer '+pair.token);
  return fetch(pair.endpoint+path,{...options,headers,redirect:'error',credentials:'omit',referrerPolicy:'no-referrer',signal:AbortSignal.timeout(12000)});
}
const serviceDown='SO-101 run unavailable. Check the local training service.';
async function request(id:string,body?:object,token?:string|null,hosted=false):Promise<Job>{
  const res=await transport(id?'/'+id:'',{
    method:body?'POST':'GET',cache:'no-store',body:body?JSON.stringify(body):undefined,
    headers:{'Content-Type':'application/json',...(token?{'X-Morpheus-Run':token}:{})}
  },hosted);
  const data=await res.json().catch(()=>null);
  if(!res.ok||data?.robot!=='so101'||!data.arm)throw new Error(data?.error??(hosted?'Hosted trainer unavailable. Try Browser CPU.':serviceDown));
  return data;
}

function SensorPreview({sample,phase}:{sample:string;phase:number}){
  const ref=useRef<HTMLCanvasElement>(null);
  useEffect(()=>{
    const ctx=ref.current?.getContext('2d');
    if(!ctx)return;
    const image=ctx.createImageData(130,92);
    ctx.clearRect(0,0,130,92);
    try{
      const input=Uint8Array.from(atob(sample),ch=>ch.charCodeAt(0));
      const pixels=unzlibSync(input,{out:new Uint8Array(130*92)});
      pixels.forEach((p,i)=>{
        const rgb=p===254?[255,130,46]:p===255?[74,159,255]:p?[p*.78,p*1.24,p*1.14]:[12,26,24];
        image.data.set([...rgb,255],4*i);
      });
      ctx.putImageData(image,0,0);
    }catch{return;}
  },[sample]);
  return <figure className="arm-depth"><canvas width="130" height="92" ref={ref} aria-label="Measured range and color markers"/>
    <figcaption>RGB-D · {['Reach','Grip','Carry'][phase]}</figcaption></figure>;
}

function Scores({points,total}:{points:Point[];total:number}){
  return <div className="arm-scores">
    <div className="between"><strong>Practice placements</strong><span>{points.at(-1)?.placed} / {points.at(-1)?.trials}</span></div>
    <svg viewBox="0 0 320 78" role="img" aria-label="Placements across PPO updates on eight fixed starts">
      {[6,38,70].map(y=><path key={y} d={'M5 '+y+'H315'} stroke="#dfe1e3"/>)}
      <polyline fill="none" stroke="var(--tape)" strokeWidth={2.5} strokeLinejoin="round"
        points={points.map(p=>[5+p.update/total*310,70-p.placed/p.trials*64].join(',')).join(' ')}/>
      {points.map(p=><circle key={p.update} cx={5+p.update/total*310} cy={70-p.placed/p.trials*64} r={2.3} fill="var(--tape)">
        <title>Update {p.update} · {p.placed}/{p.trials} placed</title></circle>)}
    </svg>
    <div className="hint between"><span>Before training</span><span>Update {total}</span></div>
  </div>;
}

export default function ArmTraining(){
  const [task,setTask]=useState(new URLSearchParams(location.search).get('task')||example);
  const [choices,setChoices]=useState<Choices>(local);
  const [device,setDevice]=useState<string>(pair?.device??(HOSTED?(new URLSearchParams(location.search).get('compute')==='hosted'?'hosted':'browser'):'cpu'));
  const [paired,setPaired]=useState(false);
  const [account,setAccount]=useState<CloudSession>({enabled:false});
  const [environment,setEnvironment]=useState('main');
  const allowToken=hostedCPU&&location.origin==='https://morpheus-swart.vercel.app';
  const tokenMode=device==='modal-token';
  const cloud=device==='modal-cloud'||tokenMode;
  const tokenId=useRef<HTMLInputElement>(null),tokenSecret=useRef<HTMLInputElement>(null);
  const [hasToken,setHasToken]=useState(false);
  function tokenChanged(){
    setHasToken(!!tokenId.current?.value.trim()&&!!tokenSecret.current?.value.trim());
    setConsent(false);
  }
  const needsConnect=HOSTED&&!cloud&&device!=='hosted'&&device!=='browser'&&(!paired||(device==='modal'&&!choices.modal)||(device==='cuda'&&!choices.cuda));
  const commandLine=(navigator.platform.startsWith('Win')?'py':'python3')+' morpheus-connect.py --'+device+
    (/^http:\/\/(localhost|127\.0\.0\.1):\d+$/.test(location.origin)||location.origin==='https://morpheus-production-0cbad816.up.railway.app'?' --origin '+location.origin:'');
  const [gpu,setGpu]=useState('L4');
  const [sensor,setSensor]=useState('state');
  const [initial,setInitial]=useState<{name:string;policy:unknown}>();
  const [consent,setConsent]=useState(false);
  const remote=cloud||device==='modal'||device.startsWith('worker:');
  const setup={device,sensor,...(cloud?{gpu,environment,connection:tokenMode?undefined:account.connection}:device==='modal'?{gpu}:{}),...(remote?{consent}:{})};
  useEffect(()=>{
    if(HOSTED&&!pair)return;
    transport('/compute',{cache:'no-store'}).then(async res=>{
      if(res.ok){setChoices(await res.json());setPaired(true);}
      else throw new Error();
    }).catch(()=>setError(HOSTED?'Connection failed. Allow local network access or restart the helper with --local-viewer.':'Local worker unavailable. Run python3 scripts/train.py from the repository.'));
  },[]);
  async function importPolicy(file:File){
    setBusy(true);setError('');setInitial(undefined);setConsent(false);
    try{
      if(file.size>256*1024)throw new Error();
      const policy=JSON.parse(await file.text());
      if(policy?.format!=='morpheus.so101.ppo.v1'||!['state','camera'].includes(policy.sensor)||!policy.weights)throw new Error();
      if(device==='browser'&&policy.sensor==='camera')setDevice(cameraDevice);
      setSensor(policy.sensor);setInitial({name:file.name,policy});
    }catch{setError('Choose a compatible SO-101 PPO JSON policy under 256 KB.');}
    finally{setBusy(false);}
  }
  const [job,setJob]=useState<Job|null>(null);
  const [browser]=useState(()=>new BrowserRun(setJob));
  useEffect(()=>()=>browser.dispose(),[browser]);
  const [busy,setBusy]=useState(false);
  const [error,setError]=useState('');
  useEffect(()=>{
    if(!hostedCPU||location.origin!=='https://morpheus-swart.vercel.app')return;
    const code=modalQuery.get('code');
    const finish=modalCallback&&code?{action:'complete',code,state:modalQuery.get('state')}:undefined;
    if(modalCallback)setBusy(true);
    modalSession(finish).then(session=>{
      setAccount(session);
      if(modalCallback&&session.enabled)setDevice('modal-cloud');
      if(modalCallback&&!code)setError('Sign-in cancelled. No GPU job was started.');
    }).catch(e=>{if(modalCallback)setError(e.message);}).finally(()=>{if(modalCallback)setBusy(false);});
  },[]);
  async function connectCloud(action:'authorize'|'disconnect'){
    setBusy(true);setError('');setConsent(false);
    try{
      const result=await modalSession({action});
      if(action==='authorize'){
        if(!result.url?.startsWith('https://modal.com/api/oauth/authorize?'))throw Error('Invalid authorization URL.');
        location.assign(result.url);
      }else setAccount(result);
    }catch(e){
      setError((e as Error).message);
      if(action==='disconnect')setAccount({enabled:true});
    }finally{setBusy(false);}
  }
  const [before,setBefore]=useState(false);
  const [replay,restart]=useState(0);
  const [view,setView]=useState({label:'Tabletop preview',stage:'',height:0});
  const host=useRef<HTMLDivElement>(null);
  const scene=useRef<ReturnType<typeof armScene>|null>(null);
  const latest=useRef<Clip|undefined>(undefined);
  const status=job?.status??'idle',active=!!job?.active;
  const live=status==='running'||status==='starting';
  const arm=job?.arm, point=arm?.history.at(-1);
  const id=job?.id;
  const canTest=job?.qualified&&!active&&!job.archived;
  const score=job?.results.filter(r=>r.placed).length??0;
  // Run actions stay on the original device even if the retraining selector changes.
  const hostedRun=arm?.setup?.device==='hosted'||arm?.setup?.device==='modal-cloud'||arm?.setup?.device==='modal-token';
  const freshTrial=!!arm?.trial&&!before&&replay===0&&!active;
  const clip=before?arm?.initial:freshTrial?arm?.trial:arm?.preview;
  const canSubmit=(!cloud||((tokenMode?allowToken&&hasToken:!!account.connection&&!!account.workspace)&&/^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$/.test(environment)))&&!needsConnect&&!busy&&!!task.trim()&&task.length<=4096&&(!remote||consent)&&(device!=='hosted'||!initial||consent);
  const runSetup=arm?.setup??setup;
  const label=hardware(runSetup);
  const [shown,setShown]=useState<Clip>();
  const phase=view.stage==='Reach'?0:['Close','Lift'].includes(view.stage)?1:2;
  const sample=shown?.camera?.snapshots?.[phase];
  const seen=shown?.camera?.readings?.[phase];
  const [elapsed,setElapsed]=useState(0);
  useEffect(()=>{
    if(!active||live)return;
    const start=Date.now();
    setElapsed(0);
    const timer=window.setInterval(()=>setElapsed(Math.floor((Date.now()-start)/1000)),1000);
    return ()=>window.clearInterval(timer);
  },[id,active,live]);
  latest.current=clip;
  useEffect(()=>{
    try{scene.current=armScene(host.current!,setError);}catch{setError('Enable WebGL 2 to see the simulation.');}
    const saved=new URLSearchParams(location.search).get('run');
    if((!HOSTED||hostedCPU)&&saved&&/^[0-9a-f]{24}$/.test(saved)){
      setBusy(true);
      request(saved,undefined,null,HOSTED).then(j=>{setJob(j);setTask(j.request);
        if(j.arm.setup){if(j.arm.setup.environment)setEnvironment(j.arm.setup.environment);setSensor(j.arm.setup.sensor);setDevice(j.arm.setup.device);setGpu(j.arm.setup.gpu??'L4');}}).catch(e=>setError(e.message)).finally(()=>setBusy(false));
    }
    return ()=>scene.current?.dispose();
  },[]);
  useEffect(()=>{
    if(!active||!id||id==='browser'||busy)return;
    let closed=false,timer=0,failures=0;
    async function poll(){
      try{
        const j=await request(id!,undefined,job?.liveId,hostedRun);
        if(!closed){failures=0;setJob(j);setError(e=>e.startsWith('Reconnecting')?'':e);}
      }catch{
        if(closed)return;
        if(HOSTED&&++failures>=6){
          if(!hostedRun)setPaired(false);
          setJob(null);
          setError(hostedRun?'Lost the hosted connection. Reload this run to reconnect.':'Connection lost. A remote job may still be running. Check your provider before restarting the helper.');
          return;
        }
        setError(hostedRun?'Reconnecting to hosted training…':'Reconnecting to the local training service…');
      }
      if(!closed)timer=window.setTimeout(poll,failures?1500:hostedRun?1100:live?30:220);
    }
    void poll();
    return ()=>{closed=true;clearTimeout(timer);};
  },[active,id,busy,live,job?.liveId,hostedRun]);

  // Play a complete measured rollout while the optimizer runs faster than real time.
  // Switch to the newest available weights only at the next rollout boundary.
  const realFrame=job?.frame;
  const showTrial=!!realFrame && !before && (live || replay===0);
  useEffect(()=>{
    if(!showTrial||!realFrame)return;
    scene.current?.apply(realFrame.state,realFrame.bowl);
    setView({label:live?'Live trial':'Trial result',stage:phases[realFrame.state[0]],height:realFrame.state[9]-.018});
  },[showTrial,realFrame,live]);
  const hasClip=!!clip;
  useEffect(()=>{
    if(showTrial||live)return;
    if(!hasClip){
      setShown(undefined);scene.current?.apply(rest,[.1,.115]);setView({label:'Tabletop preview',stage:'',height:0});return;
    }
    let current=latest.current!, start=performance.now(), previous=-1, raf=0;
    const tick=(now:number)=>{
      const i=Math.min(current.frames.length-1,Math.floor(Math.max(0,now-start)/(active?10:20)));
      if(i!==previous){
        if(previous<0)setShown(current);
        const frame=current.frames[i];previous=i;
        scene.current?.apply(frame,current.bowl);
        const stage=i===current.frames.length-1?(current.placed?'Placed':'Missed'):phases[frame[0]];
        setView({label:freshTrial?'Fresh trial':current.update?'Update '+current.update:'Starting policy',stage,height:frame[9]-.018});
      }
      if(i===current.frames.length-1){
        if(!active)return;
        if(latest.current && current.update!==latest.current.update){
          current=latest.current;start=now;previous=-1;
        }
      }
      raf=requestAnimationFrame(tick);
    };
    raf=requestAnimationFrame(tick);
    return ()=>cancelAnimationFrame(raf);
  },[id,active,before,replay,showTrial,live,hasClip,freshTrial]);

  async function send(command?:'start'|'cancel'){
    setBusy(true);setError('');setBefore(false);restart(0);
    try{
      if(command?id==='browser':device==='browser'){
        if(command==='cancel'){
          browser.dispose();
          setJob(j=>j&&({...j,status:'cancelled',active:false,qualified:false,logs:[{message:'Stopped in this tab.'}]}));
        }else if(command==='start')browser.trial();
        else browser.start(task,initial?.policy);
        history.replaceState(null,'',url);
        return;
      }
      if(!command)browser.dispose();
      let credentials;
      if(!command&&tokenMode){
        if(!allowToken||!canSubmit||!tokenId.current||!tokenSecret.current)return;
        credentials={tokenId:tokenId.current.value.trim(),tokenSecret:tokenSecret.current.value.trim()};
        tokenId.current.value=tokenSecret.current.value='';
        tokenChanged();
      }
      const j=command?await request(id!,{text:command,liveId:job?.liveId},null,hostedRun):
        await request('',{task,robot:'so101',room:'lab',setup,credentials,initial:initial?.policy},null,cloud||device==='hosted');
      if(!command)setConsent(false);
      setJob(j);history.replaceState(null,'',HOSTED&&j.arm.setup?.device!=='hosted'&&j.arm.setup?.device!=='modal-cloud'&&j.arm.setup?.device!=='modal-token'?url:url+'&run='+j.id);
    }catch(e){setError((e as Error).message);}
    finally{setBusy(false);}
  }
  async function download(){
    try{
      let file:Blob;
      if(id==='browser')file=new Blob([JSON.stringify(browser.policy)],{type:'application/json'});
      else{
        const response=await transport('/'+id+'/policy',{},hostedRun);
        if(!response.ok)throw Error('Policy unavailable.');
        file=await response.blob();
      }
      const a=document.createElement('a');a.href=URL.createObjectURL(file);
      a.download='so101-'+id+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),30000);
    }catch{setError('Could not download the policy. Check the worker connection.');}
  }
  function edit(value:string){setConsent(false);browser.dispose();setTask(value);setJob(null);setBefore(false);setError('');history.replaceState(null,'',url);}
  return <Shell section="teach" page="so101" title="Train SO-101" className="train arm-training">
    <div className="studio">
      <section className="panel train-controls" aria-label="Task and result">
        <div className="panel-body">
          {job&&<h1 className="sr-only">Train the tabletop arm</h1>}
          {!job&&<div className="panel-head"><h1>Train the tabletop arm</h1>
            <p>Teach the SO-101 to lift a cube, carry it over a bowl and let go.</p></div>}
          {error&&(error===serviceDown?<Offline onRetry={()=>{setError('');}}/>:<p role="alert">{error}</p>)}
          {job&&<section className="progress section">
            <h2 role="status"><span className="dot" data-tone={active?'live':['ready','passed'].includes(status)?'ok':status==='failed'?'bad':'warn'}/>{titles[status]??status}</h2>
            <p className="hint">{label} · {runSetup.sensor==='camera'?'RGB-D':'Simulator state'}{arm?.imported?' · Imported weights':''}</p>
            {point&&arm&&<>
              <p>{point.episodes.toLocaleString()} / {(arm.batch*arm.updates).toLocaleString()} episodes · Update {point.update} / {arm.updates}</p>
              <progress max={arm.updates} value={point.update} aria-label="Training progress"/>
              {job.results.length>0&&<p className="arm-verdict"><strong>{score} / {job.results.length} held-out placements</strong><br/><small>Selected update {arm.best} · Eight practice starts guided selection.</small></p>}
              {!active&&arm.policyAvailable&&arm.best!==undefined&&<button type="button" className="arm-download" onClick={()=>void download()}>
                <Download size={15}/>Download PPO weights</button>}
              {point.solverLimitedWorlds!==undefined&&point.update>0&&<p className="hint">Solver iteration limit reached in {point.solverLimitedWorlds} of {arm.batch} worlds in the last batch. Placements are checked locally.</p>}
              <Scores points={arm.history} total={arm.updates}/>
              <p className="hint">{point.lifted} / {point.trials} lifted · Mean training reward {point.reward?.toFixed(2)??'—'}</p>
            </>}
            {status!=='ready'&&(!point||!active||live)&&<p>{job.logs.at(-1)?.message}</p>}
            {job.archived&&<p className="hint">Saved run. Retrain to try a new start.</p>}
          </section>}
          <form id="arm-form" className="section" onSubmit={e=>{e.preventDefault();if(!active&&canSubmit)void send();}}>
            <div className="field"><div className="between"><label htmlFor="robot">Robot</label><a className="hint" href="/?view=robots&model=so101">See it in 3D</a></div>
              <ReuiSelect id="robot" disabled={active||busy} value="so101" onChange={e=>location.assign('/?view=train&robot='+e.target.value)}>
                <option value="so101">SO-101 · Tabletop</option><option value="stretch">Stretch</option>
                <option value="go2">Unitree Go2</option><option value="g1">Unitree G1</option>
              </ReuiSelect></div>
            <div className="field"><label htmlFor="task">What should it do?</label>
              <textarea id="task" rows={2} disabled={busy||active} value={task} onChange={e=>edit(e.target.value)}/>
              <small>One cube and one bowl are supported.</small></div>
            {status==='refine'&&<button type="button" onClick={()=>edit(example)}>Use suggested task</button>}
            {!active&&<>
              <div className="arm-setup">
                <div className="field"><label htmlFor="device">Compute</label>
                  <ReuiSelect id="device" disabled={busy} value={device} onChange={e=>{setDevice(e.target.value);setConsent(false);setHasToken(false);setError('');
                    if(e.target.value==='browser'){setSensor('state');if(sensor==='camera')setInitial(undefined);}}}>
                    {HOSTED&&<option value="browser">Browser CPU</option>}
                    {hostedCPU&&<option value="hosted">Hosted CPU</option>}
                    <option value="cpu">{HOSTED?'Native CPU':'Local CPU · Free'}</option>
                    <option value="cuda" disabled={!HOSTED&&!choices.cuda}>Local NVIDIA GPU</option>
                    {allowToken&&<option value="modal-token">Modal GPU · API token</option>}
                    {account.enabled&&<option value="modal-cloud">Modal GPU · Sign in</option>}
                    <option value="modal" disabled={!HOSTED&&!choices.modal}>{allowToken||account.enabled?'Modal via helper':'Modal cloud'}</option>
                    {choices.workers.map(name=><option key={name} value={'worker:'+name}>{name}</option>)}
                  </ReuiSelect>
                </div>
                <div className="field"><label htmlFor="sensor">Observation</label>
                  <ReuiSelect id="sensor" disabled={busy||!!initial} value={sensor} onChange={e=>{setSensor(e.target.value);if(device==='browser'&&e.target.value==='camera')setDevice(cameraDevice);setConsent(false);}}>
                    <option value="state">Simulator state</option><option value="camera">RGB-D camera</option>
                  </ReuiSelect>
                </div>
              </div>
              {device==='browser'&&<p className="hint">Free · Runs in this tab with MuJoCo WebAssembly. Keep the tab open and save your weights before leaving. RGB-D is available on {hostedCPU?'Hosted CPU':'Native CPU'}.</p>}
              {device==='hosted'&&<p className="hint">Train on Morpheus without a local setup. Reopen this run in the same browser for up to an hour. Download the policy to keep it.</p>}
              {device==='hosted'&&initial&&<label className="arm-consent">
                <input type="checkbox" checked={consent} disabled={busy} onChange={e=>setConsent(e.target.checked)}/>
                Send the imported weights to Morpheus for this run.
              </label>}
              {tokenMode&&allowToken&&<section className="connect-guide">
                <h3>Use your Modal credits</h3>
                <p>Create a dedicated <a href="https://modal.com/settings/tokens" target="_blank" rel="noreferrer">Modal API token</a>. It can grant broad workspace access. Morpheus sends it to its server for this run only. Revoke it in Modal after training.</p>
                <label htmlFor="token-id">Token ID</label>
                <input type="password" autoComplete="off" id="token-id" ref={tokenId} maxLength={128} onInput={tokenChanged}/>
                <label htmlFor="token-secret">Token secret</label>
                <input type="password" autoComplete="new-password" id="token-secret" ref={tokenSecret} maxLength={128} onInput={tokenChanged}/>
                <label htmlFor="token-env">Modal environment</label>
                <input id="token-env" value={environment} maxLength={64} onChange={e=>{setEnvironment(e.target.value);setConsent(false);}}/>
              </section>}
              {device==='modal-cloud'&&<section className="connect-guide">
                {account.workspace?<><h3>Modal · {account.workspace}</h3>
                  <label htmlFor="modal-env">Authorized environment</label>
                  <input id="modal-env" value={environment} maxLength={64} onChange={event=>{setEnvironment(event.target.value);setConsent(false);}}/>
                  <button type="button" disabled={busy} onClick={()=>void connectCloud('disconnect')}>Disconnect Modal</button>
                </>:<>
                  <h3>Train in your Modal workspace</h3>
                  <p>Authorize a dedicated environment. Contributor access lets Morpheus create a GPU sandbox. Your workspace pays for usage. Signing in starts no jobs.</p>
                  <button type="button" className="primary" disabled={busy} onClick={()=>void connectCloud('authorize')}>Sign in with Modal</button>
                </>}
              </section>}
              {needsConnect&&<section className="connect-guide">
                <h3>Connect {device==='modal'?'your Modal account':device==='cuda'?'an NVIDIA GPU':'the native trainer'}</h3>
                <p>Download the helper. In your downloads folder, run this with Python 3.10 or newer.</p>
                <code>{commandLine}</code>
                {pair&&!paired&&<p>If the browser blocks the connection, stop the helper with Ctrl+C and run <code>{commandLine} --local-viewer</code> to open the trainer locally.</p>}
                <p>First use installs PyTorch and MuJoCo. {device==='modal'?'Sign in to Modal when prompted. Charges start only when you confirm a job.':device==='cuda'?'Requires an NVIDIA driver with CUDA support.':''} Keep the terminal open. Continue in the new paired tab and allow local network access.</p>
              </section>}
              {HOSTED&&paired&&!cloud&&!needsConnect&&device!=='browser'&&device!=='hosted'&&<small role="status">Morpheus Connect · Connected</small>}
              {sensor==='camera'&&<p className="hint">Simulated depth and color markers with randomized lighting, grip friction and sensor noise.</p>}
              {(cloud?tokenMode||!!account.workspace:device==='modal'&&!needsConnect)&&<>
                <label htmlFor="gpu">Modal GPU · {cloud?'Morpheus':choices.image} image</label>
                <ReuiSelect id="gpu" aria-label="Modal GPU" value={gpu} disabled={busy} onChange={e=>{setGpu(e.target.value);setConsent(false);}}>
                  {(cloud?(account.gpus??['L4','L40S','A10','A100-40GB','A100-80GB','H100','RTX-PRO-6000']):choices.gpus).map(name=><option key={name}>{name}</option>)}
                </ReuiSelect>
              </>}
              <div className="arm-import">
                {initial?<button type="button" disabled={busy} onClick={()=>{setInitial(undefined);setConsent(false);}}>
                  <X size={15}/>Remove {initial.name}</button>:
                  <label className="arm-file"><Upload size={14}/>Import PPO policy
                    <input type="file" accept=".json,application/json" disabled={busy} onChange={e=>{
                      const file=e.currentTarget.files?.[0];e.currentTarget.value='';if(file)void importPolicy(file);
                    }}/></label>}
                {!HOSTED&&<details><summary>Compute setup</summary><p>
                  Run <code>python3 scripts/train.py</code> with <code>--cuda</code> for a local NVIDIA GPU or
                  {' '}<code>--modal</code> after signing in to Modal. Register other workers with <code>MORPHEUS_WORKERS</code>.
                  {' '}Import matching SO-101 PPO JSON weights to continue training.</p></details>}
              </div>
              {remote&&!needsConnect&&(!cloud||tokenMode||account.workspace)&&<label className="arm-consent">
                <input type="checkbox" checked={consent} disabled={busy} onChange={e=>setConsent(e.target.checked)}/>
                {cloud&&<>Charge {tokenMode?'my Modal workspace':account.workspace} in {environment}. </>}Send this task{initial?' and imported weights':''} to {hardware(setup)}. Usage charges may apply. Up to 15 minutes of training plus startup.
              </label>}
            </>}
          </form>
          <p className="hint">{runSetup.device==='browser'?'Browser verification':'Native verification'} · MuJoCo {job?.version??'4.1.0'} · PPO learns where to reach, how far to close the jaws and where to release. The lift sequence is fixed.
            {['localhost','127.0.0.1'].includes(location.hostname)&&<> <a href="http://127.0.0.1:8791/" target="_blank" rel="noreferrer">Use a desk scan in Capture</a></>}</p>
        </div>
        <div className="panel-foot">
          {!active&&!canTest&&!busy&&!task.trim()&&<p className="hint">Type a task to start.</p>}
          {!active&&needsConnect&&<a className="btn primary wide" download="morpheus-connect.py" href="/morpheus-connect.py"><Download size={16}/>Download Morpheus Connect</a>}
          {!active&&!canTest&&!needsConnect&&(!cloud||tokenMode||account.workspace)&&<button type="submit" form="arm-form" className="primary wide" disabled={!canSubmit}>Train and watch</button>}
          {active&&<button className="wide" disabled={busy||status==='cancelling'} onClick={()=>void send('cancel')}><Square size={12} aria-hidden="true"/>Cancel</button>}
          {canTest&&<div className="row"><button className="primary grow" disabled={busy} onClick={()=>void send('start')}><Play size={15} aria-hidden="true"/>Try a fresh start</button>
            <button disabled={!canSubmit} onClick={()=>void send()}>Retrain</button></div>}
        </div>
      </section>
      <section className="train-main" aria-label="SO-101 simulation">
        <div className="stage train-view">
          <div className="train-canvas" ref={host}/>
          <div className="stage-top"><span className="tape">Simulation</span><span className="float">{view.label}{view.stage?' · '+view.stage:''}</span>
            <button className="icon push" title="Reset view" aria-label="Reset view" onClick={()=>scene.current?.reset()}><RotateCcw size={16}/></button></div>
          {sample&&!showTrial&&!live&&<SensorPreview sample={sample} phase={phase}/>}
          {active&&!live&&<div className="arm-monitor" role="status">
            <div><i/>{arm?.hardware??label}<span>{point?'Update '+point.update+' / '+arm!.updates:'Connecting…'}</span></div>
            <progress max={arm?.updates??40} value={point?.update} aria-label="Live training"/>
            <small>{point?.update===0&&['cuda','modal','modal-cloud','modal-token'].includes(runSetup.device)?'Preparing GPU kernels · '+elapsed+'s in view':point?point.placed+' / '+point.trials+' practice placements':job?.logs.at(-1)?.message}</small>
          </div>}
          <div className="stage-bottom">
            {hasClip&&!active&&<div className="seg arm-compare" role="group" aria-label="Compare policies">
              <button aria-pressed={before} onClick={()=>{setBefore(true);restart(v=>v+1);}}>Before training</button>
              <button aria-pressed={!before&&!showTrial&&!freshTrial} onClick={()=>{setBefore(false);restart(v=>v+1);}}>{arm?.best!==undefined?'Selected policy':'Latest policy'}</button>
              {arm?.trial&&<button aria-pressed={freshTrial} onClick={()=>{setBefore(false);restart(0);}}>Fresh trial</button>}
            </div>}
            <div className="float view-bottom"><span>{view.stage?'Cube lift · '+Math.max(0,view.height*100).toFixed(1)+' cm':'Drag to orbit · Scroll to zoom'}</span>
              <span> · {freshTrial?'Trial replay · 1×':live?(hostedRun?'Simulating':id==='browser'?'Fresh trial replay':'Live physics'):seen&&!showTrial?'RGB-D · '+seen.pickupPixels+' target pixels':active&&hasClip?'Practice replay · 2×':hasClip&&!showTrial?'Practice replay · 1×':'MuJoCo'}</span></div>
          </div>
        </div>
      </section>
    </div>
  </Shell>;
}
