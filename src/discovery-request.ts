import type { Run, Scene } from './discovery-player';
import { CHORE_TASK, choreLaunch, HOSTED, isChoreRunId } from './hosted';

const api='/api/training/discovery';
export class ServiceDown extends Error{}

const choreRead = /^\/([a-f0-9]{24})(?:\?have_replay=1)?$/;

/** Hosted discovery accepts only the built-in Chore. Never forward arbitrary URL fields. */
export function choreRequestAllowed(path:string, options?:RequestInit){
  if(!options?.method || options.method==='GET'){
    return path==='/examples?room=sequence-demo'||choreRead.test(path);
  }
  if(options.method!=='POST'||typeof options.body!=='string')return false;
  const expected=path===''?choreLaunch:path==='/steps'?{task:CHORE_TASK}:
    /^\/[a-f0-9]{24}\/cancel$/.test(path)?{}:null;
  if(!expected)return false;
  try{
    const body=JSON.parse(options.body);
    return body!==null&&typeof body==='object'&&!Array.isArray(body)&&
      Object.keys(body).length===Object.keys(expected).length&&
      Object.entries(expected).every(([key,value])=>body[key]===value);
  }catch{return false;}
}

function validSteps(value:unknown){
  return Array.isArray(value)&&value.every(step=>typeof step?.text==='string');
}

function validChoreScene(scene?:Scene){
  return scene?.name===choreLaunch.room&&Array.isArray(scene.surface)&&scene.surface.length===4&&
    scene.surface.every(Number.isFinite)&&Number.isFinite(scene.height)&&Array.isArray(scene.objects)&&
    Array.isArray(scene.regions)&&Array.isArray(scene.obstacles);
}

export function verifyChoreResponse(path:string,data:unknown){
  if(!data||typeof data!=='object')throw new Error('Invalid Chore response.');
  const id=choreRead.exec(path)?.[1];
  if(id){
    const result=data as Run & {robot?:string};
    if(result.id!==id||result.room!==choreLaunch.room||result.task!==CHORE_TASK||
      (result.hosted_scene!==undefined&&!validChoreScene(result.hosted_scene))||
      result.robot!=='g1'||result.kind!=='steps'||result.controller!=='steps'||result.props!=null||
      !['refine','passed','failed'].includes(result.status)||!result.progress||!result.revalidation||
      !validSteps(result.steps)||(result.progress.best!==null&&!Number.isFinite(result.progress.best))||
      !Array.isArray(result.frames)||result.frames.some(frame=>
        !Number.isFinite(frame?.time)||!Array.isArray(frame.geoms)||!Array.isArray(frame.objects)||
        frame.objects.some(obj=>!obj||typeof obj!=='object'||
          ('asset' in obj&&(obj.asset!=null||!('dimensions' in obj)))))){
      throw new Error('This recording does not match the requested G1 Chore run.');
    }
  }else if(path===''&&(!('id' in data)||!isChoreRunId(data.id))){
    throw new Error('The simulator did not return a valid run link.');
  }else if(path==='/steps'&&(!('steps' in data)||!validSteps(data.steps))){
    throw new Error('The simulator returned an invalid Chore plan.');
  }else if(path==='/examples?room=sequence-demo'){
    const {scene}=data as {scene?:Scene};
    if(!validChoreScene(scene)){
      throw new Error('The Chore scene is unavailable.');
    }
  }
}

export async function request<T>(path:string,options?:RequestInit):Promise<T>{
  if(HOSTED&&!choreRequestAllowed(path,options))throw new Error('Only the G1 tabletop chore is supported here.');
  const timeout=HOSTED?AbortSignal.timeout(30_000):undefined;
  try{
    const response=await fetch(api+path,timeout?{
      ...options,redirect:'error',cache:'no-store',
      signal:options?.signal?AbortSignal.any([options.signal,timeout]):timeout,
    }:options);
    if(!response.ok){
      const failure=await response.json().catch(()=>null) as {error?:string}|null;
      const message=failure?.error??`The discovery service returned ${response.status}.`;
      if([502,503,504].includes(response.status)||response.status>=500&&(!failure||path===''||choreRead.test(path)))throw new ServiceDown(message);
      throw new Error(message);
    }
    // A connection can drop after fetch resolves, while a large replay is streaming.
    let data;
    try{
      data=await response.json();
      if(HOSTED)verifyChoreResponse(path,data);
    }catch(error){
      if(path===''&&!options?.signal?.aborted)throw new ServiceDown('The simulator did not confirm a run link.');
      throw error;
    }
    return data;
  }catch(error){
    if(!options?.signal?.aborted&&timeout?.aborted)throw new ServiceDown('The simulator did not respond in time.');
    if(!options?.signal?.aborted&&error instanceof TypeError)throw new ServiceDown('The simulator could not be reached.');
    throw error;
  }
}

/** Retry only reads of this run. A lost reply never repeats a launch or a control command. */
export function watchDiscoveryRun(id:string,events:{
  onRun:(run:Run,reconnected:boolean)=>void;
  onDisconnect:()=>void;
  onError:(message:string)=>void;
}){
  const abort=new AbortController();
  let timer:ReturnType<typeof setTimeout>|undefined, failures=0;
  let nominal:Run['frames']|undefined;
  function retry(){
    clearTimeout(timer);
    if(typeof window!=='undefined')window.removeEventListener('online',retry);
    if(!abort.signal.aborted)void poll();
  }
  async function poll(){
    try{
      const result=await request<Run>('/'+id+(nominal?'?have_replay=1':''),{cache:'no-store',signal:abort.signal});
      if(abort.signal.aborted)return;
      if(result.kind==='steps'&&result.status==='refine'&&result.progress.stage==='revalidate'){
        if(result.frames.length>1)nominal=result.frames;
        else if(nominal)result.frames=nominal;
      }
      events.onRun(result,failures>0);
      failures=0;
      if(result.status==='refine')timer=setTimeout(poll,nominal?1200:400);
    }catch(error){
      if(abort.signal.aborted)return;
      if(error instanceof ServiceDown){
        failures++;
        events.onDisconnect();
        // Keep brief interruptions responsive, then back off during a prolonged outage.
        if(typeof window!=='undefined')window.addEventListener('online',retry);
        const delay=1500*2**Math.min(4,Math.max(0,failures-2));
        timer=setTimeout(retry,typeof navigator!=='undefined'&&navigator.onLine===false?30000:delay);
      }else events.onError(error instanceof Error?error.message:'Could not read the run.');
    }
  }
  void poll();
  return ()=>{
    abort.abort();clearTimeout(timer);
    if(typeof window!=='undefined')window.removeEventListener('online',retry);
  };
}
