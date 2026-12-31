import type { Run } from './discovery-player';

const api='/api/training/discovery';
export class ServiceDown extends Error{}

export async function request<T>(path:string,options?:RequestInit):Promise<T>{
  try{
    const response=await fetch(api+path,options);
    if(!response.ok){
      const failure=await response.json().catch(()=>null) as {error?:string}|null;
      const message=failure?.error??`The discovery service returned ${response.status}.`;
      if([502,503,504].includes(response.status)||!failure&&response.status>=500)throw new ServiceDown(message);
      throw new Error(message);
    }
    // A connection can drop after fetch resolves, while a large replay is streaming.
    return await response.json();
  }catch(error){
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
  let timer:ReturnType<typeof setTimeout>|undefined, lost=false;
  let nominal:Run['frames']|undefined;
  async function poll(){
    try{
      const result=await request<Run>('/'+id+(nominal?'?have_replay=1':''),{cache:'no-store',signal:abort.signal});
      if(abort.signal.aborted)return;
      if(result.kind==='steps'&&result.status==='refine'&&result.progress.stage==='revalidate'){
        if(result.frames.length>1)nominal=result.frames;
        else if(nominal)result.frames=nominal;
      }
      events.onRun(result,lost);
      lost=false;
      if(result.status==='refine')timer=setTimeout(poll,nominal?1200:400);
    }catch(error){
      if(abort.signal.aborted)return;
      if(error instanceof ServiceDown){
        lost=true;
        events.onDisconnect();
        timer=setTimeout(poll,1500);
      }else events.onError(error instanceof Error?error.message:'Could not read the run.');
    }
  }
  void poll();
  return ()=>{abort.abort();clearTimeout(timer);};
}
