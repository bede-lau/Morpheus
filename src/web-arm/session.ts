import type {Job} from '../so101-training';

export function acceptsTask(text:string){
  const cube='(?:(?:the|a|an) )?(?:orange )?(?:cube|block)';
  const place='(?:place|placing|put|putting|drop|release|move)';
  const action='(?:(?:pick(?:ing)?(?: up)?|grab|lift) '+cube+'(?: up)?,? (?:and then |and |then )?'+place+' (?:it )?|pick[ -]and[ -]place '+cube+' )';
  return new RegExp('^(?:(?:please|can you|could you) )?'+action+'(?:in|into|inside) (?:the |a )?(?:blue )?bowl$')
    .test(text.toLowerCase().trim().replace(/\s+/g,' ').replace(/[.!?]+$/,''));
}

export function pairing(hash:string){
  const m=/^#pair=(\d{1,5})\.([a-f0-9]{64})\.(cuda|modal|cpu)$/.exec(hash);
  return m&&Number(m[1])>1023&&Number(m[1])<=65535?
    {endpoint:'http://127.0.0.1:'+m[1]+'/api/training',token:m[2],device:m[3]}:undefined;
}

export class BrowserRun {
  private worker?:Worker;
  private timer?:number;
  policy?:object;
  constructor(private render:(job:Job)=>void){}
  dispose(){
    this.worker?.terminate();
    this.worker=undefined;
    window.clearInterval(this.timer);
  }
  start(task:string,initial?:unknown){
    this.dispose();
    this.policy=undefined;
    const job:Job={id:'browser',request:task,robot:'so101',status:'checking',active:true,qualified:false,
      logs:[],results:[],version:'4.1.0',frame:null,liveId:null,
      arm:{setup:{device:'browser',sensor:'state'},updates:40,batch:48,history:[],imported:!!initial}};
    const show=(message?:string)=>{
      if(message)job.logs=[{message}];
      this.render({...job,arm:{...job.arm}});
    };
    const fail=(message:string)=>{
      this.dispose();job.active=job.qualified=false;job.status='failed';show(message);
    };
    if(!acceptsTask(task)){
      job.status='refine';job.active=false;show('Try “Pick up the cube and place it in the bowl.”');return;
    }
    show('Loading MuJoCo into this tab…');
    try{
      const worker=new Worker(new URL('./trainer.worker.ts',import.meta.url),{type:'module'});
      this.worker=worker;
      worker.onerror=()=>fail('Could not start the browser trainer. Reload or use Morpheus Connect.');
      worker.onmessage=({data})=>{
        if(worker!==this.worker)return;
        if(data.error){fail(data.error);return;}
        if(data.point){
          job.status=data.point.update===40?'testing':'training';
          job.arm.history=[...job.arm.history,data.point];
          job.arm.preview=data.clip;job.arm.initial??=data.clip;show('Training in this tab.');
        }else if(data.results){
          this.policy=data.policy;
          job.arm.policyAvailable=true;
          job.arm.preview=data.preview;job.arm.best=data.best;
          job.results=data.results;
          job.qualified=job.results.filter(x=>x.placed).length>=20;
          job.active=false;job.status=job.qualified?'ready':'failed';
          show(job.qualified?'Ready for a fresh trial.':'Below the 80% placement threshold.');
        }else if(data.outcome){
          let i=0;
          this.timer=window.setInterval(()=>{
            job.frame={...data.outcome,state:data.frames[i++]};
            if(i===data.frames.length){
              window.clearInterval(this.timer);
              job.status=data.outcome.placed?'passed':'failed';job.active=false;
              show(data.outcome.placed?'Cube placed and settled.':'The cube missed this trial.');
            }else show('Playing a fresh MuJoCo trial.');
          },20);
        }
      };
      worker.postMessage({type:'train',initial});
      this.trial=()=>{
        if(!job.qualified||job.active||worker!==this.worker)return;
        job.active=true;job.frame=null;job.status='running';show('Simulating a new start…');
        worker.postMessage({type:'trial'});
      };
    }catch{fail('This browser cannot start a training worker.');}
  }
  trial=()=>{};
}
