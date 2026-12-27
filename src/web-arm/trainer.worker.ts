import wasm from '@mujoco/mujoco/mujoco.wasm?url';
import {createTable} from './table';
import {Network,train,trial} from './ppo';

let actor:Network|undefined;
const table=createTable(wasm);
self.onmessage=async ({data})=>{
  try{
    const sim=await table;
    if(data.type==='train'){
      const result=train(sim,msg=>self.postMessage(msg),data.initial);
      actor=result.actor;
      const {policy,preview,best,results}=result;
      self.postMessage({policy,preview,best,results});
    }else if(data.type==='trial'&&actor){
      const seed=300000+crypto.getRandomValues(new Uint32Array(1))[0]%1000000;
      const outcome=trial(sim,actor,seed,true);
      self.postMessage({outcome,frames:sim.frames()});
    }
  }catch(e){self.postMessage({error:e instanceof Error?e.message:'Simulation failed.'});}
};
