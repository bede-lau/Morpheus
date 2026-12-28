// Clipped PPO with three Gaussian action heads, matching the native actor file format.
// Each observation uses only the head for its current motor primitive.
import {random,type Table} from './table';
const batch=48,updates=40,discount=.85;
const format='morpheus.so101.ppo.v1';
type Weights=Record<string,number[]|number[][]>;
function matrix(n:number,m:number){return Array.from({length:n},()=>new Float64Array(m));}
class Layer{
  values:Float64Array;
  gradient:Float64Array;
  first:Float64Array;
  second:Float64Array;
  constructor(readonly inputs:number,readonly outputs:number,rng:()=>number){
    const n=(inputs+1)*outputs;
    this.values=new Float64Array(n);this.gradient=new Float64Array(n);
    this.first=new Float64Array(n);this.second=new Float64Array(n);
    for(let i=0;i<inputs*outputs;i++)this.values[i]=(2*rng()-1)*(outputs===3?.05:1)/Math.sqrt(inputs);
  }
  forward(x:Float64Array,y:Float64Array){
    const n=this.inputs,w=this.values;
    for(let i=0;i<this.outputs;i++){
      let v=w[n*this.outputs+i];
      for(let j=0;j<n;j++)v+=x[j]*w[n*i+j];
      y[i]=this.outputs===3?v:Math.tanh(v);
    }
  }
  back(x:Float64Array,dy:Float64Array,dx:Float64Array){
    const n=this.inputs,g=this.gradient;
    dx.fill(0);
    for(let i=0;i<this.outputs;i++){
      const v=dy[i];
      g[n*this.outputs+i]+=v;
      for(let j=0;j<n;j++){
        g[n*i+j]+=v*x[j];dx[j]+=v*this.values[n*i+j];
      }
    }
    // The preceding hidden layer uses tanh.
    for(let j=0;j<n;j++)dx[j]*=1-x[j]*x[j];
  }
  adam(t:number,lr:number,scale:number){
    for(let i=0;i<this.values.length;i++){
      const g=this.gradient[i]*scale;
      this.gradient[i]=0;
      this.first[i]=.9*this.first[i]+.1*g;
      this.second[i]=.999*this.second[i]+.001*g*g;
      this.values[i]-=lr*(this.first[i]/(1-.9**t))/(Math.sqrt(this.second[i]/(1-.999**t))+1e-8);
    }
  }
}
export class Network{
  layers:Layer[];
  x=matrix(4,48);dx=matrix(4,48);
  iteration=0;
  constructor(rng:()=>number){
    this.layers=[new Layer(9,48,rng),new Layer(48,48,rng),new Layer(48,3,rng)];
  }
  predict(input:number[],phase:number){
    this.x[0].set(input);
    this.layers.forEach((l,i)=>l.forward(this.x[i],this.x[i+1]));
    return this.x[3][phase];
  }
  backward(phase:number,g:number){
    this.dx[3].fill(0);this.dx[3][phase]=g/(3*batch);
    for(let i=2;i>=0;i--)this.layers[i].back(this.x[i],this.dx[i+1],this.dx[i]);
  }
  update(lr:number,limit:number){
    let norm=0;
    for(const l of this.layers)for(const g of l.gradient)norm+=g*g;
    const scale=Math.min(1,limit/(Math.sqrt(norm)+1e-6));
    this.iteration++;
    for(const l of this.layers)l.adam(this.iteration,lr,scale);
  }
  export(){
    const weights:Weights={};
    this.layers.forEach(({values,inputs,outputs},i)=>{
      weights[2*i+'.weight']=Array.from({length:outputs},(_,k)=>Array.from(values.slice(k*inputs,(k+1)*inputs)));
      weights[2*i+'.bias']=Array.from(values.slice(inputs*outputs));
    });
    return {format,sensor:'state',weights};
  }
  load(policy:unknown){
    const p=policy as ReturnType<Network['export']>;
    const fail=()=>{throw Error('Import a matching SO-101 simulator-state PPO policy.');};
    if(p?.format!==format||p.sensor!=='state'||!p.weights||Object.keys(p.weights).length!==6)fail();
    const row=(v:unknown,n:number)=>{
      if(!Array.isArray(v)||v.length!==n||v.some(x=>typeof x!=='number'||!Number.isFinite(x)||Math.abs(x)>1e4))fail();
      return v as number[];
    };
    this.layers.forEach(({values,inputs,outputs},i)=>{
      const w=p.weights[2*i+'.weight'];
      if(!Array.isArray(w)||w.length!==outputs)fail();
      for(let k=0;k<outputs;k++)values.set(row(w[k],inputs),k*inputs);
      values.set(row(p.weights[2*i+'.bias'],outputs),inputs*outputs);
    });
  }
}

export function trial(table:Table,actor:Network,seed:number,capture=false){
  table.reset(seed,capture);
  for(let phase=0;phase<3;phase++)table.step(phase,actor.predict(table.observe(phase),phase));
  return table.result();
}
export function train(table:Table,report:(value:object)=>void,initial?:unknown){
  const rng=random(17),actor=new Network(rng),critic=new Network(rng);
  if(initial!==undefined)actor.load(initial);
  let best=actor.export(),selected=0,bestScore=-Infinity;
  const normal=()=>Math.sqrt(-2*Math.log(1-rng()))*Math.cos(2*Math.PI*rng());
  for(let u=0;u<=updates;u++){
    let reward=0;
    if(u>0){
      const sigma=.34*.22**((u-1)/updates);
      const data=Array.from({length:batch},(_,i)=>{
        table.reset((u-1)*batch+i);
        const rows=[0,1,2].map(phase=>{
          const x=table.observe(phase),old=actor.predict(x,phase);
          const action=old+sigma*normal(),r=table.step(phase,action);
          reward+=r;
          return {x,phase,old,action,ret:r,adv:0};
        });
        for(let j=1;j>=0;j--)rows[j].ret+=discount*rows[j+1].ret;
        for(const r of rows)r.adv=r.ret-critic.predict(r.x,r.phase);
        return rows;
      });
      for(let k=0;k<3;k++){
        const mean=data.reduce((s,r)=>s+r[k].adv,0)/batch;
        const std=Math.sqrt(data.reduce((s,r)=>s+(r[k].adv-mean)**2,0)/(batch-1));
        for(const r of data)r[k].adv=(r[k].adv-mean)/(std+1e-6);
      }
      const samples=data.flat();
      for(let epoch=0;epoch<5;epoch++){
        for(const {phase,x,old,action,ret,adv} of samples){
          const mu=actor.predict(x,phase);
          const ratio=Math.exp(((action-old)**2-(action-mu)**2)/(2*sigma*sigma));
          if(!(adv>=0?ratio>1.2:ratio<.8))actor.backward(phase,-adv*ratio*(action-mu)/(sigma*sigma));
          critic.backward(phase,critic.predict(x,phase)-ret);
        }
        actor.update(.003,.5);critic.update(.006,1);
      }
    }
    const rows=Array.from({length:8},(_,i)=>trial(table,actor,100000+i,i===0));
    // Capture the same probe again because the later resets discard its frames.
    const clip={...trial(table,actor,100000,true),frames:table.frames(),update:u};
    const placed=rows.filter(r=>r.placed).length,lifted=rows.filter(r=>r.lifted).length;
    const meanError=rows.reduce((sum,r)=>sum+r.error,0)/rows.length;
    if(!Number.isFinite(meanError+reward))throw Error('Unstable simulation. Retry with new weights.');
    const score=100*placed+10*lifted-Math.min(9,meanError);
    if(score>bestScore){bestScore=score;best=actor.export();selected=u;}
    report({point:{update:u,episodes:u*batch,trials:8,placed,lifted,meanError,reward:u?reward/batch:null},clip});
  }
  actor.load(best);
  const results=Array.from({length:24},(_,i)=>trial(table,actor,200000+i));
  const preview={...trial(table,actor,100000,true),frames:table.frames(),update:selected};
  return {results,preview,best:selected,policy:best,actor};
}
