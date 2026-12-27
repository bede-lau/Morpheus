// The tabletop contract mirrors pipeline/training/so101.py. Physics stays off the UI thread.
import init from '@mujoco/mujoco';
import {unzlibSync} from 'fflate';
import model from './model.json';

export function random(seed:number){
  // Fixed, reproducible browser starts. Native training uses NumPy's own generator.
  return ()=>{
    seed=(seed+0x6D2B79F5)|0;
    let t=Math.imul(seed^(seed>>>15),1|seed);
    t=(t+Math.imul(t^(t>>>7),61|t))^t;
    return ((t^(t>>>14))>>>0)/4294967296;
  };
}
const low=[0,0,.473,1.177,1.58,.91],high=[0,-.57,.623,1.557,1.58,.91];
function rotate(x:number,y:number,a:number){
  const c=Math.cos(a),s=Math.sin(a),dx=x-.0388353,dy=y+.000099;
  return [.0388353+c*dx+s*dy,-.000099-s*dx+c*dy];
}
export async function createTable(wasm?:string){
  const mj=await init(wasm?{locateFile:()=>wasm}:{});
  const vfs=new mj.MjVFS();
  for(const [file,encoded] of Object.entries(model.meshes)){
    vfs.addBuffer(file,unzlibSync(Uint8Array.from(atob(encoded),c=>c.charCodeAt(0))));
  }
  const m=mj.MjModel.from_xml_string(model.xml,vfs),d=new mj.MjData(m);
  vfs.delete();
  if(m.nq!==13||m.nu!==6||m.opt.timestep!==.005)throw Error('Unexpected SO-101 physics model');
  const cube=m.geom('cube').id,bottom=m.geom('bottom').id,tip=m.geom('fixed_jaw_sph_tip2').id;
  const fixed=m.body('gripper').id,moving=m.body('moving_jaw_so101_v1').id;
  const bodies=m.geom_bodyid,q=d.qpos,v=d.qvel,bowl=d.mocap_pos,ctrl=d.ctrl;
  let seed=0,grasped=false,lifted=false,settled=0,held=0,peak=0,capture=false;
  let frames:number[][]=[],target=[...low];
  const error=()=>Math.hypot(q[6]-bowl[0],q[7]-bowl[1]);
  const placed=()=>grasped&&lifted&&settled>=15;
  const record=(stage:number)=>{if(capture)frames.push([stage,...q]);};
  function reset(start:number,show=false){
    seed=start;capture=show;frames=[];grasped=lifted=false;settled=held=peak=0;
    const rng=random(seed),pan=(rng()-.5)*.28,drop=-1.34+.5*rng();
    mj.mj_resetData(m,d);
    ctrl.set(high);
    q.set([...high,...rotate(.213+(rng()-.5)*.004,.018,pan),.018,Math.cos(pan/2),0,0,-Math.sin(pan/2)]);
    bowl.set(rotate(.1,.115,drop+.95));
    mj.mj_forward(m,d);record(0);
  }
  function move(stage:number,ticks:number){
    const from=ctrl.slice();
    for(let i=0;i<ticks;i+=4){
      const t=Math.min(1,(i+4)/(.83*ticks));
      for(let j=0;j<6;j++)ctrl[j]=from[j]+(target[j]-from[j])*t*t*(3-2*t);
      for(let k=0;k<4;k++)mj.mj_step(m,d);
      record(stage);
      if(!stage)continue;
      let left=false,right=false,rest=false;
      if(d.ncon){
        const contacts=d.contact;
        for(let k=0;k<d.ncon;k++){
          const contact=contacts.get(k)!;
          const a=contact.geom1,b=contact.geom2;
          contact.delete();
          const other=a===cube?b:b===cube?a:-1;
          if(other<0)continue;
          left ||= bodies[other]===fixed;right ||= bodies[other]===moving;rest ||= other===bottom;
        }
        contacts.delete();
      }
      grasped ||= left&&right;
      peak=Math.max(peak,q[8]-.018);
      held=left&&right&&q[8]>.05?held+1:0;
      lifted ||= held>=5;
      if(stage===5){
        settled=rest&&!left&&!right&&error()+Math.sqrt(3)*.018<.055&&q[8]>.021&&q[8]<.027&&
          Math.hypot(v[6],v[7],v[8])<.025&&Math.hypot(v[9],v[10],v[11])<.45?settled+1:0;
      }
    }
  }
  function step(phase:number,action:number){
    const a=Math.max(-1,Math.min(1,action));
    if(phase===0){
      target=[...low];target[0]=.21*a;move(0,132);
      return 1-Math.min(2,Math.abs(d.geom_xpos[tip*3+1]-q[7]+.026)/.014);
    }
    if(phase===1){
      target[5]=.32+.19*a;move(1,88);
      target=[target[0],...high.slice(1,5),target[5]];move(2,148);
      return .4*Number(grasped)+1.5*Number(lifted)+Math.min(1,Math.max(0,(q[8]-.018)/.05));
    }
    target[0]=-1.09+.48*a;move(3,184);const gap=error();
    target[5]=1.1;move(4,88);move(5,100);
    return (lifted?1.5-25*gap:0)+3*Number(placed());
  }
  return {reset,step,observe:(phase:number)=>[0,1,2].map(i=>Number(i===phase)).concat(
    (q[7]-.018)/.025,(q[6]-.213)/.006,(bowl[0]-.085)/.035,(q[8]-.018)/.05,q[0]/.2,q[5]-.5),
    result:()=>({seed,grasped,lifted,placed:placed(),height:peak,error:error(),settledMs:settled*20,bowl:[bowl[0],bowl[1]]}),
    frames:()=>frames,dispose:()=>{d.delete();m.delete();}};
}
export type Table=Awaited<ReturnType<typeof createTable>>;
