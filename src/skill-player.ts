/**
 * Recorded autonomous-skill trajectory returned by the training poll as `job.skill`.
 * All positions are kitchen world XYZ in metres, Z up, sampled at 20 Hz from MuJoCo.
 */
export type SkillGeom={type:string;pos:number[];quat:number[];size:number[];rgba:number[];/** MuJoCo mesh and geom names, e.g. left_elbow_link and left_finger_a. */
  mesh?:string;name?:string};
export type SkillFrame={time:number;phase:string;bowl:number[];quat:number[];geoms?:SkillGeom[]};
export type Skill={
  /** [x, y, supportZ] of the place surface, kitchen world XYZ. */
  target:number[];
  metrics?:Record<string,unknown>;
  params?:Record<string,unknown>;
  history?:Record<string,unknown>[];
  /** Full recorded frames. The pipeline sends them only once the job has passed. */
  frames:SkillFrame[];
  budget?:number;
  evaluations?:number;
  score?:number;
  reason?:string;
  /** True when previously fitted grasp parameters for this goal seeded the search. */
  reused?:boolean;
  /** Place name the bowl is carried to, e.g. "oven". */
  destination?:string;
  validations?:Record<string,unknown>[];
};

const finite=(v:unknown,n:number):v is number[]=>Array.isArray(v)&&v.length>=n&&v.every(x=>typeof x==='number'&&Number.isFinite(x));
const quatOf=(v:unknown):number[]=>finite(v,4)&&Math.hypot(v[0],v[1],v[2],v[3])>1e-6?[v[0],v[1],v[2],v[3]]:[1,0,0,0];
/** MuJoCo stores wxyz; Three Quaternion.set takes xyzw. */
export const toThreeQuaternion=(q:number[]):[number,number,number,number]=>[q[1],q[2],q[3],q[0]];
const record=(v:unknown):Record<string,unknown>|undefined=>v&&typeof v==='object'&&!Array.isArray(v)?v as Record<string,unknown>:undefined;

const PLACES='oven|stovetop|stove|sink|counter|countertop|table|plate|cup|mug|microwave|dishwasher|fridge|shelf';
/** Where a request sends the bowl, or null when it names no known place. */
export function skillDestination(text:string){
  return text.match(new RegExp(`\\b(?:to|onto|into|over to|on|at|in)\\s+(?:the\\s+|a\\s+)?(${PLACES})\\b`,'i'))?.[1]?.toLowerCase()??null;
}

/** Recorded phases as a person would read them; unknown names are only tidied up. */
export function skillPhaseLabel(phase:string, fallback='Recorded trajectory', destination='oven'){
  const name=phase.trim().toLowerCase();
  if(!name)return fallback;
  const place=destination.toLowerCase();
  const phases:[RegExp,string][]=[
    [/approach|reach|walk|^go$/,'Reaching for the bowl'],[/grasp|grip|close|pick/,'Grasping the bowl'],
    [/lift|raise/,'Lifting the bowl'],[/carry|transport|move|travel/,`Carrying the bowl to the ${place}`],
    [/lower|place|land|descend/,`Lowering the bowl onto the ${place}`],[/release|open|unclamp/,'Releasing the bowl'],
    [/retreat|return|home|done|settle|finish/,'Bowl placed'],
  ];
  return phases.find(([pattern])=>pattern.test(name))?.[1]??name.replace(/[_-]+/g,' ');
}

/** Returns null when the payload is not a skill, so the normal training view stays in charge. */
export function parseSkill(value:unknown):Skill|null{
  const raw=record(value), goal=record(raw?.goal);
  if(!raw)return null;
  const target=raw.target??goal?.target;
  // While learning, `frames` may be a count; the full array arrives only with the final pass.
  if(!finite(target,3))return null;
  const recorded=Array.isArray(raw.frames);
  const frames:SkillFrame[]=[];
  const count=(v:unknown)=>typeof v==='number'&&Number.isFinite(v)?v:undefined;
  const list=(v:unknown)=>Array.isArray(v)?v.map(record).filter((h):h is Record<string,unknown>=>!!h):[];
  const history=list(raw.history).length?list(raw.history):list(raw.evaluations);
  for(const entry of Array.isArray(raw.frames)?raw.frames:[]){
    const f=record(entry);
    if(!f||typeof f.time!=='number'||!Number.isFinite(f.time)||!finite(f.bowl,3))continue;
    const geoms:SkillGeom[]=[];
    for(const g of (Array.isArray(f.geoms)?f.geoms:[]).map(record)){
      if(!g||typeof g.type!=='string'||!finite(g.pos,3)||!finite(g.quat,4))continue;
      geoms.push({type:g.type,pos:g.pos.slice(0,3),quat:quatOf(g.quat),size:finite(g.size,1)?g.size.slice(0,3):[.03],
        rgba:finite(g.rgba,3)?g.rgba.slice(0,4):[.75,.75,.75,1],mesh:typeof g.mesh==='string'?g.mesh:undefined,name:typeof g.name==='string'?g.name:undefined});
    }
    frames.push({time:f.time,phase:typeof f.phase==='string'?f.phase:'',bowl:f.bowl.slice(0,3),quat:quatOf(f.quat),geoms});
  }
  frames.sort((a,b)=>a.time-b.time);
  return {
    target:(target as number[]).slice(0,3),frames,
    metrics:record(raw.metrics),params:record(raw.params),history,
    budget:count(raw.budget),evaluations:count(raw.evaluations),score:count(raw.score),
    reason:typeof raw.reason==='string'?raw.reason:undefined,reused:raw.reused===true,destination:[raw.destination,goal?.destination].find((d):d is string=>typeof d==='string'),
    validations:list(raw.validations),
  };
}

/** True once the full trajectory is available for local replay. */
export const skillReplayable=(skill:Skill|null|undefined)=>!!skill&&skill.frames.length>0;
export const skillDuration=(skill:Skill)=>skill.frames[skill.frames.length-1]?.time??0;

const lerp=(a:number[],b:number[],mix:number)=>a.map((v,i)=>v+(b[i]-v)*mix);
function blendQuat(a:number[],b:number[],mix:number){
  const sign=a[0]*b[0]+a[1]*b[1]+a[2]*b[2]+a[3]*b[3]<0?-1:1;
  const out=lerp(a,b.map(v=>v*sign),mix),norm=Math.hypot(...out)||1;
  return out.map(v=>v/norm);
}

/** Trajectory state at a given time: poses are interpolated between the recorded 20 Hz samples. */
export function sampleSkill(frames:SkillFrame[], time:number):SkillFrame|null{
  if(!frames.length)return null;
  const last=frames[frames.length-1];
  if(time<=frames[0].time||frames.length===1)return {...frames[0],time:frames[0].time};
  if(time>=last.time)return {...last,time:last.time};
  let lo=0,hi=frames.length-1;
  while(hi-lo>1){const mid=(lo+hi)>>1;frames[mid].time<=time?lo=mid:hi=mid;}
  const a=frames[lo],b=frames[hi],mix=(time-a.time)/(b.time-a.time);
  const geoms=a.geoms&&b.geoms&&a.geoms.length===b.geoms.length?
    a.geoms.map((g,i)=>{
      const next=b.geoms![i];
      return {...g,pos:lerp(g.pos,next.pos,mix),quat:blendQuat(g.quat,next.quat,mix),
        size:g.size.length===next.size.length?lerp(g.size,next.size,mix):g.size};
    }):b.geoms;
  return {time,phase:a.phase,bowl:lerp(a.bowl,b.bowl,mix),quat:blendQuat(a.quat,b.quat,mix),geoms};
}

export const skillStages=[['reach','Reach the bowl'],['lift','Grasp and lift it'],['carry','Carry it to the oven'],['place','Set it on the oven landing']] as const;
/** The four stages, naming the place the bowl is carried to. */
export const skillStageLabels=(destination='oven')=>{
  const place=destination.toLowerCase();
  return [['reach','Reach the bowl'],['lift','Grasp and lift it'],[`carry`,`Carry it to the ${place}`],[`place`,`Set it on the ${place} landing`]] as [string,string][];
};

/** 0 approach · 1 lifted · 2 carried · 3 set down (only once the recording has ended). */
export function skillStage(frame:SkillFrame|null|undefined, skill:Skill, ended=false){
  if(!frame||!skill.frames.length)return 0;
  const [sx,sy,sz]=skill.frames[0].bowl,[ex,ey,ez]=frame.bowl;
  const lifted=ez>Math.max(sz,skill.target[2])+.04;
  const carried=Math.hypot(ex-sx,ey-sy)>.15;
  if(ended&&!lifted&&carried)return 3;
  return carried?2:lifted?1:0;
}

const seriesKeys=['score','reward','return','success','distance_to_goal','distance','error','cost'];
const numeric=(v:unknown)=>typeof v==='number'&&Number.isFinite(v)?v:null;

/** First numeric learning curve found in the trial history. */
export function skillSeries(skill:Skill|null|undefined){
  const history=skill?.history??[];
  for(const key of seriesKeys){
    const values=history.map(h=>numeric(h[key])).filter((v):v is number=>v!==null);
    if(values.length)return {key,values};
  }
  const first=history[0];
  if(first)for(const key of Object.keys(first)){
    const values=history.map(h=>numeric(h[key])).filter((v):v is number=>v!==null);
    if(values.length&&values.length===history.length)return {key,values};
  }
  return null;
}

const outcomeKeys=['success','status','outcome','done'];
const truthy=(v:unknown)=>v===true||v===1||(typeof v==='string'&&['passed','success','successful','completed','done'].includes(v.toLowerCase()));

/** Trial outcomes as the pipeline reports them. Trials without an outcome field count on a non-negative reward. */
export function skillTrials(skill:Skill|null|undefined){
  const history=skill?.history??[];
  const reported=history.filter(h=>outcomeKeys.some(k=>k in h));
  const passed=reported.length?reported.filter(h=>outcomeKeys.some(k=>truthy(h[k]))).length:
    history.filter(h=>(numeric(h.reward)??0)>=0).length;
  return {total:history.length,passed};
}

/** Confirmation runs on held-out starting positions, once a candidate has placed the bowl. */
export function skillValidations(skill:Skill|null|undefined){
  return (skill?.validations??[]).map(v=>truthy(v.success)||truthy(v.status));
}

/** Planned number of learning trials, when the parameters announce one. */
export function skillLimit(skill:Skill|null|undefined){
  if(skill?.budget)return skill.budget;
  for(const [key,value] of Object.entries(skill?.params??{})){
    const n=numeric(value);
    if(n!==null&&n>0&&/episode|trial|iteration|iter|max_|total/i.test(key))return n;
  }
  return null;
}
