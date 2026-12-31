import { isRoomId } from './rooms';
import type { Step, StepStop } from './discovery-steps';
export const rooms=['kitchen','workshop','studio','sequence-demo'] as const;
export type OwnRoom=`room-${string}`;
export type Room=typeof rooms[number]|OwnRoom;
export const isOwnRoom=(room:string):room is OwnRoom=>isRoomId(room);
export type Rect=[number,number,number,number];
export type Pose={pos:number[];quat:number[]};
export type Prop=Pose&{name:string;type:string;shape?:string;size:number[];rgba:number[]};
export type AssetProp=Pose&{name:string;asset:string;asset_origin:number[];asset_scale:number;asset_revision?:string};
type CompositeProp=Pose&{name:string;rendered_in_geoms:true};
export type Link=Pose&{type:'mesh';mesh:string};
export type DiscoveryFrame={time:number;phase:string;progress:number;geoms:(Prop|Link)[];objects:(Prop|AssetProp|CompositeProp|MeasuredProp)[];
  door?:Pose&{angle:number};tool_yaw?:number};
export function discoveryPose(p:Pose):[number,number,number,number]{
  return [p.quat[1],p.quat[2],p.quat[3],p.quat[0]];
}
/** What can be asked in a measured room. `reason` says why it cannot. */
export type RoomAction={action:'lift'|'move'|'on'|'beside'|'open';target:string;text:string;ready:boolean;code:string|null;reason:string|null;reference?:string;side?:string;tried?:boolean};
/** Requests like ones that have passed. The rest can still be typed. */
export const triedActions=(actions:RoomAction[]=[])=>actions.filter(a=>a.ready&&a.tried!==false);
/** One request of each kind that works, so the suggestions show everything the robot can do here. */
export function suggestActions(actions:RoomAction[]=[],pushes:string[]=[]){
  const kinds=(['lift','move','on','beside','open'] as const).flatMap(kind=>triedActions(actions).filter(a=>a.action===kind).slice(0,1).map(a=>a.text));
  return [...kinds,...pushes.slice(0,1)];
}
/** Every reason once, with the kinds of request it stops. */
export function refusedActions(actions:RoomAction[]=[]){
  const found=new Map<string,string[]>();
  for(const a of actions)if(!a.ready&&a.reason)found.set(a.reason,[...(found.get(a.reason)??[]),a.text]);
  return [...found].map(([reason,texts])=>({reason,texts}));
}
/** An object from a measured room. Sizes are exact, per axis, in metres. */
export type MeasuredObject={dimensions:[number,number,number];shape:'box'|'cylinder'|'ellipsoid';rgba:number[];asset?:string|null};
export type MeasuredProp=Prop&{dimensions:[number,number,number];id:string;asset:string|null};
export type OwnRoomScene=Omit<Scene,'name'|'objects'>&{name:OwnRoom;title:string;revision:number;digest:string;
  statics:[string,number[],number[],[number,number,number],number[],string][];
  objects:(MeasuredObject&{name:string;ident:string;xy:number[];half_height:number;quaternion:number[]})[];
  fixed:(MeasuredObject&{ident:string;xy:number[];half_height:number;quaternion:number[]})[];
  solids?:Record<string,number[][][]>;
  scan:{matrix:number[];format:'spz'|'ply'|'splat';fileName:string;sites:{position:number[];size:number[];quaternion:number[]}[]}};
export const ownScene=(scene?:unknown):OwnRoomScene|null=>{const s=scene as Partial<OwnRoomScene>|undefined;return s?.name&&isOwnRoom(s.name)&&s.scan?s as OwnRoomScene:null;};
export type Scene={name:Room;surface:Rect;height:number;support:number;friction:number;
  obstacles:[Rect,number][];regions:[string,Rect][];
  objects:{name:string;xy:number[];shape:string;radius:number;half_height:number;rgba:number[];dimensions?:number[]}[]};
export type Goal={kind?:string;type?:'open'|'lift'|'place';obj?:string;object?:string;objs?:string[];a?:string;b?:string;
  xy?:number[];tol?:number;rect?:Rect;min_angle_deg?:number;description?:string;direction?:string;min_distance?:number};
export type Evidence={placed?:boolean;place_distance_m?:number;place_height_error_m?:number;released?:boolean;
  door_angle_max_deg?:number;door_angle_final_deg?:number;handle_contact_s?:number;lift_height_max?:number|null;
  partial?:boolean;
  association_unverified?:boolean;
  selected_object?:string;selected_fixture_category?:string;identity_verified?:boolean;
  distractor_max_motion_m?:number|null;distractor_contact?:boolean|null;
  lift_sustained_s?:number|null;bilateral_contact_s?:number|null;unsupported_s?:number|null;finger_force?:Partial<Record<'left'|'right',{min?:number;mean?:number}>>|null;
  object?:{shape?:string;size?:number[];mass?:number}|null;
  hinge?:{side?:string;damping?:number;friction?:number;handle_height?:number}|null};
export type Run={id:string;room:Room;task:string;status:'passed'|'failed'|'refine';frames:DiscoveryFrame[];
  hosted_scene?:Scene;
  room_revision?:{id:string;name:string;revision:number;digest:string};
  paused?:boolean;goals?:Goal[];kind?:'push'|'manipulation'|'semantic-lift'|'steps';steps?:Step[];stop?:StepStop|null;evidence?:Evidence|null;
  controller?:'search'|'vision'|'steps';station?:string;reuse_skip_reason?:string;
  attempts?:{outcome?:string}[];recoveries?:{kind:string}[];
  layout?:string;seed?:number;props?:string[];failure_code?:string|null;wrist_attempts?:{frames:DiscoveryFrame[]}[];
  /** Control steps the policy actually commanded. Absent in archives that never recorded it. */
  commanded_control_steps?:number;
  source?:'frozen_replay'|'visual_transfer'|'rediscovery'|'search'|'vision_policy'|'saved_policy';
  grasp_transfer?:{executed?:boolean;success?:boolean}|null;
  recognition?:{matched_by?:'name'|'picture';query?:string;model?:string;status?:string;
    confidence?:number;margin?:number;candidates?:number;resolution?:number[];
    method?:string;nearest_name?:string|null;copies?:number|null;
    confirmer?:{model:string;status:'selected'|'absent';confidence:number;runner_up:number;margin:number;view?:string};
    memory?:{similarity:number;runner_up:number;margin:number};
    cross_view_rival?:{prompt?:string}|null;
    /** Set when the view looks more like a different learned skill than the request. */
    cross_skill_memory?:{label?:string;reason?:string;similarity?:number;
      comparison_label?:string;comparison_similarity?:number;margin?:number;refuted?:boolean}|null}|null;
  variation?:{hinge?:{side?:string}};
  /** First-person camera record of a run. Opaque here so older archives still type-check; read with cameraTrace. */
  camera?:unknown;perception?:unknown;observation?:unknown;camera_backdrop?:CameraBackdrop;
  progress:{trial:number;budget:number;stage:string;best:number|null;source?:'search'|'reuse'|'visual_transfer'|'policy';segments?:number|null;phase?:string};
  revalidation:{passed:number;total:number;as_is?:number;replanned?:number;
    cases?:{variation?:unknown;pose_seed?:number;success:boolean;mode:'frozen'|'replanned'|null;
      failure_code?:string|null;reason?:string|null}[]};error?:string};

/** A request refused before the policy commanded anything. Older archives without the count never qualify. */
export function stoppedBeforeMotion(run:Run){
  return run.status==='failed'&&run.commanded_control_steps===0&&run.progress.trial===0&&!run.frames.length;
}

export function graspSourceSummary(run:Run){
  if(stoppedBeforeMotion(run))return undefined;
  if(run.kind==='steps'){
    if(run.source==='saved_policy')return run.status==='passed'?'Reused the saved sequence':'Tried the saved sequence';
    if(run.source==='vision_policy'&&run.status==='passed')return 'Sequence saved for this room';
    return undefined;
  }
  switch(run.source){
    case 'frozen_replay':
      return run.status==='passed'||run.failure_code==='held_starts_failed'
        ?'Reused the saved grasp unchanged':'Tried the saved grasp unchanged';
    case 'visual_transfer':
      return run.grasp_transfer?.executed===true&&run.grasp_transfer.success===true
        ?"Adjusted the saved grasp to the object's new position using fresh depth"
        :'The saved grasp could not be adjusted successfully';
    case 'rediscovery':
      return "The saved grasp didn't work. Searched for a new grasp";
    case 'search':
      return 'Searched for a new grasp';
    case 'vision_policy':
      return run.reuse_skip_reason?"The saved skill didn't work. Chose a new grasp from the camera":'Chose a grasp from the camera, without trial runs';
    case 'saved_policy':
      return run.status==='passed'||run.failure_code==='held_starts_failed'
        ?'Reused the saved skill, without trial runs':'Tried the saved skill, without trial runs';
    default:
      if(run.progress.source==='policy')return 'Choosing a grasp from the camera';
      return run.progress.source&&(run.progress.source==='reuse'?'From the skill library':run.status==='passed'?'Discovered fresh':'Fresh search');
  }
}

/** Plain reason for a pre-motion refusal. A conflicting skill is claimed only when the archive names it.
 *  The view heading already says “Stopped before moving”, so the reason is not prefixed with it again. */
const memoryReasons:Record<string,string>={
  insufficient_siglip_lead:'the camera views did not provide enough agreement to rule out that skill',
  near_duplicate_memory:'the crop was very similar to the saved example',
  no_strong_owl_support:'OWLv2 did not strongly separate the request from the saved skill',
  decisive_owl_rival:'OWLv2 evidence also favored the saved skill',
};
const scoreText=(value:number|undefined)=>typeof value==='number'&&Number.isFinite(value)?value.toFixed(3):'unavailable';

export function stoppedExplanation(match:NonNullable<Run['recognition']>):string{
  const query=typeof match.query==='string'?match.query.trim():'';
  const target=query?` ‘${query}’`:'';
  const rival=typeof match.cross_view_rival?.prompt==='string'?match.cross_view_rival.prompt.trim():'';
  if(match.status==='ambiguous'&&rival)
    return `The camera found a closer match for ‘${rival}’ than for${target||' the requested object'}.`;
  const label=match.cross_skill_memory?.label;
  const memory=match.cross_skill_memory;
  if(memory?.refuted===false&&memory.reason&&label){
    const reason=memoryReasons[memory.reason]??'the available camera evidence could not resolve the conflict';
    return `Final memory veto: resemblance to saved skill ‘${label}’ (cosine ${scoreText(memory.similarity)}, margin ${scoreText(memory.margin)}); ${reason}. This does not confirm the object’s identity.`;
  }
  if(memory?.refuted!==true&&typeof label==='string'&&label)
    return `The camera saw a closer match for ‘${label}’ than for${target||' the requested object'}.`;
  if(match.method==='calibrated'&&match.status==='absent')
    return `The camera could not find${target||' the requested object'}.${match.nearest_name?` The closest object looks more like ‘${match.nearest_name}’.`:''} Try its everyday name, or move it into clear view.`;
  if(match.method==='calibrated'&&match.status==='ambiguous'&&match.copies)
    return `More than one object in view could be${target||' the requested object'}. Leave one in view, or ask for a detail that only one of them has.`;
  if(match.status==='absent')return `The camera could not find${target||' the requested object'}.`;
  if(match.status==='ambiguous')return 'The camera could not identify a single target.';
  if(match.status==='unsupported_description')
    return query?`The camera couldn’t confirm the full description ‘${query}’. Try a simpler description.`
      :"The camera couldn’t confirm the full description. Try a simpler description.";
  return 'The request was refused.';
}

export function recognitionSummary(run:Run){
  const match=run.recognition;
  if(!match)return null;
  const stopped=stoppedBeforeMotion(run);
  const refused=stopped||(run.status==='failed'&&!!match.status&&match.status!=='selected');
  const memoryVeto=refused&&match.cross_skill_memory?.refuted===false&&!!match.cross_skill_memory.reason;
  const owl=match.confirmer;
  const telemetry=[
    typeof match.candidates==='number'?match.candidates+' depth candidates':null,
    match.resolution?.length?match.resolution.join('×')+' recognition input':null,
    match.model,
    owl&&(memoryVeto&&owl.status==='selected'
      ?`Initial OWLv2 selection: ${match.query||'requested target'} (score ${scoreText(owl.confidence)}, runner-up ${scoreText(owl.runner_up)}, margin ${scoreText(owl.margin)})`
      :'OWLv2: '+(refused&&owl.status==='selected'?'not confirmed':owl.status)),
    match.memory&&'Visual memory: '+match.memory.similarity.toFixed(3)+' cosine',
  ].filter(Boolean);
  if(memoryVeto)return {refused:true,text:[...telemetry,stoppedExplanation(match)].join(' · ')};
  if(refused&&match.status==='ambiguous'&&
    typeof match.cross_view_rival?.prompt==='string'&&match.cross_view_rival.prompt.trim()){
    return {refused:true,text:[stoppedExplanation(match),...telemetry].join(' · ')};
  }
  if(!telemetry.length&&match.confidence==null&&match.margin==null&&
    run.status==='failed'&&run.error&&!run.frames.length&&
    record(run.perception)?.blind!==true&&!cameraTrace(run)){
    return {refused:true,text:`Request: ${run.task} — ${run.error}`};
  }
  if(stopped){
    return {refused:true,text:[stoppedExplanation(match),...telemetry].join(' · ')};
  }
  const heading=`Camera match ${match.status??'selected'}${match.query?': '+match.query:''}${match.matched_by==='picture'?' (by the picture of its model, not by name alone)':''}`;
  return {refused:false,text:[heading,...telemetry].join(' · ')};
}

// Two repeatable arrangements keep “bottle” unambiguous. The camera still has to select the target.
export function kitchenStarters(catalogue:readonly string[],maxProps:number){
  if(maxProps<3)return [];
  return ['cup','sponge','water bottle','bottle','tape roll'].map(target=>{
    const props=target==='bottle'||target==='tape roll'
      ?['cup','bottle','tape roll']:['cup','sponge','water bottle'];
    return {task:'Pick up the '+target,props};
  }).filter(item=>item.props.every(name=>catalogue.includes(name)));
}

export function fillCounter(props:readonly string[],task:string,catalogue:readonly string[],labels:Record<string,string>){
  const text=task.toLowerCase();
  const named=[...catalogue].sort((a,b)=>b.length-a.length)
    .filter(name=>text.includes((labels[name]??name).toLowerCase()));
  const order=[...named,'cup','sponge','water bottle','tape roll','bottle',...catalogue];
  const chosen=new Set(props);
  const otherBottle=(name:string)=>name==='bottle'?'water bottle':name==='water bottle'?'bottle':null;
  return props.map(prop=>{
    if(prop)return prop;
    const next=order.find(name=>{
      const rival=otherBottle(name);
      return catalogue.includes(name)&&!chosen.has(name)&&(!rival||!chosen.has(rival));
    });
    if(next)chosen.add(next);
    return next??'';
  });
}

export function customScene(props:string[],seed:string,layout:string,maxProps=3){
  const value=Number(seed);
  return props.length>0&&props.length<=maxProps&&props.every(Boolean)&&new Set(props).size===props.length&&/^\d+$/.test(seed)
    &&Number.isInteger(value)&&value>=0&&value<2**32?{props:[...props],seed:value,layout}:null;
}

export function customPropRevision(props:readonly string[]){
  return props.some(prop=>prop.startsWith('local-'))?{prop_revision:'improved' as const}:{};
}

export function replayFrames(run:Run|null,attempt:number){
  return attempt<0?run?.frames??[]:run?.wrist_attempts?.[attempt]?.frames??[];
}

export function canReplay(run:Run|null,attempt:number){
  return !!run&&(run.status!=='refine'||run.kind==='steps'&&run.progress.stage==='revalidate')&&replayFrames(run,attempt).length>1
    &&(run.status==='passed'||run.kind==='steps'||run.kind==='semantic-lift'&&!!run.props?.length
      ||run.kind==='manipulation'&&run.failure_code==='blind'&&run.evidence?.partial===true);
}

export function showDiscoveryScene(custom:boolean,frames:DiscoveryFrame[]){
  return !custom||frames.length>1;
}

function measured(value:unknown):value is number{
  return typeof value==='number'&&Number.isFinite(value);
}

export function evidenceRows(e:Evidence,goals:Goal[]=[]):[string,string][]{
  const rows:[string,string][]=[];
  if(goals.some(g=>g.type==='open')){
    if(measured(e.door_angle_final_deg)&&measured(e.door_angle_max_deg))
      rows.push(['Door angle',`${e.door_angle_final_deg.toFixed(1)}° final · ${e.door_angle_max_deg.toFixed(1)}° max`]);
    if(measured(e.handle_contact_s))rows.push(['Handle contact',`${e.handle_contact_s.toFixed(2)} s`]);
    const hinge=e.hinge;
    if(hinge?.side&&measured(hinge.damping)&&measured(hinge.friction))
      rows.push(['Hinge',`${hinge.side} · damping ${hinge.damping.toFixed(3)} · friction ${hinge.friction.toFixed(3)}`]);
  }
  if(goals.some(g=>g.type==='lift')){
    if(e.association_unverified){
      rows.push(['Lift','Not measured'],['Bilateral / unsupported','Not measured'],
        ['Finger forces (min / mean)','Not measured']);
      return rows;
    }
    const force=(side:'left'|'right')=>{
      const sample=e.finger_force?.[side];
      return measured(sample?.min)&&measured(sample?.mean)?`${sample.min.toFixed(1)} / ${sample.mean.toFixed(1)} N`:null;
    };
    const object=e.object;
    if(e.selected_object){
      if(typeof e.identity_verified==='boolean')
        rows.push(['Lifted fixture',`${e.selected_fixture_category||e.selected_object} · ${e.identity_verified?'identity verified':'identity mismatch'}`]);
    }else if(object?.shape&&measured(object.mass)){
      rows.push(['Object',`${object.shape} · ${(object.mass*1000).toFixed(0)} g`]);
    }
    if(measured(e.lift_height_max)&&measured(e.lift_sustained_s))
      rows.push(['Lift',`${(e.lift_height_max*100).toFixed(1)} cm max · ${e.lift_sustained_s.toFixed(2)} s sustained`]);
    if(measured(e.bilateral_contact_s)&&measured(e.unsupported_s))
      rows.push(['Bilateral / unsupported',`${e.bilateral_contact_s.toFixed(2)} s / ${e.unsupported_s.toFixed(2)} s`]);
    const left=force('left'),right=force('right');
    if(left&&right)rows.push(['Finger forces (min / mean)',`Left ${left} · right ${right}`]);
    if(measured(e.place_distance_m))
      rows.push(['Placed',`${(e.place_distance_m*100).toFixed(1)} cm that way · ${e.released?'released':'still held'}`]);
    if(e.selected_object&&measured(e.distractor_max_motion_m))
      rows.push(['Maximum distractor motion',`${(e.distractor_max_motion_m*1000).toFixed(1)} mm`]);
    else if(!e.selected_object&&Array.isArray(object?.size)&&object.size.length&&object.size.every(measured))
      rows.push(['Object size parameters',`${object.size.map(m=>(m*100).toFixed(1)).join(' × ')} cm`]);
  }
  return rows;
}

const phases:Record<string,string>={raise:'Raising the hand',travel:'Moving to the object',wait:'Waiting for the object to settle',
  descend:'Lowering onto the object',grasp:'Closing the hand',lift:'Lifting',hold:'Checking the hold',release:'Letting go to try again',
  carry:'Carrying',place:'Setting down',retreat:'Moving clear'};
/** What the vision policy is doing now, or how the finished episode went. Null for the search controller. */
export function policySummary(run:Run){
  if(run.controller!=='vision')return null;
  if(run.status==='refine'){
    if(run.progress.stage==='revalidate')return 'Checking the skill from unseen starts';
    const phase=run.progress.phase&&phases[run.progress.phase];
    return phase?`${phase}${run.progress.trial>1?` · attempt ${run.progress.trial}`:''}`:'Looking for the object';
  }
  const attempts=run.attempts?.length??0;
  if(!attempts)return 'No grasp attempted';
  const kinds=(run.recoveries??[]).map(r=>r.kind);
  const count=(kind:string)=>kinds.filter(k=>k===kind).length;
  const events=[[count('missed'),'missed'],[count('loose'),'loose'],[count('knocked'),'pushed aside'],[count('slipped'),'slipped'],[count('target_moved'),'target moved']] as const;
  return [`${attempts} grasp ${attempts===1?'attempt':'attempts'}`,...events.filter(([n])=>n).map(([n,name])=>`${n} ${name}`)].join(' · ');
}

const directions='left|right|forward|back';
/** Requests only the vision policy can run. */
export function isPlacementTask(text:string){
  return new RegExp(`^\\s*(?:(?:move|put|shift|carry)\\s+.+|(?:pick up|lift)\\s+.+\\s+and\\s+(?:put|place|set|move)\\s+it)\\s+(?:.*\\s)?(?:${directions})(?:\\s+side)?\\.?\\s*$`,'i').test(text);
}

/** What a run of several steps is doing now, in a few words. */
export function stepsSummary(run:Run){
  if(run.kind!=='steps'||!run.steps)return null;
  const done=run.steps.filter(s=>s.state==='verified').length,total=run.steps.length;
  if(run.status==='refine'){
    if(run.progress.stage==='revalidate')return `Checking new starts · ${run.revalidation.passed} of ${run.revalidation.total} passed`;
    if(run.progress.stage==='look')return 'Looking for the objects. Nothing moves until every step has been checked';
    const running=run.steps.findIndex(s=>s.state==='running');
    if(running>=0&&running+1!==run.progress.trial)return `Step ${running+1} of ${total} · checking the grasp`;
    const phase=run.progress.phase&&phases[run.progress.phase];
    return `Step ${run.progress.trial} of ${total}${phase?` · ${phase.toLowerCase()}`:''}`;
  }
  return `${done} of ${total} steps done here`;
}

export function isManipulationTask(text:string){
  return /^\s*(?:open\s+the\s+cupboard\b|pick\s+up\s+|lift\s+)/i.test(text);
}

export function goalMarkers(goals:Goal[]=[]){
  const rings:{x:number;y:number;radius:number}[]=[], regions:Rect[]=[];
  for(const goal of goals){
    if(goal.kind==='at'&&goal.xy?.length===2&&goal.xy.every(Number.isFinite)&&
        goal.tol!==undefined&&Number.isFinite(goal.tol)&&goal.tol>0){
      rings.push({x:goal.xy[0],y:goal.xy[1],radius:goal.tol});
    }
    if(goal.kind==='in_region'&&goal.rect)regions.push(goal.rect);
  }
  return {rings,regions};
}

export function taskHelp(scene:Pick<Scene,'name'|'surface'|'regions'|'obstacles'> & {objects:{name:string}[]}){
  const [west,south,east,north]=scene.surface;
  if(isOwnRoom(scene.name))return {objects:scene.objects.map(({name})=>name).join(', '),bounds:`X ${west} to ${east} m; Y ${south} to ${north} m`,
    patterns:['Pick up the A','Move the A to the left, to the right, forward or back','Open the A, for a door','Push the A d cm to the left or right','Push the A d cm forward or back','Push A to (x, y)']};
  const patterns=['Push A to (x, y)', 'Put A left or right of B by d m', 'Separate A and B by at least d m',
    'Line up A, B and C along x or y spaced d m'];
  const regions=scene.regions.map(([name])=>name==='zone'?'marked zone':name);
  if(regions.length)patterns.push('Push A into the '+regions.join(' or '));
  if(scene.obstacles.length)patterns.push(scene.name==='workshop'?'Add “past the rail”':'Add “around the obstacle”');
  return {
    objects:scene.objects.map(({name})=>name).join(', '),
    bounds:`X ${west} to ${east} m; Y ${south} to ${north} m`,
    patterns,
  };
}

export function playbackStart(time:number,end:number){
  return time>=end?0:time;
}

export const initialPlayback={time:0,playing:false,started:false,origin:0,epoch:0};
type PlaybackAction={type:'reset'|'pause'}|{type:'replay';start?:number}|{type:'resume';end:number}|
  {type:'scrub';time:number}|{type:'tick';epoch:number;elapsed:number;end:number};

export type ManipulationCamera='overview'|'close-up';
type Point=[number,number,number];
export function manipulationCamera(view:ManipulationCamera,hingeSide?:string):{eye:Point;target:Point}{
  if(view==='close-up')return {eye:[1.68,.86,1.53],target:[1.25,.86,.91]};
  const side=hingeSide==='right'?-1:1;
  return {eye:[2.08,.86+side*1.68,1.90],target:[1.29,.86,.67]};
}

/** Where to look from to see a measured door open: beside the robot, on the side of the handle. */
export function doorCamera(handle:number[],hinge:number[],robot:number[]):{eye:Point;target:Point}{
  const dx=robot[0]-handle[0],dy=robot[1]-handle[1],far=Math.hypot(dx,dy)||1,out=[dx/far,dy/far],side=[-out[1],out[0]];
  const way=(handle[0]-hinge[0])*side[0]+(handle[1]-hinge[1])*side[1]<0?-1:1;
  const at=(ahead:number,aside:number,up:number):Point=>[handle[0]+out[0]*ahead+side[0]*way*aside,handle[1]+out[1]*ahead+side[1]*way*aside,handle[2]+up];
  return {eye:at(1.15,1.75,.55),target:at(.25,0,-.12)};
}

export const initialDiscoveryPlayer={playback:initialPlayback,camera:'overview' as ManipulationCamera};
type DiscoveryPlayerAction=PlaybackAction|{type:'camera';view:ManipulationCamera};
export function updateDiscoveryPlayer(state:typeof initialDiscoveryPlayer,action:DiscoveryPlayerAction){
  return action.type==='camera'?{...state,camera:action.view}:
    action.type==='reset'?{camera:initialDiscoveryPlayer.camera,playback:updatePlayback(state.playback,action)}:
    {...state,playback:updatePlayback(state.playback,action)};
}

export function updatePlayback(state:typeof initialPlayback,action:PlaybackAction):typeof initialPlayback{
  switch(action.type){
    case 'reset': return {...initialPlayback,epoch:state.epoch+1};
    case 'pause': return {...state,playing:false,epoch:state.epoch+1};
    case 'scrub': return {...state,time:action.time,playing:false,started:true,epoch:state.epoch+1};
    case 'replay': {
      const time=action.start??0;
      return {time,origin:time,playing:true,started:true,epoch:state.epoch+1};
    }
    case 'resume': {
      const time=playbackStart(state.time,action.end);
      return {time,origin:time,playing:true,started:true,epoch:state.epoch+1};
    }
    case 'tick': {
      if(!state.playing||action.epoch!==state.epoch)return state;
      const time=Math.min(action.end,state.origin+action.elapsed);
      return {...state,time,playing:time<action.end};
    }
  }
}

export function draft(room:Room,task:string){
  return {task,id:undefined,run:null,playing:false,time:0,url:discoveryUrl(room)};
}

export function discoveryUrl(room:Room,run?:string){
  const params=new URLSearchParams({view:'discover',room});
  if(run)params.set('run',run);
  return '/?'+params;
}

export function discoveryLocation(query:string){
  const q=new URLSearchParams(query), room=q.get('room'), run=q.get('run');
  return {room:room&&isOwnRoom(room)?room:rooms.find(r=>r===room)??'kitchen',run:run&&/^[0-9a-f]{24}$/.test(run)?run:undefined};
}

export function frameIndex(frames:DiscoveryFrame[],time:number){
  if(!frames.length)return -1;
  let lo=0,hi=frames.length;
  while(lo+1<hi){
    const mid=(lo+hi)>>1;
    if(frames[mid].time<=time)lo=mid;
    else hi=mid;
  }
  return lo;
}

export function frameTime(frames:DiscoveryFrame[],index:number){
  return frames[index]?.time??0;
}

// ---- First-person camera record -------------------------------------------------------
// What the robot's own camera saw, stored every `stride` simulation frames while the policy
// decided. The feed shows the stored frame at or before the playhead, so it moves with the 3D replay.
export const visibilityStates=['visible','occluded','lost','blackout','unknown'] as const;
export type Visibility=typeof visibilityStates[number];
export const estimateStates=['tracked','coasting','unseen','lost'] as const;
export type EstimateState=typeof estimateStates[number];
export type Estimate={label:string;state:EstimateState;visiblePx:number;confidence?:number};
export type Decision={k:number;time:number;image:string;depth:string;visible:boolean;status:Visibility;
  phase?:string;reason?:string;estimates?:Estimate[]};
export type Perception={blind:boolean;blindReason?:string;maxCoastFrames?:number;firstSeen:Record<string,number>};
export type CameraBackdrop={status:string;registered_kitchen:boolean;fallback:boolean;sample_free:boolean;
  scan_file?:string|null;expected_sha256?:string|null;actual_sha256?:string|null;
  expected_bytes?:number|null;actual_bytes?:number|null;composited_frames?:number;total_frames?:number;reason?:string|null};
type BackdropRecord={room?:Room;status?:Run['status'];camera_backdrop?:CameraBackdrop;observation?:unknown};
export type CameraTrace={decisions:Decision[];stride:number;stored:number;perception?:Perception;
  camera?:{width:number;height:number;rateHz?:number;mount?:string};blind:boolean;backdrop?:CameraBackdrop};
const worst:Record<Visibility,number>={blackout:4,lost:3,occluded:2,unknown:1,visible:0};
const text:Record<Visibility,string>={visible:'Visible',occluded:'Occluded',lost:'Tracking lost',blackout:'Camera black',unknown:'No reading'};
const record=(value:unknown):Record<string,unknown>|undefined=>value&&typeof value==='object'&&!Array.isArray(value)?value as Record<string,unknown>:undefined;

function recordedBackdrop(value:unknown):CameraBackdrop|undefined{
  const b=record(value);
  if(b&&typeof b.status==='string'&&typeof b.registered_kitchen==='boolean'&&
    typeof b.fallback==='boolean'&&typeof b.sample_free==='boolean')return b as CameraBackdrop;
}

export function cameraBackdrop(run?:BackdropRecord|null):CameraBackdrop|undefined{
  return recordedBackdrop(run?.camera_backdrop)??recordedBackdrop(record(run?.observation)?.backdrop)??
    (run?.room==='kitchen'&&run.status!=='refine'?{status:'legacy_unrecorded',registered_kitchen:false,
      fallback:false,sample_free:false,reason:'Legacy run saved before camera backdrop provenance was recorded.'}:undefined);
}

export function cameraBackdropSummary(run?:BackdropRecord|null):string|undefined{
  const b=cameraBackdrop(run);
  if(!b)return;
  let label:string;
  switch(b.status){
    case 'registered_scan': label=b.registered_kitchen?'Registered Rustic kitchen scan':'Registered scan not verified in camera input';break;
    case 'missing_scan': label='Kitchen scan missing';break;
    case 'mismatched_scan': label='Kitchen scan does not match the registered sample';break;
    case 'corrupt_scan': label='Kitchen scan corrupt or unreadable';break;
    case 'synthetic_override': label='Sample-free camera test';break;
    case 'legacy_unrecorded': label='Legacy run — camera backdrop not recorded';break;
    case 'room_scan': label='Your measured room scan';break;
    case 'non_kitchen': label='Non-kitchen scene';break;
    case 'not_captured': label='No head-camera capture';break;
    default: label='Registered kitchen backdrop unverified';
  }
  return label+(b.fallback?' · simulated backdrop fallback':'')+
    (b.composited_frames!==undefined&&b.total_frames&&b.status!=='non_kitchen'?
      ` · backdrop pixels in ${b.composited_frames}/${b.total_frames} frames`:'');
}

/** Reads a run's camera record. Returns null for runs without one, so earlier archives show as before. */
export function cameraTrace(run?:Pick<Run,'id'|'camera'|'perception'>&BackdropRecord|null):CameraTrace|null{
  const source=record(run?.camera), perception=record(run?.perception);
  if(!source||!Array.isArray(source.frames)||!run?.id)return null;
  const blind=perception?.blind===true;
  const decisions:Decision[]=[];
  for(const value of source.frames){
    const f=record(value);
    if(!f||typeof f.k!=='number'||!Number.isInteger(f.k)||typeof f.t!=='number'||!Number.isFinite(f.t))continue;
    const estimates=(Array.isArray(f.estimates)?f.estimates:[]).flatMap(item=>{
      const e=record(item);
      const state=estimateStates.find(candidate=>candidate===e?.state);
      return e&&state&&typeof e.label==='string'?[{label:e.label,state,visiblePx:typeof e.visible_px==='number'?e.visible_px:0,
        confidence:typeof e.confidence==='number'?e.confidence:undefined}]:[];
    });
    const status:Visibility=f.blind===true?'lost':!estimates.length?'unknown':
      estimates.some(e=>e.state==='tracked')?'visible':'occluded';
    const missed=estimates.filter(e=>e.state!=='tracked');
    decisions.push({k:f.k,time:f.t,visible:status==='visible',status,
      image:`/api/training/discovery/${run.id}/camera/${f.k}?channel=rgb`,
      depth:`/api/training/discovery/${run.id}/camera/${f.k}?channel=depth`,
      phase:typeof f.phase==='string'?f.phase:undefined,estimates:estimates.length?estimates:undefined,
      reason:status==='lost'&&typeof perception?.blind_reason==='string'?perception.blind_reason:
        status==='occluded'?missed.map(e=>`${e.label}: ${e.state}`).join(' · '):undefined});
  }
  if(!decisions.length)return null;
  decisions.sort((a,b)=>a.time-b.time);
  const camera=record(record(run.observation)?.camera);
  const backdrop=recordedBackdrop(record(run.observation)?.backdrop)??cameraBackdrop(run);
  const firstSeen=record(perception?.first_seen_s);
  return {decisions,stride:typeof source.stride==='number'?source.stride:1,stored:typeof source.stored==='number'?source.stored:decisions.length,
    blind,backdrop,camera:camera&&typeof camera.width==='number'&&typeof camera.height==='number'?{width:camera.width,height:camera.height,
      rateHz:typeof camera.rate_hz==='number'?camera.rate_hz:undefined,mount:typeof camera.mount==='string'?camera.mount:undefined}:undefined,
    perception:perception?{blind,blindReason:typeof perception.blind_reason==='string'?perception.blind_reason:undefined,
      maxCoastFrames:typeof perception.max_coast_frames==='number'?perception.max_coast_frames:undefined,
      firstSeen:Object.fromEntries(Object.entries(firstSeen??{}).filter((pair):pair is [string,number]=>typeof pair[1]==='number'))}:undefined};
}

/** Latest stored frame at or before the playhead, or -1 before the first one. */
export function decisionAt(decisions:Decision[],time:number){
  const limit=time+1e-9;
  if(!decisions.length||limit<decisions[0].time)return -1;
  let lo=0,hi=decisions.length;
  while(lo+1<hi){
    const mid=(lo+hi)>>1;
    if(decisions[mid].time<=limit)lo=mid;
    else hi=mid;
  }
  return lo;
}

export const visibilityLabel=(status:Visibility)=>text[status];

/** Contiguous stretches of one status, with their span on the timeline. */
export function statusRuns(decisions:Decision[]):{status:Visibility;start:number;end:number;count:number}[]{
  const runs:{status:Visibility;start:number;end:number;count:number}[]=[];
  for(const d of decisions){
    const last=runs.at(-1);
    if(last&&last.status===d.status){last.end=d.time;last.count++;}
    else runs.push({status:d.status,start:d.time,end:d.time,count:1});
  }
  return runs;
}

/** `interval` is the time between stored frames, when known; an outage of a single frame lasts that long. */
export function cameraSummary(decisions:Decision[],interval?:number){
  const count=Object.fromEntries(visibilityStates.map(state=>[state,0])) as Record<Visibility,number>;
  for(const d of decisions)count[d.status]++;
  const blackouts=statusRuns(decisions).filter(run=>run.status==='blackout');
  const span=decisions.length?decisions.at(-1)!.time-decisions[0].time:0;
  const step=interval??(decisions.length>1?span/(decisions.length-1):0);
  return {...count,total:decisions.length,
    visibleFraction:decisions.length?count.visible/decisions.length:0,
    blackoutRuns:blackouts.length,
    longestBlackoutS:blackouts.reduce((long,run)=>Math.max(long,run.end-run.start+step),0),
    spanS:span};
}

const plural=(count:number,word:string)=>`${count} ${word}${count===1?'':'s'}`;
const ordinal=(n:number)=>`${n}${n%100>=11&&n%100<=13?'th':['th','st','nd','rd'][n%10]??'th'}`;

/** Camera rows for the evidence panel, in the units a person reads. */
export function cameraRows(trace:CameraTrace):[string,string][]{
  const decisions=trace.decisions;
  const backdrop=cameraBackdropSummary({camera_backdrop:trace.backdrop});
  const backdropRows:[string,string][]=backdrop?[['Camera backdrop',backdrop]]:[];
  if(!decisions.length)return backdropRows;
  const s=cameraSummary(decisions,trace.camera?.rateHz?1/trace.camera.rateHz:undefined);
  const rows:[string,string][]=[
    ...backdropRows,
    ['Sampled frames',plural(s.total,'frame')+` over ${s.spanS.toFixed(2)} s`+(trace.stride>1?` · every ${ordinal(trace.stride)} camera frame`:'')],
    ['Visible',`${Math.round(s.visibleFraction*100)}% of frames`],
    ['Occluded',plural(s.occluded,'frame')],
    ['Camera black',`${plural(s.blackout,'frame')} in ${plural(s.blackoutRuns,'outage')} · longest ${s.longestBlackoutS.toFixed(2)} s`],
    ['Tracking lost',plural(s.lost,'frame')],
  ];
  const seen=Object.entries(trace.perception?.firstSeen??{}).sort((a,b)=>a[1]-b[1]);
  if(seen.length)rows.push(['First seen',seen.map(([label,at])=>`${label} at ${at.toFixed(2)} s`).join(' · ')]);
  if(trace.perception?.maxCoastFrames!==undefined)rows.push(['Coasting limit',`${trace.perception.maxCoastFrames} frames without sight`]);
  return rows;
}

/** At most `max` cells for the status strip. Each cell covers a stretch of frames and shows its worst status. */
export function statusBuckets(decisions:Decision[],max=120){
  if(decisions.length<=max)return decisions.map(d=>({status:d.status,start:d.time,end:d.time,count:1}));
  const buckets:{status:Visibility;start:number;end:number;count:number}[]=[];
  const size=decisions.length/max;
  for(let i=0;i<max;i++){
    const slice=decisions.slice(Math.floor(i*size),Math.max(Math.floor(i*size)+1,Math.floor((i+1)*size)));
    buckets.push({start:slice[0].time,end:slice.at(-1)!.time,count:slice.length,
      status:slice.reduce((worstSoFar,d)=>worst[d.status]>worst[worstSoFar]?d.status:worstSoFar,'visible' as Visibility)});
  }
  return buckets;
}
