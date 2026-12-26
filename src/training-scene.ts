import type { KitchenMap, kitchenLayer } from './training-kitchen';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { ArticulatedRobot, loadRobotModel } from './robot-model';
import type { RobotId } from './replay';
import type { ScanSource } from './scan-source';
import type { scanLayer } from './training-scan';
import { parseSkill, sampleSkill, toThreeQuaternion, type Skill, type SkillFrame, type SkillGeom } from './skill-player';

export type Frame = {
  path?:number[][];
  base: number[]; object: number[]; joints: Record<string, number>; goal: number[];
  xy?:number[]; destination?:string; targetXY?:number[]; action?: string; completed?: {action:string}[]; time: number; error: number; phase: string; contact: boolean;
};

/** All positions are in the robot's local frame, in metres. */
export type RoomPreview = {
  goals?:Record<string,number[]>; path?:number[][]; origin:number[]; yaw:number;
  name:string; revision:string; example:string; targets:Record<string,number>;
  boxes:[number,number,number,number,number,number,'wall'|'obstacle'|'unknown'][];
};
export type SkillPlayback={
  playing:boolean; rate:number;
  /** Changing it restarts a finished or running replay from the first recorded frame. */
  restart?:number;
  onTick?:(time:number, phase:string, playing:boolean)=>void;
  /** 'model' poses the loaded G1 from recorded meshes; 'proxy' is a primitive-only rig with no robot mesh. */
  onMode?:(mode:'model'|'proxy')=>void;
};

function pose(node: THREE.Object3D, values: number[]) {
  node.position.fromArray(values);
  node.quaternion.set(values[4], values[5], values[6], values[3]);
}


export function trainingScene(host: HTMLElement, robot: RobotId, prop: string, fail: (message:string)=>void,
                              map?:KitchenMap, room?:RoomPreview, source?:ScanSource, scanFailed?:()=>void) {
  const arm = robot === 'stretch';
  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#e7e5e0');
  if(!map && !room) scene.fog = new THREE.Fog('#e7e5e0', 3.7, 7);
  const view = new THREE.WebGLRenderer({antialias:!map&&!source});
  view.setPixelRatio(Math.min(devicePixelRatio, map?1.25:1.5));
  view.shadowMap.enabled = !map;
  view.shadowMap.type = THREE.PCFSoftShadowMap;
  host.appendChild(view.domElement);
  const camera = new THREE.PerspectiveCamera(map?(arm?44:49):36,1,.02,40);
  camera.up.set(0,0,1);
  const controls = new OrbitControls(camera,view.domElement);
  controls.maxPolarAngle = Math.PI*.49;
  controls.minDistance = .45;
  controls.maxDistance = 5;
  const zone=new THREE.Group();
  scene.add(zone);
  if(map){
    zone.position.set(map.origin[0],map.origin[1],0);
    zone.rotation.z=map.yaw;
    controls.maxDistance=8;
  }
  let locationY=map?.origin[1]??0;
  let inspecting=false;
  const bounds=new THREE.Box3();
  const stops=new Map<string,THREE.Mesh<THREE.RingGeometry, THREE.MeshBasicMaterial>>();
  function reset() {
    inspecting=false;
    if(room){
      const size=bounds.getSize(new THREE.Vector3());
      bounds.getCenter(controls.target);
      controls.target.z=.35;
      const aspect=host.clientWidth/Math.max(1,host.clientHeight);
      const distance=2.1*Math.max(size.x/Math.max(.5,aspect),size.y,2.5);
      controls.maxDistance=distance*2;
      camera.far=controls.maxDistance*2;
      camera.updateProjectionMatrix();
      camera.position.copy(controls.target).add(new THREE.Vector3(.22,-.68,.93).normalize().multiplyScalar(distance));
    } else if(map){
      if(arm){
        camera.position.set(2.61,-.88,1.76);
        controls.target.set(1.52,.46,.75);
      }else{
        controls.target.set(2.02,locationY+.55,robot==='g1'?.68:.43);
        camera.position.copy(controls.target).add(new THREE.Vector3(.43,-2.01,1.37));
      }
    } else if (arm) {
      camera.position.set(2.24,-1.65,1.84);
      controls.target.set(0,-.47,.69);
    } else {
      camera.position.set(1.95,-2.85,robot==='g1'?1.70:1.32);
      controls.target.set(.7,0,robot==='g1'?.53:.2);
    }
    controls.update();
  }
  let redraw=0;
  let disposed=false;
  function invalidate() {
    if(!disposed&&!redraw) redraw=requestAnimationFrame(()=>{redraw=0;view.render(scene,camera);});
  }
  controls.addEventListener('change',invalidate);
  const resize = new ResizeObserver(()=>{
    const w=host.clientWidth, h=host.clientHeight;
    if (!w || !h) return;
    camera.aspect=w/h;
    camera.updateProjectionMatrix();
    view.setSize(w,h); invalidate();
  });
  resize.observe(host);
  const light = new THREE.DirectionalLight(0xfff5e4,2.3);
  light.position.set(1.6,-2,4);
  light.castShadow = true;
  light.shadow.mapSize.set(1024,1024);
  Object.assign(light.shadow.camera,{left:-2,right:2.5,top:2,bottom:-2,near:.1,far:10});
  light.shadow.normalBias=.002;
  scene.add(light,new THREE.HemisphereLight(0xffffff,0xbccbc3,1.95));
  function block(w:number,d:number,h:number,x:number,y:number,z:number,color:string) {
    const mesh=new THREE.Mesh(new THREE.BoxGeometry(w,d,h),new THREE.MeshStandardMaterial({color}));
    mesh.position.set(x,y,z);
    mesh.castShadow=mesh.receiveShadow=true;
    scene.add(mesh);
    return mesh;
  }
  let kitchen:ReturnType<typeof kitchenLayer>|undefined;
  // ---- Recorded autonomous skill: a native MuJoCo trajectory replayed in kitchen world XYZ ----
  let skill:Skill|null=null, skillKey='', skillFrame:SkillFrame|null=null, skillOn=false, skillBowl=false;
  let playback:SkillPlayback={playing:false,rate:1};
  let play:{time:number;raf:number;stamp:number}|null=null, running=false, restart=0;
  let robotMode:'model'|'proxy'|null=null;
  let actors:THREE.Group|undefined, landing:THREE.Mesh|undefined, focusPoint:THREE.Vector3|undefined;
  let landingEnabled=false, regularMarker=false;
  const bodies=new Map<string,THREE.Object3D>(), depths=new Map<THREE.Object3D,number>();
  type Match={node:THREE.Object3D;child?:THREE.Object3D;bodyPose?:true};
  const actorPool:THREE.Mesh[]=[], shapes=new Map<string,THREE.BufferGeometry>();
  const matrix=new THREE.Matrix4(), rotation=new THREE.Quaternion();
  // Three's cylinder and capsule run along Y; MuJoCo's run along Z.
  const zAxis=new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1,0,0),Math.PI/2);
  const offset=new THREE.Vector3(.24,-1.17,1.28);
  /** Kitchen world XYZ → a parent's local position and quaternion (MuJoCo w,x,y,z). */
  function localize(parent:THREE.Object3D,pos:number[],q:number[]) {
    parent.updateWorldMatrix(true,false);
    const place=new THREE.Vector3().fromArray(pos).applyMatrix4(matrix.copy(parent.matrixWorld).invert());
    const turn=new THREE.Quaternion().set(...toThreeQuaternion(q)).premultiply(parent.getWorldQuaternion(rotation).invert());
    return {place,turn};
  }
  // Model mesh nodes are named "<body>/geom<n>"; the rig's link bodies drop the "_link" suffix.
  const meshNodes=new Map<string,THREE.Object3D>(), parts=new Map<THREE.Object3D,THREE.Object3D[]>();
  const bodyAlias: [RegExp,string][]=[[/^torso(_link)?_|^(logo|head)_link/,'torso_link']];
  function indexBodies() {
    bodies.clear();bodyLookup.clear();depths.clear();meshNodes.clear();parts.clear();
    if(!model)return;
    for(const name of Object.keys(model.meta.bodies)){
      const node=model.root.getObjectByName(name);
      if(!node)continue;
      bodies.set(name,node);
      let depth=0;for(let p=node.parent;p&&p!==model.root;p=p.parent)depth++;
      depths.set(node,depth);
      const children=node.children.filter(c=>(c as THREE.Mesh).isMesh&&c.name.includes('/'));
      parts.set(node,children);
      for(const child of children)if(!meshNodes.has(child.name.split('/')[0].toLowerCase()))meshNodes.set(child.name.split('/')[0].toLowerCase(),child);
    }
  }
  /** Normalised recorded mesh name: no namespace, file extension or visual suffix. */
  const meshName=(mesh:string)=>mesh.split('/').pop()!.toLowerCase().replace(/\.(stl|obj|glb|dae)$/,'').replace(/_(vis|visual|collision|col|geom)$/,'');
  /**
   * An exact body pose is already in the link frame, without a mesh home offset.
   * Legacy recordings may instead name an individual geom.
   */
  const bodyLookup=new Map<string,Match|null>();
  function bodyFor(mesh:string|undefined):Match|null {
    if(!mesh)return null;
    if(bodyLookup.has(mesh))return bodyLookup.get(mesh)!;
    let found:Match|null=null;
    const name=meshName(mesh);
    const exact=bodies.get(mesh)??(robot==='g1'&&mesh===name&&name.endsWith('_link')?bodies.get(name.slice(0,-5)):undefined);
    if(exact)found={node:exact,bodyPose:true};
    else if(meshNodes.has(name))found={node:meshNodes.get(name)!};
    else{
      let body=bodyAlias.find(([pattern])=>pattern.test(name))?.[1];
      if(!body)for(const key of [...bodies.keys()].sort((a,b)=>b.length-a.length))
        if(name===key||name.startsWith(key+'_')||(key.startsWith(name)&&name.length>=5)){body=key;break;}
      if(body&&bodies.has(body)){
        const node=bodies.get(body)!,children=parts.get(node)??[];
        // Several rig meshes can share one model body (the torso). The rig lists them in file
        // order and the model in geom order, so pair them by order of first appearance.
        const order=assigned.get(node)??assigned.set(node,new Set<string>()).get(node)!;
        order.add(mesh);
        const unique=[...order].map(meshName);
        found={node,child:children[Math.min(unique.indexOf(name),children.length-1)]};
      }
    }
    bodyLookup.set(mesh,found);return found;
  }
  const assigned=new Map<THREE.Object3D,Set<string>>();
  const telescoping=(g:SkillGeom)=>g.name==='tool_sleeve'||g.name==='tool_rail';
  const shapeKey=(g:SkillGeom)=>telescoping(g)?`${g.name}:${g.size[0]}`:g.type+':'+g.size.join(',');
  function shape(g:SkillGeom) {
    const s=g.size??[],r=Math.abs(s[0]??.03),h=Math.abs(s[1]??.03);
    const geometry=g.type==='sphere'?new THREE.SphereGeometry(r,20,14)
      :g.type==='capsule'?new THREE.CapsuleGeometry(r,telescoping(g)?1:2*h,6,14)
      :g.type==='cylinder'?new THREE.CylinderGeometry(r,r,2*h,24)
      :g.type==='box'?new THREE.BoxGeometry(2*Math.abs(s[0]??.03),2*Math.abs(s[1]??.03),2*Math.abs(s[2]??.03))
      :g.type==='ellipsoid'?new THREE.SphereGeometry(1,20,14).scale(r,h,Math.abs(s[2]??r))
      :new THREE.SphereGeometry(.025,12,8);
    shapes.set(shapeKey(g),geometry);
    return geometry;
  }
  /** Geoms that are not part of the G1 model: augmented gripper, bowl support and other simulator bodies. */
  function drawProps(geoms:SkillGeom[]) {
    if(!actors){actors=new THREE.Group();zone.add(actors);}
    actors.visible=true;
    for(let i=0;i<geoms.length;i++){
      let mesh=actorPool[i];
      if(!mesh){mesh=new THREE.Mesh(undefined,new THREE.MeshStandardMaterial({roughness:.6}));actorPool.push(mesh);actors.add(mesh);}
      const g=geoms[i],[r,gr,b,a]=g.rgba,scale=Math.max(r??0,gr??0,b??0)>1?1/255:1;
      mesh.geometry=shapes.get(shapeKey(g))??shape(g);
      const r0=g.size[0]??.03;
      mesh.scale.set(1,telescoping(g)?2*((g.size[1]??.03)+r0)/(1+2*r0):1,1);
      const material=mesh.material as THREE.MeshStandardMaterial;
      material.color.setRGB((r??.75)*scale,(gr??.75)*scale,(b??.75)*scale);
      material.opacity=a??1;material.transparent=material.opacity<.999;
      mesh.castShadow=true;mesh.visible=true;
      const {place,turn}=localize(actors,g.pos,g.quat);
      mesh.position.copy(place);mesh.quaternion.copy(turn);
      if(g.type==='capsule'||g.type==='cylinder')mesh.quaternion.multiply(zAxis);
    }
    for(let i=geoms.length;i<actorPool.length;i++)actorPool[i].visible=false;
  }
  /** Recorded geoms worth drawing: not the floor, and not fully transparent contact proxies. */
  const drawable=(g:SkillGeom)=>g.type!=='plane'&&(g.rgba?.[3]??1)>.01;
  /** Kitchen world pose of a recorded geom, composed with a model mesh's home offset when given. */
  function geomPose(g:SkillGeom, child?:THREE.Object3D) {
    const {place,turn}=localize(scene,g.pos,g.quat);
    if(!child)return {place,turn};
    child.updateMatrix();
    const home=new THREE.Matrix4().copy(child.matrix).invert();
    const world=new THREE.Matrix4().compose(place,turn,new THREE.Vector3(1,1,1)).multiply(home);
    return {place:new THREE.Vector3().setFromMatrixPosition(world),turn:new THREE.Quaternion().setFromRotationMatrix(world)};
  }
  function applySkill(f:SkillFrame) {
    skillFrame=f;
    const posed:{node:THREE.Object3D;rank:number;apply:()=>void}[]=[], props:SkillGeom[]=[];
    let bowl:SkillGeom|undefined;
    const done=new Set<THREE.Object3D>();
    const bodyRecording=robot==='g1'&&(f.geoms??[]).some(g=>g.type==='mesh'&&g.mesh==='pelvis'&&!g.name);
    // Primitive-only frames describe a proxy rig: no recorded mesh belongs to the loaded G1.
    const meshes=(f.geoms??[]).filter(g=>g.type==='mesh'&&bodyFor(g.mesh||g.name));
    const mode=bodyRecording||meshes.length?'model':(f.geoms??[]).some(drawable)?'proxy':'model';
    if(model)model.root.visible=mode==='model';
    if(mode!==robotMode){robotMode=mode;playback.onMode?.(mode);}
    for(const g of f.geoms??[]){
      const label=(g.mesh??'')+' '+(g.name??'');
      if(/bowl/i.test(label)){if(/visual/i.test(label)||!bowl)bowl=g;continue;}
      // Contact proxies, the floor and the second copy of each rig link are not drawn.
      if(g.type==='plane'||/^proxy_|floor/i.test(g.name??'')||(g.rgba?.[3]??1)<=.01)continue;
      const match=g.type==='mesh'?bodyFor(g.mesh||g.name):null;
      if(match?.bodyPose){
        if(done.has(match.node))continue;
        const node=match.node;
        done.add(node);
        posed.push({node,rank:depths.get(node)??0,apply(){
          const {place,turn}=localize(node.parent!,g.pos,g.quat);
          node.position.copy(place);node.quaternion.copy(turn);
        }});
      } else if(match&&!bodyRecording){
        // The rig draws each link mesh twice (group 1 and default); the first one wins.
        if(done.has(match.node))continue;
        done.add(match.node);
        const world=geomPose(g,match.child), node=match.node;
        posed.push({node,rank:depths.get(match.child?.parent??node)??0,apply(){
          node.parent!.updateWorldMatrix(true,false);
          node.position.copy(world.place).applyMatrix4(matrix.copy(node.parent!.matrixWorld).invert());
          node.quaternion.copy(world.turn).premultiply(node.parent!.getWorldQuaternion(rotation).invert());
        }});
      }
      // A mesh the model does not carry (logo, head) cannot be drawn; primitives such as the gripper can.
      else if(g.type!=='mesh'&&(!bodyRecording||g.name?.startsWith('tool_')))props.push(g);
    }
    // Ancestors first, so each local pose is solved against an up-to-date parent.
    posed.sort((a,b)=>a.rank-b.rank);
    for(const item of posed)item.apply();
    drawProps(props);
    if(landing)landing.visible=landingEnabled&&f.phase.toLowerCase()!=='carry';
    if(object){
      object.visible=true;
      const {place,turn}=localize(zone,bowl?.pos??f.bowl,bowl?.quat??f.quat);
      object.position.copy(place);object.quaternion.copy(turn);
    }
    invalidate();
  }
  function stop() {
    running=false;
    if(play?.raf)cancelAnimationFrame(play.raf);
    if(play)play.raf=0;
  }
  function start() {
    if(running)return;
    running=true;
    const clock=play!;
    const step=(stamp:number)=>{
      if(!running||!skill||!play||clock!==play)return;
      clock.raf=requestAnimationFrame(step);
      const dt=clock.stamp?Math.min(.1,(stamp-clock.stamp)/1000):0;clock.stamp=stamp;
      clock.time+=dt*playback.rate;
      const f=sampleSkill(skill.frames,play.time)!;
      applySkill(f);
      follow(f,clock.time>=skill.frames[skill.frames.length-1].time?0:dt);
      if(clock.time>=skill.frames[skill.frames.length-1].time){ // the recording ended
        clock.time=f.time;stop();
        playback.onTick?.(f.time,f.phase,false);
      } else playback.onTick?.(f.time,f.phase,true);
    };
    clock.raf=requestAnimationFrame(step);
  }
  /** Keeps the counter or the carried bowl centred while leaving the user's orbit angle alone. */
  function follow(f:SkillFrame,dt:number) {
    if(!skill)return;
    if(!focusPoint){skillView('bowl');return;}
    const start=skill.frames[0].bowl,end=skill.frames[skill.frames.length-1].bowl;
    const near=(a:number[])=>Math.hypot(f.bowl[0]-a[0],f.bowl[1]-a[1]);
    // Follow the carried bowl until placement, then orbit the cooktop target.
    const lifted=f.bowl[2]>start[2]+.04,ds=near(start),de=near(end);
    const placing=/^(place|unclamp|release|retreat|settle)$/.test(f.phase);
    const want=placing?new THREE.Vector3().fromArray(skill.target):
      new THREE.Vector3().fromArray(lifted?f.bowl:ds<=de?start:end).add(new THREE.Vector3(0,0,.1));
    const move=want.sub(focusPoint).multiplyScalar(dt?Math.min(1,dt*5):1);
    camera.position.add(move);controls.target.add(move);focusPoint.add(move);controls.update();
  }
  function setSkill(next:Skill|null, mode:SkillPlayback) {
    playback=mode;
    const wasOn=skillOn;skillOn=!!next;
    if(!next){
      if(wasOn){
        stop();
        if(skillBowl&&object)object.visible=false;
        if(actors)actors.visible=false;
        if(landing)landing.visible=false;
        marker.visible=regularMarker;
        focusPoint=undefined;
        // The stock G1 returns in place of a proxy rig; nothing recorded is left in the scene.
        if(model)model.root.visible=true;
        skill=null;skillKey='';skillFrame=null;play=null;
        robotMode=null;playback.onMode?.('model');
        kitchen?.setSkillMask(false);
        update(frame);
      }
      return;
    }
    const last=next.frames[next.frames.length-1];
    const key=[next.frames.length,last.time,...next.target,...next.frames[0].bowl,...last.bowl].join(':');
    if(key!==skillKey){
      skillKey=key;skill=next;
      const from=next.frames[0].bowl, far=Math.hypot(last.bowl[0]-from[0],last.bowl[1]-from[1])>.15;
      landingEnabled=far;
      if(far){
        if(!landing){
          landing=new THREE.Mesh(new THREE.RingGeometry(.12,.145,64),
            new THREE.MeshBasicMaterial({color:0xffcf63,depthTest:false,side:THREE.DoubleSide,transparent:true}));
          landing.renderOrder=100;scene.add(landing);
        }
        landing.position.fromArray(last.bowl).z-=.03;landing.visible=false;
      } else if(landing)landing.visible=false;
    }
    if(!wasOn){
      regularMarker=marker.visible;marker.visible=false;
      // The recorded poses drive the G1. Unrecorded joints return to the exported home pose.
      if(model)for(const body of Object.values(model.meta.bodies))if(body.joint)model.set(body.joint.name,body.joint.home);
      indexBodies();
      kitchen?.setSkillMask(true);
      if(!object&&map){
        skillBowl=true;
        // Same SimReady bowl the practice area uses, in place of the masked scan bowl.
        new GLTFLoader().loadAsync('/api/training/asset/'+prop).then(gltf=>{
          if(disposed)return;
          object=gltf.scene;
          object.traverse(node=>{if(node instanceof THREE.Mesh)node.castShadow=true;});
          zone.add(object);
          if(skillFrame)applySkill(skillFrame);
        }).catch(()=>{if(!disposed&&!skill)fail('Start the local training service to load the bowl.');});
      }
      skillView('bowl');
    }
    if(mode.restart!==restart){restart=mode.restart??0;play={time:0,raf:0,stamp:0} as {time:number;raf:number;stamp:number};}
    if(mode.playing){
      if(!play)play={time:0,raf:0,stamp:0};
      start();
    } else {
      stop();
      const f=sampleSkill(next.frames,play?.time??last.time)??last;
      applySkill(f);
      if(!wasOn&&f.time===last.time)skillView('oven');
    }
  }
  /** Framed views for the two moments that matter: the pick-up and the oven landing. */
  function skillView(which:'bowl'|'oven') {
    if(!skill)return;
    const point=which==='oven'?new THREE.Vector3().fromArray(skill.target):
      new THREE.Vector3().fromArray(skill.frames[0].bowl).add(new THREE.Vector3(0,0,.1));
    focusPoint=point;
    controls.target.copy(point);
    camera.position.copy(point).add(offset);
    controls.update();invalidate();
  }
  let scan:ReturnType<typeof scanLayer>|undefined, showScan=true, loaded=false;
  const kitchenMap=map;
  const loadKitchen=()=>import('./training-kitchen').then(({kitchenLayer})=>{
    if(disposed||!kitchenMap)return;
    kitchen=kitchenLayer(scene,view,kitchenMap,arm,invalidate,fail);
    kitchen.highlight(highlighted);
    kitchen.setSkillMask(skillOn);
  }).catch(()=>{if(!disposed)fail('The kitchen renderer could not load. Refresh to retry.');});
  const physics:THREE.Object3D[]=[];
  const line=new THREE.Line(new THREE.BufferGeometry(),new THREE.LineBasicMaterial({
    color:0x09865e,transparent:true,depthTest:false,depthWrite:false}));
  line.renderOrder=90;
  scene.add(line);
  function drawPath(points?:number[][]){
    line.visible=!!points?.length;
    if(!points?.length)return;
    line.geometry.dispose();
    line.geometry=new THREE.BufferGeometry().setFromPoints(points.map(([x,y])=>new THREE.Vector3(x,y,.035)));
    view.domElement.dataset.waypoints=String(points.length);
  }
  function setScan(enabled:boolean){
    showScan=enabled;
    const visible=loaded&&enabled;
    scan?.show(visible);
    for(const mesh of physics)mesh.visible=!visible;
    if(source)view.domElement.dataset.scan=loaded?(visible?'ready':'physics'):'loading';
    line.material.color.setHex(visible?0xffce52:0x09865e);
    invalidate();
  }
  let highlighted='bowl';
  if(map) void loadKitchen();
  if (!map) {
  if(room){
    for(const [x,y,w,d,h,yaw,kind] of room.boxes){
      const mesh=block(w,d,h,x,y,h/2,{wall:'#547065',obstacle:'#486657',unknown:'#da8b32'}[kind]);
      mesh.rotation.z=yaw;
      physics.push(mesh);
      bounds.expandByObject(mesh);
      if(kind!=='obstacle'){
        mesh.castShadow=false;
        Object.assign(mesh.material,{transparent:true,opacity:kind==='wall'?.16:.4,depthWrite:false});
        const edge=new THREE.LineSegments(new THREE.EdgesGeometry(mesh.geometry),
          new THREE.LineBasicMaterial({color:kind==='wall'?0x738f82:0xa75d11,transparent:true,opacity:.6}));
        mesh.add(edge);
      }
    }
    for(const [name,x] of Object.entries(room.targets)){
      const ring=new THREE.Mesh(new THREE.RingGeometry(.105,.123,64),new THREE.MeshBasicMaterial({color:0x306653}));
      const [gx,gy]=room.goals?.[name]??[x,0];
      ring.position.set(gx,gy,.015);
      if(source){ring.material.transparent=true;ring.material.depthTest=false;ring.renderOrder=92;}
      stops.set(name,ring);
      zone.add(ring);
      bounds.expandByPoint(ring.position);
    }
    view.domElement.dataset.room=room.revision;
  }
  const center=bounds.getCenter(new THREE.Vector3());
  const extent=room?Math.ceil(bounds.getSize(new THREE.Vector3()).length()+2):12;
  physics.push(block(room?extent:30,room?extent:30,.02,center.x,center.y,-.012,'#cbd9d1'));
  const grid=new THREE.GridHelper(extent,Math.min(256,extent*4),0xa9aaac,0xc3c4c2);
  grid.position.set(center.x,center.y,0);
  grid.rotation.x=Math.PI/2;
  scene.add(grid);
  physics.push(grid);
  if (arm) {
    block(.8,.72,.05,0,-.76,.645,'#e1c6a1');
    for (const x of [-.35,.35]) for (const y of [-.46,-1.06]) block(.045,.045,.62,x,y,.31,'#93795c');
  }
  }
  drawPath(room?.path);
  if(room&&source){
    const ready=(ok:boolean)=>{
      if(disposed)return;
      loaded=ok;
      setScan(showScan);
      if(!ok){
        view.domElement.dataset.scan='failed';
        scanFailed?.();
      }
    };
    void import('./training-scan').then(({scanLayer})=>{
      if(!disposed)scan=scanLayer(scene,view,room,source,bounds,invalidate,ready);
    }).catch(()=>ready(false));
  }
  reset();
  const marker=new THREE.Mesh(new THREE.RingGeometry(arm?.082:.13,arm?.093:.15,80),
    new THREE.MeshBasicMaterial({color:map?0x5ffabf:0x087554,side:THREE.DoubleSide,transparent:!!map,depthTest:true}));
  marker.position.set(arm?-.021:1,arm?-.74:0,arm?.672:.003);
  marker.renderOrder=99;
  marker.visible=!map&&!room;
  zone.add(marker);
  let frame:Frame|null=null, model:ArticulatedRobot|undefined;
  let base:THREE.Object3D|undefined, object:THREE.Object3D|undefined;
  let rest:{position:THREE.Vector3;rotation:THREE.Quaternion}|undefined;
  /** A navigation frame drives the robot, the object and the marker. Skill frames never do. */
  const navigation=(f:Frame|null|undefined):f is Frame=>!!f&&Array.isArray(f.base)&&f.base.length>=7&&!!f.joints&&Array.isArray(f.goal)&&Array.isArray(f.object);
  function update(f:Frame|null) {
    invalidate();
    if(skillOn){frame=f;return;}
    frame=f;
    // A recorded skill frame reached this path before playback started: hold the last navigation pose.
    if(f&&!navigation(f))return;
    if(room?.goals)drawPath(f?.path??room.path);
    if (!f) {
      marker.visible=!map&&!room;
      if(base && rest && model){
        base.position.copy(rest.position);base.quaternion.copy(rest.rotation);
        for(const body of Object.values(model.meta.bodies)) if(body.joint)model.set(body.joint.name,body.joint.home);
      }
      if(object){
        object.position.set(arm?-.021:1.55,arm?-.56:0,arm?(map?.table??.67)+.031:.033);
        object.quaternion.identity();
      }
      if(map && locationY!==map.origin[1]){
        locationY=map.origin[1];zone.position.z=0;reset();
      }
      return;
    }
    if(map && f.xy){
      if(inspecting)reset();
      if(!arm){
        const dy=f.xy[1]-locationY;
        controls.target.y+=dy; camera.position.y+=dy; locationY=f.xy[1];
        controls.update();
        zone.position.z=map.plane[0]*f.xy[0]+map.plane[1]*f.xy[1]+map.plane[2];
      }
      highlight(f.destination??'bowl');
    }
    marker.visible=true;
    if (base && model) {
      pose(base,f.base);
      for (const [key,val] of Object.entries(f.joints)) model.set(key,val);
    }
    if (object) pose(object,f.object);
    const height=map && !arm && f.targetXY?
      map.plane[0]*f.targetXY[0]+map.plane[1]*f.targetXY[1]+map.plane[2]-zone.position.z+.012:.003;
    marker.position.set(f.goal[0],f.goal[1],arm?(map?.table??.67)+.002:height);
  }
  loadRobotModel(robot).then(({scene:original,meta})=>{
    if (disposed) return;
    const body=original.clone(true);
    const root=body.getObjectByName('robot')!;
    root.quaternion.identity();
    root.position.set(0,0,0);
    base=body.getObjectByName(({stretch:'base_link',go2:'base',g1:'pelvis'})[robot])!;
    rest={position:base.position.clone(),rotation:base.quaternion.clone()};
    body.traverse(node=>{if(node instanceof THREE.Mesh) node.castShadow=true;});
    model=new ArticulatedRobot(body,meta);
    zone.add(body);
    update(frame);
    indexBodies();
    if(skillFrame)applySkill(skillFrame);
  }).catch(()=>{if(!disposed)fail('The robot mesh could not load. Refresh to retry.');});
  if(!room && (!map || arm)) new GLTFLoader().loadAsync('/api/training/asset/'+prop).then(gltf=>{
    if (disposed) return;
    object=gltf.scene;
    object.position.set(arm?-.021:1.55,arm?-.56:0,arm?(map?.table??.67)+.031:.033);
    object.traverse(node=>{if(node instanceof THREE.Mesh) node.castShadow=true;});
    zone.add(object);
    update(frame);
  }).catch(()=>{if(!disposed)fail('Start the local training service to load the object.');});
  invalidate();
  function highlight(name:string){
    highlighted=name;
    kitchen?.highlight(name);
    for(const [stop,ring] of stops){
      ring.material.color.setHex(stop===name?0xf2a937:0x306653);
      ring.scale.setScalar(stop===name?1.32:1);
    }
    invalidate();
  }
  function inspect(name:string){
    if(room && stops.has(name)){
      const [x,y]=room.goals?.[name]??[room.targets[name],0];
      controls.target.set(x,y,.32);
      camera.position.copy(controls.target).add(new THREE.Vector3(.6,-2.6,2.7));
      controls.update();
      highlight(name);
      return;
    }
    if(!map?.items[name])return;
    inspecting=true;
    const pos=new THREE.Vector3().fromArray(map.items[name].position);
    controls.target.copy(pos);
    camera.position.copy(pos).add(new THREE.Vector3(pos.x<2?1.05:-1.05,-.62,.68));
    highlight(name);controls.update();invalidate();
  }
  return {update,reset,inspect,highlight,setScan,setSkill,skillView,dispose(){
    cancelAnimationFrame(play?.raf??0);
    kitchen?.dispose();
    disposed=true;
    scan?.dispose();
    resize.disconnect();
    controls.dispose();
    cancelAnimationFrame(redraw);
    scene.traverse(node=>{
      if ((node instanceof THREE.Mesh || node instanceof THREE.Line) && !node.userData.shared) {
        node.geometry.dispose();
        for (const mat of [node.material].flat()) { mat.map?.dispose(); mat.dispose(); }
      }
    });
    light.shadow.dispose();
    view.dispose();
    view.domElement.remove();
  }};
}
