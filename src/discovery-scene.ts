import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { loadRobotModel } from './robot-model';
import { kitchenLayer, type KitchenMap, type SplatClearBox } from './training-kitchen';
import { ownRoomLayer } from './discovery-room';
import { discoveryPose, goalMarkers, ownScene, doorCamera, type MeasuredProp, manipulationCamera, type AssetProp, type DiscoveryFrame, type Goal, type ManipulationCamera, type Pose, type Prop, type Rect, type Scene } from './discovery-player';

function clearBox([west,south,east,north]:Rect,low:number,high:number):SplatClearBox{
  return {center:[(west+east)/2,(south+north)/2,(low+high)/2],half:[(east-west)/2,(north-south)/2,(high-low)/2]};
}

export function discoveryScene(host:HTMLElement,data:Scene,fail:(message:string)=>void,manipulating=false,onContextLost?:(lost:boolean)=>void){
  const scene=new THREE.Scene(), view=new THREE.WebGLRenderer({antialias:true});
  let disposed=false, queued=0, latest:DiscoveryFrame|undefined, kitchen:ReturnType<typeof kitchenLayer>|undefined;
  const camera=new THREE.PerspectiveCamera(45,1,.02,20);
  camera.up.set(0,0,1);
  const own=ownScene(data);
  const [x,y,xx,yy]=data.surface, cx=(x+xx)/2, cy=(y+yy)/2;
  const controls=new OrbitControls(camera,view.domElement);
  controls.target.set(data.name==='kitchen'||own?cx:cx+.25,cy,data.height+.08);
  if(manipulating){
    const {eye,target}=manipulationCamera('overview');
    controls.target.set(...target);camera.position.set(...eye);
  }else if(own)camera.position.set(cx+.75,cy-1.15,data.height+.95);
  else if(data.name==='kitchen')camera.position.set(cx+.55,cy-1.12,data.height+1.6);
  else camera.position.set(cx-.72,cy-1.68,data.height+1.52);
  controls.maxPolarAngle=Math.PI*.49;
  controls.minDistance=.50;controls.maxDistance=3.5;
  controls.update();
  scene.background=new THREE.Color('#e6e7e6');
  const sky=new THREE.HemisphereLight('#ffffff','#a69a92',2.1), sun=new THREE.DirectionalLight('#ffefcf',2.1);
  sun.position.set(cx-1,cy-.4,4);scene.add(sky,sun);
  view.setPixelRatio(Math.min(devicePixelRatio,1.5));host.appendChild(view.domElement);
  view.domElement.setAttribute('aria-label','Recorded G1 and tabletop object poses');
  const invalidate=()=>{
    if(!disposed&&!queued)queued=requestAnimationFrame(()=>{queued=0;view.render(scene,camera);});
  };
  controls.addEventListener('change',invalidate);
  // A paused replay has no animation loop to redraw after the GPU context returns.
  const lost=()=>onContextLost?.(true);
  const restored=()=>{onContextLost?.(false);invalidate();};
  view.domElement.addEventListener('webglcontextlost',lost);
  view.domElement.addEventListener('webglcontextrestored',restored);
  function setCamera(view:ManipulationCamera,hingeSide?:string){
    const {eye,target}=manipulationCamera(view,hingeSide);
    controls.target.set(...target);camera.position.set(...eye);controls.update();invalidate();
  }
  const observer=new ResizeObserver(()=>{
    if(!host.clientWidth||!host.clientHeight)return;
    camera.aspect=host.clientWidth/host.clientHeight;
    camera.fov=THREE.MathUtils.radToDeg(2*Math.atan(Math.tan(Math.PI/8)/Math.min(1,camera.aspect)));
    camera.updateProjectionMatrix();
    view.setSize(host.clientWidth,host.clientHeight);invalidate();
  });
  observer.observe(host);
  const localMeshes:THREE.Mesh[]=[];
  function box(rect:Rect,low:number,high:number,color:string){
    const [a,b,c,d]=rect;
    const mesh=new THREE.Mesh(new THREE.BoxGeometry(c-a,d-b,high-low),
      new THREE.MeshStandardMaterial({color,roughness:.75}));
    mesh.position.set((a+c)/2,(b+d)/2,(low+high)/2);
    scene.add(mesh);localMeshes.push(mesh);
  }
  const shell=own&&ownRoomLayer(scene,view,own,invalidate,fail);
  if(data.name!=='kitchen'&&!own)box([x-.9,y-.9,xx+.9,yy+.9],-.09,-.01,data.name==='workshop'?'#716e62':'#dbc9e8');
  if(!manipulating&&!own)box(data.surface,data.name==='kitchen'?data.support:data.height-.10,data.height,
    data.name==='kitchen'?'#db9a57':data.name==='workshop'?'#81969c':'#edc291');
  if(data.name==='kitchen'&&!manipulating){
    box([x+.035,y+.035,xx-.035,yy-.035],data.support-.095,data.support+.002,'#89613d');
    for(const a of [x+.08,xx-.08])for(const b of [y+.08,yy-.08])
      box([a-.027,b-.027,a+.027,b+.027],data.support-.32,data.support-.08,'#725036');
  }
  if(data.name!=='kitchen'&&!own){
    for(const a of [x+.09,xx-.09])for(const b of [y+.09,yy-.09])
      box([a-.035,b-.035,a+.035,b+.035],0,data.height-.10,data.name==='workshop'?'#394e53':'#857099');
  }
  if(!manipulating&&!own){
    for(const [rect,height] of data.obstacles)box(rect,data.height,data.height+height,data.name==='workshop'?'#945537':'#674b90');
    for(const [,rect] of data.regions)box(rect,data.height+.0003,data.height+.0011,'#8cca99');
  }
  if(data.name==='kitchen')fetch('/api/training/kitchen/g1').then(async response=>{
    if(!response.ok)throw new Error();
    const map:KitchenMap=await response.json();
    if(!disposed){
      kitchen=kitchenLayer(scene,view,map,false,invalidate,fail,manipulating?[
        clearBox([.89,.69,1.43,1.03],.68,1.24),
        clearBox([.846,.70,.90,1.02],.82,1.22),
        clearBox([1.43,.75,1.61,.97],.80,1.47),
      ]:[
        clearBox([Math.max(.89,x+.025),y+.025,xx-.025,yy-.025],data.height+.012,data.height+.11),
        clearBox([.89,-.18,1.15,.13],data.height+.08,1.36),
      ]);
      kitchen.highlight('');invalidate();
    }
  }).catch(()=>{if(!disposed)fail('The registered kitchen scan is unavailable. Simulated geometry remains visible.');});

  const bodies=new Map<string,{node:THREE.Object3D;depth:number}>();
  let robot:THREE.Group|undefined;
  const inverse=new THREE.Quaternion(), turn=new THREE.Quaternion(), position=new THREE.Vector3();
  const props=new Map<string,THREE.Mesh>();
  const cues=new THREE.Group();
  const ringMaterial=new THREE.MeshBasicMaterial({color:'#006773',side:THREE.DoubleSide});
  const outlineMaterial=new THREE.LineBasicMaterial({color:'#006773'});
  scene.add(cues);
  function clearGoals(){
    for(const cue of [...cues.children]){
      (cue as THREE.Mesh|THREE.LineLoop).geometry.dispose();
      cues.remove(cue);
    }
  }
  function setGoals(goals?:Goal[]){
    clearGoals();
    const {rings,regions}=goalMarkers(goals), z=data.height+.003;
    for(const {x,y,radius} of rings){
      const ring=new THREE.Mesh(new THREE.RingGeometry(Math.max(0,radius-.002),radius,64),ringMaterial);
      ring.position.set(x,y,z);cues.add(ring);
    }
    for(const [west,south,east,north] of regions){
      const corners=[[west,south],[east,south],[east,north],[west,north]];
      const geometry=new THREE.BufferGeometry().setFromPoints(corners.map(([x,y])=>new THREE.Vector3(x,y,z)));
      cues.add(new THREE.LineLoop(geometry,outlineMaterial));
    }
    invalidate();
  }
  const capsuleAxis=new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1,0,0),Math.PI/2);
  function apply(node:THREE.Object3D,p:Pose){
    position.fromArray(p.pos);
    turn.set(...discoveryPose(p));
    if(node.parent){
      node.parent.updateWorldMatrix(true,false);
      node.parent.worldToLocal(position);
      turn.premultiply(node.parent.getWorldQuaternion(inverse).invert());
    }
    node.position.copy(position);node.quaternion.copy(turn);
  }
  function primitive(p:Prop){
    const [r,h,z]=p.size;
    let mesh=props.get(p.name);
    if(!mesh){
      const geometry=p.type==='box'?new THREE.BoxGeometry(2*r,2*h,2*z)
        :p.type==='cylinder'?new THREE.CylinderGeometry(r,r,2*h,24)
        :p.type==='capsule'?new THREE.CapsuleGeometry(r,1,5,12)
        :new THREE.SphereGeometry(p.type==='ellipsoid'?1:r,16,12);
      mesh=new THREE.Mesh(geometry,
        new THREE.MeshStandardMaterial({color:new THREE.Color().setRGB(p.rgba[0],p.rgba[1],p.rgba[2])}));
      props.set(p.name,mesh);localMeshes.push(mesh);scene.add(mesh);
    }
    mesh.visible=true;apply(mesh,p);
    if(p.type==='cylinder'||p.type==='capsule')mesh.quaternion.multiply(capsuleAxis);
    if(p.type==='capsule')mesh.scale.y=2*(h+r)/(1+2*r);
    if(p.type==='ellipsoid')mesh.scale.set(r,h,z);
  }
  let atDoor=false;
  const assetNodes=new Map<string,THREE.Group>();
  function assetProp(p:AssetProp){
    const key=p.name+':'+p.asset+':'+(p.asset_revision??'');
    let node=assetNodes.get(key);
    if(!node){
      node=new THREE.Group();scene.add(node);assetNodes.set(key,node);
      const parent=node;
      const revision=p.asset_revision?'?revision='+encodeURIComponent(p.asset_revision):'';
      void new GLTFLoader().loadAsync('/api/training/discovery/props/'+encodeURIComponent(p.asset)+revision).then(({scene:model})=>{
        if(disposed)return;
        if(p.asset==='Lantern')model.traverse(part=>{
          if(part instanceof THREE.Mesh&&part.name!=='LanternPole_Lantern')part.visible=false;
        });
        model.rotation.x=Math.PI/2;
        model.position.fromArray(p.asset_origin).multiplyScalar(-1);
        parent.add(model);
        invalidate();
      }).catch(()=>{if(!disposed)fail('A camera prop mesh is unavailable.');});
    }
    apply(node,p);node.visible=true;
    node.scale.setScalar(p.asset_scale);
  }
  function draw(frame?:DiscoveryFrame){
    latest=frame;
    props.forEach(mesh=>{mesh.visible=false;});
    assetNodes.forEach(node=>{node.visible=false;});
    if(robot)robot.visible=!!frame;
    const links=(frame?.geoms??[]).flatMap(g=>{
      if(!('mesh' in g)){primitive(g);return [];}
      const body=bodies.get(g.mesh);
      return body?[{...body,g}]:[];
    }).sort((a,b)=>a.depth-b.depth);
    for(const {node,g} of links)apply(node,g);
    if(shell){
      const measured=frame?.objects.filter((p):p is MeasuredProp=>'dimensions' in p);
      shell.draw(measured?.length?measured:undefined);        // in front of a door the things on the counter just stand there
      const robotAt=frame?.door&&frame.geoms.find(g=>'mesh' in g&&g.mesh==='pelvis'),handle=frame?.geoms.find(g=>'name' in g&&g.name==='cupboard_handle');
      if(frame?.door&&robotAt&&handle&&!atDoor){const {eye,target}=doorCamera(handle.pos,frame.door.pos,robotAt.pos);controls.target.set(...target);camera.position.set(...eye);controls.update();}
      atDoor=!!frame?.door;
    }
    else if(frame)frame.objects.forEach(p=>{
      if('dimensions' in p)primitive(p.type==='cylinder'?{...p,size:[p.size[0],p.size[2]]}:p);
      else if('asset' in p)assetProp(p);
      else if(!('rendered_in_geoms' in p))primitive(p);
    });
    else if(!manipulating)for(const p of data.objects)primitive({name:p.name,pos:[...p.xy,data.height+p.half_height],quat:[1,0,0,0],
      size:p.shape==='box'?(p.dimensions?.map(v=>v/2)??[p.radius,p.radius,p.half_height]):[p.radius,p.half_height,0],type:p.shape,rgba:p.rgba});
    invalidate();
  }
  loadRobotModel('g1').then(({scene:source,meta})=>{
    if(disposed)return;
    robot=source.clone(true);
    const modelRoot=robot.getObjectByName('robot');
    modelRoot?.position.set(0,0,0);modelRoot?.quaternion.identity();
    for(const name of Object.keys(meta.bodies)){
      const node=robot.getObjectByName(name);
      if(!node)continue;
      let depth=0;
      for(let p=node.parent;p;p=p.parent)depth++;
      bodies.set(name,{node,depth});
    }
    scene.add(robot);
    draw(latest);
  }).catch(()=>{if(!disposed)fail('The G1 replay mesh is unavailable.');});
  draw();
  return {draw,setGoals,setCamera,setSolid(on:boolean){shell?.setSolid(on);},dispose(){
    disposed=true;shell?.dispose();kitchen?.dispose();observer.disconnect();controls.dispose();
    view.domElement.removeEventListener('webglcontextlost',lost);
    view.domElement.removeEventListener('webglcontextrestored',restored);
    if(queued)cancelAnimationFrame(queued);
    for(const mesh of localMeshes){mesh.geometry.dispose();(mesh.material as THREE.Material).dispose();}
    clearGoals();ringMaterial.dispose();outlineMaterial.dispose();
    view.dispose();view.domElement.remove();
  }};
}
