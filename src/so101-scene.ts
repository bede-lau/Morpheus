import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {ArticulatedRobot, type RobotMeta} from './robot-model';
import meta from './catalog/so101.json';
import modelUrl from './catalog/so101.glb?url';

const joints = ['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper'];
export const rest = [0,0,-.57,.623,1.557,1.58,.91,.213,.018,.018,1,0,0,0];

export function armScene(host:HTMLDivElement, onError:(msg:string)=>void) {
  const scene=new T.Scene();
  scene.background=new T.Color(0xe4e4df);
  const renderer=new T.WebGLRenderer({antialias:true});
  renderer.setPixelRatio(Math.min(devicePixelRatio,2));
  renderer.shadowMap.enabled=true;
  renderer.shadowMap.type=T.PCFSoftShadowMap;
  host.append(renderer.domElement);
  const camera=new T.PerspectiveCamera(33,1,.003,8);
  camera.up.set(0,0,1);
  const orbit=new OrbitControls(camera,renderer.domElement);
  orbit.enablePan=false;
  orbit.maxPolarAngle=1.51;
  orbit.minDistance=.25;
  orbit.maxDistance=1.8;
  const draw=()=>renderer.render(scene,camera);
  const reset=()=>{
    orbit.target.set(.115,.038,.125);
    camera.position.set(.58,-.27,.34).normalize().multiplyScalar(.75/Math.min(1,camera.aspect)).add(orbit.target);
    orbit.update();draw();
  };
  orbit.addEventListener('change',draw);
  const resize=new ResizeObserver(()=>{
    if(!host.clientWidth||!host.clientHeight)return;
    renderer.setSize(host.clientWidth,host.clientHeight);
    camera.aspect=host.clientWidth/host.clientHeight;
    camera.updateProjectionMatrix();reset();
  });
  resize.observe(host);
  const sun=new T.DirectionalLight(0xfff9ed,2.15);
  sun.position.set(.32,-.25,.75);sun.castShadow=true;
  Object.assign(sun.shadow.camera,{left:-.48,right:.48,top:.48,bottom:-.48,near:.01,far:2});
  sun.shadow.mapSize.set(1024,1024);sun.shadow.normalBias=.00045;
  const fill=new T.DirectionalLight(0xe4f3ff,.9);fill.position.set(-1,1,1);
  scene.add(sun,fill,new T.HemisphereLight(0xffffff,0xe7ebe9,1.55));
  function solid(parent:T.Object3D,geometry:T.BufferGeometry,color:number){
    const mesh=new T.Mesh(geometry,new T.MeshStandardMaterial({color,roughness:.65}));
    mesh.castShadow=mesh.receiveShadow=true;parent.add(mesh);return mesh;
  }
  const table=solid(scene,new T.PlaneGeometry(5,5),0xd6d6d1);
  table.castShadow=false;
  const grid=new T.GridHelper(3,60,0x8f9095,0xc3c4c2);
  grid.rotation.x=Math.PI/2;grid.position.z=.0001;
  grid.material.transparent=true;grid.material.opacity=.38;scene.add(grid);
  const cube=solid(scene,new T.BoxGeometry(.036,.036,.036),0xf35b26);
  const bowl=new T.Group();scene.add(bowl);
  const base=solid(bowl,new T.CylinderGeometry(.061,.061,.006,48),0x4aacca);
  base.rotation.x=Math.PI/2;base.position.z=.003;
  const sides=solid(bowl,new T.RingGeometry(.055,.061,24),0x42aed1);
  sides.position.z=.042;
  for(let i=0;i<24;i++){
    const a=i*Math.PI/12;
    const panel=solid(bowl,new T.BoxGeometry(.006,.016,.042),0x2999b5);
    panel.rotation.z=a;panel.position.set(.058*Math.cos(a),.058*Math.sin(a),.021);
  }
  let model:ArticulatedRobot|undefined, closed=false, state=rest;
  function apply(frame:number[],target:number[]){
    state=frame;
    joints.forEach((name,i)=>model?.set(name,frame[i+1]));
    cube.position.fromArray(frame,7);
    cube.quaternion.set(frame[11],frame[12],frame[13],frame[10]).normalize();
    bowl.position.set(target[0],target[1],0);
    draw();
  }
  function release(root:T.Object3D){
    root.traverse(o=>{
      if(o instanceof T.Mesh || o instanceof T.LineSegments){
        o.geometry.dispose();for(const m of [o.material].flat())m.dispose();
      }
    });
  }
  apply(rest,[.10,.115]);
  new GLTFLoader().loadAsync(modelUrl).then(({scene:root})=>{
    if(closed){release(root);return;}
    // Undo the catalog's display transform to match MuJoCo world coordinates.
    root.rotation.z=-Math.PI/2;root.position.z=-meta.liftZ;
    root.traverse(o=>{if(o instanceof T.Mesh)o.castShadow=true;});
    model=new ArticulatedRobot(root,meta as RobotMeta);
    scene.add(root);apply(state,[bowl.position.x,bowl.position.y]);
  }).catch(()=>{if(!closed)onError('The SO-101 mesh could not be loaded. Reload the page.');});
  return {apply,reset,dispose(){
    closed=true;resize.disconnect();orbit.dispose();release(scene);sun.shadow.dispose();
    renderer.dispose();renderer.domElement.remove();
  }};
}
