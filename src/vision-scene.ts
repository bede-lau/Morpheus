import {depthCamera} from './vision-depth';
import * as THREE from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { kitchenLayer, type KitchenMap } from './training-kitchen';

export type Pose={eye:number[];look:number[];fov:number};
export const api='/api/training/vision';
export function createView(host:HTMLDivElement,map:KitchenMap,fail:(msg:string)=>void) {
  const scene=new THREE.Scene();
  scene.background=new THREE.Color(0xdddcd4);
  const renderer=new THREE.WebGLRenderer({preserveDrawingBuffer:true});
  renderer.setSize(512,512,false);
  host.append(renderer.domElement);
  const depth=depthCamera(renderer,map.matrix,fail);
  const eye=new THREE.PerspectiveCamera(70,1,.025,30);
  eye.up.set(0,0,1);
  let stopped=false,dirty=true;
  const layer=kitchenLayer(scene,renderer,map,false,()=>{dirty=true;},fail);
  layer.highlight('');
  const pmrem=new THREE.PMREMGenerator(renderer);
  const studio=new RoomEnvironment();
  const environment=pmrem.fromScene(studio);
  scene.environment=environment.texture;
  scene.environmentIntensity=.85;
  studio.dispose();pmrem.dispose();
  const sun=new THREE.DirectionalLight(0xffefd7,2.8);
  sun.position.set(3,-2,5);
  const sky=new THREE.HemisphereLight(0xfff7e8,0xe1ccb4,2.1);
  scene.add(sun,sky);
  // Apply sensor gain after the splat and the lit objects have been composited.
  const sensor=document.createElement('canvas');
  sensor.width=sensor.height=512;
  const pixels=sensor.getContext('2d',{willReadFrequently:true})!;
  let gain=1;
  const lut=new Float32Array(256);
  sensor.style.position='absolute';
  sensor.style.inset='0';
  sensor.style.pointerEvents='none';
  sensor.style.display='none';
  host.append(sensor);
  const configured=new WeakSet<THREE.Material>();
  function preserveHighlights(root:THREE.Object3D){
    root.traverse(node=>{
      if(!(node instanceof THREE.Mesh))return;
      for(const material of [node.material].flat() as THREE.Material[]){
        if(configured.has(material))continue;
        configured.add(material);
        const compile=material.onBeforeCompile;
        const key=material.customProgramCacheKey();
        material.customProgramCacheKey=()=>key+'-morpheus-highlight-v1';
        material.onBeforeCompile=function(shader,renderer){
          compile.call(this,shader,renderer);
          // Compress the brightest channel in linear light, scaling all
          // channels together before conversion to the 8-bit camera image.
          shader.fragmentShader=shader.fragmentShader.replace('#include <tonemapping_fragment>',`
            #include <tonemapping_fragment>
            float peak=max(max(gl_FragColor.r,gl_FragColor.g),gl_FragColor.b);
            if(peak>0.55){
              float over=peak-0.55;
              gl_FragColor.rgb *= (0.55+0.34*over/(0.34+over))/peak;
            }
          `);
        };
      }
    });
  }
  const group=new THREE.Group();
  const slots=Array.from({length:3},()=>new THREE.Group());
  const generation=slots.map(()=>0);
  group.add(...slots);
  scene.add(group);
  const loader=new GLTFLoader();
  const cache=new Map<string,THREE.Object3D>();
  function pose(p:Pose) {
    eye.fov=p.fov;
    eye.updateProjectionMatrix();
    eye.position.fromArray(p.eye);
    eye.lookAt(eye.position.clone().add(new THREE.Vector3().fromArray(p.look)));
    dirty=true;
  }
  pose({eye:[2.02,-.8,1.12],look:[0,.73,-.68],fov:70});
  function place(y:number,hidden:boolean,slot=0,x=2.02) {
    const [a,b,c]=map.plane;
    slots[slot].position.set(x,y,a*x+b*y+c);
    slots[slot].visible=!hidden;
    dirty=true;
  }
  function conditions(yaw:number,exposure:number,light:number) {
    slots[0].rotation.z=THREE.MathUtils.degToRad(yaw);
    const power=2**light;
    scene.environmentIntensity=.85*power;
    sun.intensity=2.8*power;
    sky.intensity=2.1*power;
    gain=2**(exposure/2.2);
    // Smoothly roll off bright pixels instead of clipping channels independently.
    for(let i=0;i<lut.length;i++)lut[i]=gain<=1?gain:gain/(1+(gain-1)*i/255);
    sensor.style.display=gain===1?'none':'block';
    dirty=true;
  }
  function expose(){
    pixels.drawImage(renderer.domElement,0,0);
    const frame=pixels.getImageData(0,0,512,512);
    const bytes=frame.data;
    for(let i=0;i<bytes.length;i+=4){
      const scale=lut[Math.max(bytes[i],bytes[i+1],bytes[i+2])];
      bytes[i]*=scale;
      bytes[i+1]*=scale;
      bytes[i+2]*=scale;
    }
    pixels.putImageData(frame,0,0);
  }
  function free(obj:THREE.Object3D) {
    obj.traverse(o=>{
      if(o instanceof THREE.Mesh){
        o.geometry.dispose();
        for(const m of [o.material].flat()){
          for(const t of Object.values(m)) if(t instanceof THREE.Texture)t.dispose();
          m.dispose();
        }
      }
    });
  }
  async function prop(name:string,file?:File,slot=0) {
    const id=++generation[slot];
    if(!name){
      slots[slot].clear();
      depth.setObjects(group);
      dirty=true;
      return;
    }
    let obj=file?undefined:cache.get(name);
    if(!obj) {
      if(file){
        if(file.size>16*1024*1024)throw Error('Use a self-contained GLB under 16 MB.');
        const data=await file.arrayBuffer();
        if(data.byteLength<20||new DataView(data).getUint32(0,true)!==0x46546c67)throw Error('Choose a binary glTF file.');
        const manager=new THREE.LoadingManager();
        manager.setURLModifier(url=>{
          if(!url.startsWith('blob:'+location.origin+'/'))throw Error('Embed all textures inside the GLB.');
          return url;
        });
        obj=(await new GLTFLoader(manager).parseAsync(data,'')).scene;
        obj.traverse(node=>{if(node instanceof THREE.Light)node.visible=false;});
      }else {
        obj=(await loader.loadAsync(api+'/asset/'+name)).scene;
        if(name==='ToyCar'){
          // This CC0 sample includes a fabric display stand and eight cameras.
          // Retain the vehicle and its glazing as one upright object.
          const car=new THREE.Group();
          for(const part of ['ToyCar','Glass']){
            const node=obj.getObjectByName(part);
            if(!node)throw Error('The toy car model changed.');
            car.add(node);
          }
          free(obj);
          car.rotation.y=Math.PI/3;
          obj=new THREE.Group().add(car);
        }
      }
      if(stopped||id!==generation[slot]){free(obj);return;}
      preserveHighlights(obj);
      obj.rotation.x=Math.PI/2;
      const size=new THREE.Box3().setFromObject(obj).getSize(new THREE.Vector3());
      const longest=Math.max(...size.toArray());
      if(!Number.isFinite(longest)||longest<=0){free(obj);throw Error('This model has no visible geometry.');}
      obj.scale.multiplyScalar(.36/longest);
      const bounds=new THREE.Box3().setFromObject(obj);
      const center=bounds.getCenter(new THREE.Vector3());
      obj.position.sub(new THREE.Vector3(center.x,center.y,bounds.min.z));
      const previous=cache.get(name);
      if(previous)free(previous);
      cache.set(name,obj);
    }
    slots[slot].clear();
    slots[slot].add(obj.clone(true));
    depth.setObjects(group);
    dirty=true;
  }
  function render(){
    if(!dirty||stopped)return;
    dirty=false;
    renderer.render(scene,eye);
    if(gain!==1)expose();
  }
  renderer.setAnimationLoop(render);
  const sideEye=eye.clone();
  return {prop,place,pose,conditions,capture(offsets:number[]=[],colorOffset?:number|null){
    render();
    const canvas=renderer.domElement;
    if(canvas.dataset.kitchen!=='ready'||!slots[0].children.length||renderer.getContext().isContextLost())return;
    const jpeg=(gain===1?canvas:sensor).toDataURL('image/jpeg',.9).split(',')[1];
    const depthMm=depth.read(eye,group);
    if(!depthMm)return;
    if(!offsets.length)return {jpeg,depthMm};
    const sideDepthMm:string[]=[];
    for(const offset of offsets){
      sideEye.copy(eye);
      sideEye.translateX(offset);
      const image=depth.read(sideEye,group);
      if(!image)return;
      sideDepthMm.push(image);
    }
    if(colorOffset==null)return {jpeg,depthMm,sideDepthMm};
    if(!offsets.includes(colorOffset))throw Error('Unexpected camera position.');
    // Startup, extensions and floor changes can request stereo. Restore the
    // center eye synchronously so the user never sees the offset render.
    sideEye.copy(eye);
    sideEye.translateX(colorOffset);
    try{
      renderer.render(scene,sideEye);
      if(gain!==1)expose();
      const sideJpeg=(gain===1?canvas:sensor).toDataURL('image/jpeg',.9).split(',')[1];
      return {jpeg,depthMm,sideDepthMm,sideJpeg};
    }finally{
      dirty=true;
      render();
    }
  },dispose(){
    stopped=true;renderer.setAnimationLoop(null);
    depth.dispose();layer.dispose();cache.forEach(free);environment.dispose();renderer.dispose();renderer.domElement.remove();sensor.remove();
  }};
}
