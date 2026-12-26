import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { kitchenLayer, type KitchenMap } from './training-kitchen';
import { depthCamera } from './vision-depth';
import { crowdActor, type CrowdActor } from './crowd-actors';

export type CameraState = {
  pose: { eye: number[]; look: number[]; fov: number };
  beacon: number[];
} & ({actors:CrowdActor[]} | {actors?:undefined;box:number[];size:number[]});

const side = 192;

// All parts fit in the physics box. Clone this same assembly into the range pass.
function trolley() {
  const cart = new THREE.Group();
  const red = new THREE.MeshStandardMaterial({ color: 0xe7471c, roughness: .56 });
  const dark = new THREE.MeshStandardMaterial({ color: 0x182327, roughness: .74 });
  const trim = new THREE.MeshStandardMaterial({ color: 0xffdda2 });
  function panel(w: number, d: number, h: number, y: number, z: number, material: THREE.Material) {
    const mesh = new THREE.Mesh(new RoundedBoxGeometry(w,d,h,2,.012),material);
    mesh.position.set(0,y,z);
    cart.add(mesh);
  }
  panel(.25,.244,.58,0,.035,red);
  panel(.26,.26,.045,0,.3075,dark);
  panel(.26,.26,.03,0,-.24,dark);
  for (const z of [-.12,.13]) panel(.22,.008,.026,-.125,z,trim);
  panel(.13,.01,.026,-.125,.22,dark);
  for (const x of [-.089,.089]) for (const y of [-.09,.09]) {
    const wheel = new THREE.Mesh(new THREE.CylinderGeometry(.04,.04,.033,18),dark);
    wheel.position.set(x,y,-.29);
    cart.add(wheel);
  }
  return cart;
}

/** One calibrated optical center for both passes. Only pixels cross the sensor boundary. */
export function createCamera(host: HTMLDivElement, map: KitchenMap, fail: (message: string)=>void) {
  const renderer = new THREE.WebGLRenderer({preserveDrawingBuffer:true});
  renderer.setSize(576,576,false);
  const canvas = renderer.domElement;
  canvas.setAttribute('aria-label','First-person kitchen camera');
  host.append(canvas);
  const eye = new THREE.PerspectiveCamera(96,1,.025,30);
  eye.up.set(0,0,1);
  const flank = eye.clone();
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xdddcd4);
  const sun = new THREE.DirectionalLight(0xfff4e4,2.1);
  sun.position.set(-2,-3,5);
  scene.add(sun,new THREE.HemisphereLight(0xfff7e8,0xe1ccb4,1.9));
  let disposed=false, failed=false, dirty=true, positioned=false;
  function error(message: string) {
    if (!disposed && !failed) {
      failed=true;
      fail(message);
    }
  }
  const depth = depthCamera(renderer,map.matrix,error);
  const kitchen = kitchenLayer(scene,renderer,map,false,()=>{ dirty=true; },error);
  kitchen.highlight('');
  const objects = new THREE.Group();
  const cart = trolley();
  const actors:ReturnType<typeof crowdActor>[]=[];
  const sign = new THREE.Mesh(new THREE.BoxGeometry(.18,.02,1.25),
    new THREE.MeshBasicMaterial({color:0xff00ff,toneMapped:false}));
  objects.add(cart,sign);
  scene.add(objects);
  const target = new THREE.Vector3();
  function render() {
    if (!positioned || !dirty || disposed || failed) return;
    if (renderer.getContext().isContextLost()) {
      error('Camera unavailable. Reload to reconnect the kitchen view.');
      return;
    }
    dirty=false;
    renderer.render(scene,eye);
  }
  // Complete the asynchronous splat sort even while the simulation is paused.
  renderer.setAnimationLoop(render);
  const sensor = document.createElement('canvas');
  sensor.width=sensor.height=side;
  const pixels = sensor.getContext('2d',{willReadFrequently:true})!;
  const rgb = new Uint8Array(side*side*3);

  function capture(state: CameraState, passing?:'left'|'right') {
    if (disposed || failed) return;
    const {pose,beacon}=state;
    eye.position.fromArray(pose.eye);
    eye.lookAt(target.fromArray(pose.look).add(eye.position));
    if (eye.fov!==pose.fov) {
      eye.fov=pose.fov;
      eye.updateProjectionMatrix();
    }
    sign.position.fromArray(beacon);
    if (state.actors) {
      if (!positioned) {
        cart.visible=false;
        state.actors.forEach(({kind},i)=>{
          const actor=crowdActor(kind,i);
          objects.add(actor.group);
          actors.push(actor);
        });
        depth.setObjects(objects);
        positioned=true;
      }
      state.actors.forEach((actor,i)=>actors[i].update(actor));
    } else {
      cart.position.fromArray(state.box);
      const [w,d,h]=state.size;
      if (!positioned || cart.scale.x!==w/.26 || cart.scale.y!==d/.26 || cart.scale.z!==h/.66) {
        cart.scale.set(w/.26,d/.26,h/.66);
        depth.setObjects(objects);
        positioned=true;
      }
    }
    dirty=true;
    render();
    if (failed || canvas.dataset.kitchen!=='ready') return;
    const range=depth.read(eye,objects);
    if (!range) return;
    // Canvas coordinates already run top-down, just like depthCamera's wire format.
    pixels.drawImage(canvas,0,0,side,side);
    const rgba=pixels.getImageData(0,0,side,side).data;
    for (let i=0,j=0; i<rgba.length; i+=4) {
      rgb[j++]=rgba[i]; rgb[j++]=rgba[i+1]; rgb[j++]=rgba[i+2];
    }
    let bytes='';
    for (let i=0;i<rgb.length;i+=8192) bytes+=String.fromCharCode(...rgb.subarray(i,i+8192));
    const image={rgb:btoa(bytes),depth:range};
    if (!passing) return image;
    // Peripheral range view at the optical center, pointed toward the
    // opposite side of the chosen path. Never aim using cart coordinates.
    flank.position.copy(eye.position);
    const yaw=Math.atan2(pose.look[1],pose.look[0])+(passing==='left'?-1:1)*Math.PI/2;
    flank.lookAt(target.set(Math.cos(yaw),Math.sin(yaw),-Math.tan(Math.PI*48/180)).add(eye.position));
    return {...image,flank:depth.read(flank,objects)??''};
  }
  function dispose() {
    if (disposed) return;
    disposed=true;
    renderer.setAnimationLoop(null);
    depth.dispose();
    kitchen.dispose();
    objects.traverse(node=>{
      if (node instanceof THREE.Mesh) {
        node.geometry.dispose();
        node.material.dispose();
      }
    });
    renderer.dispose();
    canvas.remove();
  }
  return {capture,dispose};
}
