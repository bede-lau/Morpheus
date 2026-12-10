import * as T from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { ArticulatedRobot, type RobotMeta } from './robot-model';

export type Metadata = RobotMeta & { joints:number; actuators:number; cameras:Record<string,number[]> };
const assets = import.meta.glob<string>('./catalog/*.{glb,json,webp}', {eager:true, query:'?url&no-inline', import:'default'});
export const asset = (id:string, ext:string) => assets['./catalog/'+id+'.'+ext];

function release(root:T.Object3D) {
  root.traverse(child => {
    if (child instanceof T.Mesh || child instanceof T.LineSegments) {
      child.geometry.dispose();
      for (const material of [child.material].flat()) material.dispose();
    }
  });
}

export function createStage(host:HTMLDivElement) {
  const renderer = new T.WebGLRenderer({antialias:true,alpha:true});
  renderer.setPixelRatio(Math.min(devicePixelRatio,2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = T.PCFSoftShadowMap;
  host.append(renderer.domElement);
  const scene = new T.Scene();
  const camera = new T.PerspectiveCamera(33,1,.01,100);
  camera.up.set(0,0,1);
  const orbit = new OrbitControls(camera, renderer.domElement);
  orbit.enablePan = false;
  orbit.maxPolarAngle = Math.PI * .53;
  orbit.minDistance = .6;
  orbit.maxDistance = 9;
  const sun = new T.DirectionalLight(0xfff8eb,2.1);
  sun.position.set(3,2,5);
  sun.castShadow = true;
  sun.shadow.mapSize.set(1024,1024);
  Object.assign(sun.shadow.camera,{left:-1.6,right:1.6,top:1.6,bottom:-1.6});
  sun.shadow.normalBias = .002;
  const rim = new T.DirectionalLight(0xd4eaff,1.6);
  rim.position.set(-3,-3,3);
  const floor = new T.Mesh(new T.PlaneGeometry(12,12),new T.ShadowMaterial({opacity:.16}));
  floor.receiveShadow = true;
  const grid = new T.GridHelper(8,80,0x829890,0xa5b5ae);
  grid.rotation.x = Math.PI/2;
  grid.material.transparent = true;
  grid.material.opacity = .28;
  scene.add(sun,rim,new T.HemisphereLight(0xffffff,0xe2e8e3,1.65),floor,grid);
  const render = () => renderer.render(scene,camera);
  const reset = () => {
    camera.position.set(1,.59,.38).normalize().multiplyScalar(2.48/Math.min(camera.aspect,1));
    orbit.target.set(0,0,0);
    orbit.update();
    render();
  };
  const resize = new ResizeObserver(() => {
    const {clientWidth:w,clientHeight:h} = host;
    if (!w || !h) return;
    renderer.setSize(w,h);
    camera.aspect = w/h;
    camera.updateProjectionMatrix();
    reset();
  });
  resize.observe(host);
  orbit.addEventListener('change',render);
  let robot:ArticulatedRobot | undefined;
  let current:AbortController | undefined;
  async function load(id:string) {
    current?.abort();
    const request = current = new AbortController();
    if (robot) { scene.remove(robot.root); release(robot.root); robot = undefined; }
    render();
    const get = async (ext:string) => {
      const r = await fetch(asset(id,ext),{signal:request.signal});
      if (!r.ok) throw new Error('Missing '+ext);
      return r;
    };
    const [bytes,meta]:[ArrayBuffer,Metadata] = await Promise.all([
      get('glb').then(r=>r.arrayBuffer()), get('json').then(r=>r.json())
    ]);
    if (meta.robot !== id) throw new Error('Wrong model metadata');
    const {scene:root} = await new GLTFLoader().parseAsync(bytes,'');
    if (request.signal.aborted) {release(root); return;}
    root.traverse(child => {
      if (child instanceof T.Mesh) {
        child.castShadow = true;
        if (!child.geometry.attributes.normal) child.geometry.computeVertexNormals();
      }
    });
    // Normalize only the presentation transform. Local joint translations stay in metres.
    const box = new T.Box3().setFromObject(root,true);
    const scale = 1 / Math.max(...box.getSize(new T.Vector3()).toArray());
    root.scale.setScalar(scale);
    root.position.copy(box.getCenter(new T.Vector3())).multiplyScalar(-scale);
    floor.position.z = grid.position.z = box.min.z * scale + root.position.z - .002;
    robot = new ArticulatedRobot(root,meta);
    scene.add(root);
    reset();
    return meta;
  }
  return {load,reset,
    pose(values:Record<string,number>) {
      if (!robot) return;
      for (const [joint,value] of Object.entries(values)) robot.set(joint,value);
      render();
    },
    dispose() {
      current?.abort();
      resize.disconnect();
      orbit.dispose();
      release(scene);
      sun.shadow.dispose();
      renderer.dispose();
      renderer.domElement.remove();
    }
  };
}
