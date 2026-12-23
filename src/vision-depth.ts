import * as THREE from 'three';
import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';

// A registered depth camera. All visible surfaces share the same shader.
// No segmentation IDs, object transforms, or labels leave the renderer.
const SIDE=192;
export function depthCamera(renderer:THREE.WebGLRenderer, matrix:number[],fail:(msg:string)=>void) {
  const scene=new THREE.Scene();
  scene.background=new THREE.Color(0);
  const range=new THREE.ShaderMaterial({
    side:THREE.DoubleSide,
    vertexShader:`
      varying float axial;
      void main(){
        vec4 p=modelViewMatrix*vec4(position,1.);
        axial=-p.z;
        gl_Position=projectionMatrix*p;
      }`,
    fragmentShader:`
      varying float axial;
      void main(){
        float mm=floor(axial*1000.+.5);
        gl_FragColor=vec4(mod(mm,256.),floor(mm/256.),255.,255.)/255.;
      }`,
  });
  scene.overrideMaterial=range;
  const target=new THREE.WebGLRenderTarget(SIDE,SIDE,{minFilter:THREE.NearestFilter,magFilter:THREE.NearestFilter});
  const raw=new Uint8Array(SIDE*SIDE*4);
  const bytes=new Uint8Array(SIDE*SIDE*2);
  const props=new THREE.Group();
  // Track the entire pose hierarchy, including articulated joints. Mesh
  // geometry stays shared. The depth pass owns only its clone transforms.
  const pairs:[THREE.Object3D,THREE.Object3D][]=[];
  function pair(source:THREE.Object3D,copy:THREE.Object3D) {
    pairs.push([source,copy]);
    source.children.forEach((child,i)=>pair(child,copy.children[i]));
  }
  scene.add(props);
  let disposed=false,room:THREE.Object3D|undefined;
  function release(obj:THREE.Object3D){
    obj.traverse(node=>{
      if(node instanceof THREE.Mesh) {
        node.geometry.dispose();
        for(const m of [node.material].flat())m.dispose();
      }
    });
  }
  new GLTFLoader().loadAsync('/samples/rustic-kitchen-collider.glb').then(({scene:mesh})=>{
    if(disposed){release(mesh);return;}
    mesh.applyMatrix4(new THREE.Matrix4().fromArray(matrix));
    scene.add(mesh);
    room=mesh;
  }).catch(()=>{if(!disposed)fail('The kitchen depth mesh could not load.');});
  return {
    setObjects(group:THREE.Group){
      props.clear();
      pairs.length=0;
      for(const obj of group.children){
        const copy=obj.clone(true);
        props.add(copy);
        pair(obj,copy);
      }
    },
    read(eye:THREE.Camera,group:THREE.Group) {
      if(!room||disposed)return;
      for(const [source,copy] of pairs){
        copy.matrixAutoUpdate=false;
        copy.matrix.copy(source.matrix);
        copy.matrixWorldNeedsUpdate=true;
        copy.visible=source.visible;
      }
      props.visible=group.visible;
      props.matrixAutoUpdate=false;
      props.matrix.copy(group.matrixWorld);
      props.matrixWorldNeedsUpdate=true;
      const previous=renderer.getRenderTarget();
      const gl=renderer.getContext() as WebGL2RenderingContext;
      try{
        renderer.setRenderTarget(target);
        renderer.render(scene,eye);
        // Spark can leave a pixel pack buffer bound during its async read.
        // A CPU read with that binding is invalid and silently keeps old bytes.
        const pack=gl.getParameter(gl.PIXEL_PACK_BUFFER_BINDING);
        if(pack)gl.bindBuffer(gl.PIXEL_PACK_BUFFER,null);
        raw.fill(0);
        try{
          renderer.readRenderTargetPixels(target,0,0,SIDE,SIDE,raw);
        }finally{
          if(pack)gl.bindBuffer(gl.PIXEL_PACK_BUFFER,pack);
        }
      }finally{renderer.setRenderTarget(previous);}
      // WebGL starts at bottom left. The wire format starts at top left.
      for(let i=0;i<SIDE*SIDE;i++){
        const j=((SIDE-1-Math.floor(i/SIDE))*SIDE+i%SIDE)*4;
        // Unwritten pixels, including a failed read, report missing depth.
        const written=raw[j+2]===255;
        bytes[i*2]=written?raw[j]:0;bytes[i*2+1]=written?raw[j+1]:0;
      }
      let binary='';
      for(let i=0;i<bytes.length;i+=8192)binary+=String.fromCharCode(...bytes.subarray(i,i+8192));
      return btoa(binary);
    },
    dispose(){
      disposed=true;
      if(room)release(room);
      pairs.length=0;
      props.clear();target.dispose();range.dispose();
    }
  };
}
