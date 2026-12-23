import * as THREE from 'three';
import { SparkRenderer, SplatMesh, SplatFileType, SplatEdit, SplatEditSdf, SplatEditSdfType, SplatEditRgbaBlendMode } from '@sparkjsdev/spark';
import { createSplatCrop, createSplatCutaway } from './cutaway';

export type KitchenMap = {
  origin:number[]; yaw:number; matrix:number[]; plane:number[]; table:number; scan:string;
  targets:Record<string,number>;
  items:Record<string,{position:number[];source:string;confidence?:number}>;
};

export type SplatClearBox={center:[number,number,number];half:[number,number,number]};

export function kitchenLayer(scene:THREE.Scene, view:THREE.WebGLRenderer, map:KitchenMap,
                             arm:boolean, invalidate:()=>void, fail:(s:string)=>void,
                             clearBoxes:readonly SplatClearBox[]=[]) {
  let disposed=false;
  const spark=new SparkRenderer({renderer:view,maxStdDev:2.7,onDirty:()=>{if(!disposed)invalidate();}});
  const room=new SplatMesh({url:'/samples/'+map.scan,fileType:SplatFileType.SPZ,raycastable:false});
  new THREE.Matrix4().fromArray(map.matrix).decompose(room.position,room.quaternion,room.scale);
  scene.add(spark,room);
  room.updateMatrixWorld(true);
  const crop=createSplatCrop(room,[.69,-2.6,-.2],[3.47,3.43,2.6]);
  crop.setEnabled(true);
  const cut=createSplatCutaway(room,1.88);
  // Mask only the static bowl at its original scan location. The replacement
  // moves with the simulated rigid body, never with the camera or the mask.
  const edit=new SplatEdit({rgbaBlendMode:SplatEditRgbaBlendMode.MULTIPLY,softEdge:.006});
  const mask=new SplatEditSdf({type:SplatEditSdfType.BOX,opacity:0});
  mask.position.fromArray(map.items.bowl.position);
  mask.scale.set(.137,.137,.075);
  edit.add(mask);edit.updateMatrixWorld(true);
  if(clearBoxes.length){
    const boardEdit=new SplatEdit({rgbaBlendMode:SplatEditRgbaBlendMode.MULTIPLY,softEdge:.012});
    for(const {center,half} of clearBoxes){
      const boardMask=new SplatEditSdf({type:SplatEditSdfType.BOX,opacity:0});
      boardMask.position.set(...center);boardMask.scale.set(...half);
      boardEdit.add(boardMask);
    }
    boardEdit.updateMatrixWorld(true);
    room.edits=[...(room.edits??[]),boardEdit];
    room.updateVersion();
  }
  // The Stretch simulator and the recorded G1 pick-up both move the bowl.
  let masked=arm, highlighted='bowl';
  const applyMask=()=>{
    room.edits=[...(room.edits??[]).filter(other=>other!==edit),...(masked?[edit]:[])];
    room.updateVersion();
  };
  if(arm) {
    // A small work surface covers the unobserved area under the scanned bowl.
    // Its top coincides with the contact plane used by the arm simulator.
    const board=new THREE.Mesh(new THREE.BoxGeometry(.49,.31,.016),
      new THREE.MeshStandardMaterial({color:0xa6784f,roughness:.86}));
    const [x,y]=map.items.bowl.position;
    board.position.set(x-.085,y,map.table-.008);
    scene.add(board);
    applyMask();
  }
  room.initialized.then(()=>{if(!disposed){view.domElement.dataset.kitchen='ready';invalidate();}})
    .catch(()=>{if(!disposed)fail('The kitchen scan could not load. Check the local sample assets.');});
  const beacon=new THREE.Mesh(new THREE.RingGeometry(.105,.124,64),
    new THREE.MeshBasicMaterial({color:0xffcf63,depthTest:false,side:THREE.DoubleSide,transparent:true}));
  beacon.renderOrder=100;
  scene.add(beacon);
  function highlight(name:string) {
    highlighted=name;
    const item=map.items[name];
    beacon.visible=!!item && (!masked||name!=='bowl');
    if(item){
      beacon.position.fromArray(item.position).z+=.035;
      // The reviewed sink anchor is on the back ledge. Centre the visual ring on the basin.
      if(name==='sink')beacon.position.x+=.14;
    }
    invalidate();
  }
  highlight('bowl');
  return {highlight,setSkillMask(enabled:boolean){
    if(masked===(arm||enabled))return;
    masked=arm||enabled;applyMask();highlight(highlighted);
  },dispose(){
    disposed=true;
    scene.remove(room,spark);
    crop.dispose();cut.dispose();room.dispose();spark.dispose();
  }};
}
