import * as THREE from 'three';
import { SparkRenderer, SplatMesh, SplatFileType } from '@sparkjsdev/spark';
import { createSplatCutaway, createSplatCrop } from './cutaway';
import type { ScanSource } from './scan-source';
import type { RoomPreview } from './training-scene';

/** Source → level floor in metres → robot start frame, shared with the collision model. */
export function scanLayer(scene:THREE.Scene, renderer:THREE.WebGLRenderer, room:RoomPreview,
                          source:ScanSource, bounds:THREE.Box3, invalidate:()=>void,
                          ready:(ok:boolean)=>void) {
  let disposed=false;
  const spark=new SparkRenderer({renderer,maxStdDev:2.7,onDirty:invalidate});
  const {file,matrix}=source;
  const types:Record<string,SplatFileType>={ply:SplatFileType.PLY,spz:SplatFileType.SPZ,
    splat:SplatFileType.SPLAT,ksplat:SplatFileType.KSPLAT};
  const url=URL.createObjectURL(file);
  const mesh=new SplatMesh({url,fileType:types[file.name.split('.').pop()!.toLowerCase()],raycastable:false});
  new THREE.Matrix4().makeRotationZ(-room.yaw)
    .multiply(new THREE.Matrix4().makeTranslation(-room.origin[0],-room.origin[1],0))
    .multiply(new THREE.Matrix4().fromArray(matrix)).decompose(mesh.position,mesh.quaternion,mesh.scale);
  scene.add(spark,mesh);
  mesh.updateMatrixWorld(true);
  const crop=createSplatCrop(mesh,[bounds.min.x,bounds.min.y,-.16],[bounds.max.x,bounds.max.y,2.5]);
  crop.setEnabled(true);
  const cut=createSplatCutaway(mesh,1.45);
  mesh.initialized.then(()=>{if(!disposed)ready(true);},()=>{if(!disposed)ready(false);})
    .finally(()=>URL.revokeObjectURL(url));
  return {
    show(enabled:boolean){ spark.visible=mesh.visible=enabled;invalidate(); },
    dispose(){
      disposed=true;
      URL.revokeObjectURL(url);
      scene.remove(mesh,spark);
      cut.dispose();crop.dispose();mesh.dispose();spark.dispose();
    }
  };
}
