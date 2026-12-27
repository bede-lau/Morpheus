import assert from 'node:assert/strict';
import test from 'node:test';
import { Vector3 } from 'three';
import { closeUpEye } from './tour-camera';

const bounds = {min:new Vector3(-4,-2,-.2),max:new Vector3(4,2,29)};
const heading = new Vector3(.4,.5,2);

test('scan-only close-ups stay inside the central half even with ceiling outliers',()=>{
  for(const x of [-4,0,4])for(const y of [-2,0,2]){
    const target=new Vector3(x,y,.6);
    const eye=closeUpEye(target,heading,5.5,bounds,0);
    assert.ok(Math.abs(eye.x)<=2 && Math.abs(eye.y)<=1 && eye.z===2);
    assert.ok(eye.distanceTo(target)>1);
  }
});

test('room with a mesh retains the existing kitchen angle and height',()=>{
  const eye=closeUpEye(new Vector3(0,0,1),new Vector3(1,0,1),2,bounds);
  const expected=new Vector3(.8,0,1).normalize().multiplyScalar(2).add(new Vector3(0,0,1));
  assert.ok(eye.distanceTo(expected)<1e-8 && eye.z>2);
});

test('small scans do not invert the camera bounds',()=>{
  const tiny={min:new Vector3(0,0,-1),max:new Vector3(.4,.5,10)};
  const eye=closeUpEye(new Vector3(0,0,0),heading,4,tiny,-1);
  assert.deepEqual(eye.toArray(),[.2,.25,1]);
});
