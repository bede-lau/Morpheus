import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import {Box3, Vector3} from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {ArticulatedRobot, type RobotMeta} from './robot-model';
import {ROBOTS} from './replay';
import catalog from './catalog/index.json';
import trace from './catalog/arm-motion.json';

const file = (path:string) => readFileSync(new URL('./catalog/'+path,import.meta.url));

test('catalog assets preserve their MJCF bounds, joint bindings and attribution',async()=>{
  const notices=file('licenses.txt').toString();
  assert.equal(new Set(catalog.models.map(m=>m.id)).size,catalog.models.length);
  assert.deepEqual(catalog.models.flatMap(m=>m.task?[m.task]:[]).sort(),ROBOTS.map(r=>r.id).sort());
  for (const item of catalog.models) {
    const id=item.id;
    assert.ok(notices.includes('=== '+item.xml.split('/')[0]+' ==='),id);
    assert.equal(file(id+'.webp').toString('ascii',8,12),'WEBP',id);
    const data=file(id+'.glb');
    const {scene}=await new GLTFLoader().parseAsync(data.buffer.slice(data.byteOffset,data.byteOffset+data.byteLength),'');
    const meta:RobotMeta=JSON.parse(file(id+'.json').toString());
    assert.equal(meta.robot,id);
    const bounds=new Box3().setFromObject(scene,true);
    assert.ok(!bounds.isEmpty(),id);
    for(const side of ['min','max'] as const){
      assert.ok(bounds[side].distanceTo(new Vector3().fromArray(meta.bounds[side]))<.0002,id);
    }
    const robot=new ArticulatedRobot(scene,meta);
    for (const [body,link] of Object.entries(meta.bodies)) {
      if(link.joint?.range) assert.ok(scene.getObjectByName(body)&&robot.has(link.joint.name),id+' '+body);
    }
    if(id==='so101'){
      assert.equal(trace.names.length,6);
      assert.ok(trace.names.every(name=>robot.has(name)));
      const jaw=scene.getObjectByName(Object.keys(meta.bodies).find(k=>meta.bodies[k].joint?.name==='gripper')!)!;
      const home=jaw.getWorldPosition(new Vector3());
      const travel=trace.frames.map(frame=>{
        trace.names.forEach((name,i)=>robot.set(name,frame[i]));
        return jaw.getWorldPosition(new Vector3()).distanceTo(home);
      });
      assert.ok(Math.max(...travel)>.15 && travel.at(-1)!<.005);
    }
  }
});
