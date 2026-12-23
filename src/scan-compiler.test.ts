import test from 'node:test';
import assert from 'node:assert/strict';
import {existsSync,readFileSync} from 'node:fs';
import {gunzipSync} from 'node:zlib';
import {compileScan, type ScanOptions} from './scan-compiler.ts';

const defaults: ScanOptions = {name:'My room',up:'auto',scale:1};
type Room = ReturnType<typeof compileScan>['manifest'];

function world(m:number[],[x,y,z]:number[]) {
  return [0,1,2].map(i => x*m[i]+y*m[i+4]+z*m[i+8]+m[i+12]);
}

function contains(box:number[],[x,y]:number[],margin=0) {
  return box[0]-margin <= x && x <= box[2]+margin && box[1]-margin <= y && y <= box[3]+margin;
}

// Independently flood the exported rectangles at 7 cm resolution. Failure to
// serialize a gap or a barrier correctly cannot be hidden by the internal grid.
function reachable(room:Room,radius=.51) {
  const {bounds,start,stops:{goal},obstacles,unknown} = room;
  const boxes = [...obstacles,...unknown];
  assert.equal(room.version,2);
  assert.equal(room.units,'m');
  assert.equal(room.scaleConfirmed,false);
  assert.ok(boxes.length <= 1200);
  assert.ok(Math.hypot(goal[0]-start[0],goal[1]-start[1]) >= 1);
  for (const rect of boxes) {
    assert.ok(contains(bounds,rect) && contains(bounds,rect.slice(2)));
    assert.ok(rect[0]<rect[2] && rect[1]<rect[3]);
  }
  const queue = [[0,0]], seen = new Set<string>();
  for (const [i,j] of queue) {
    const key = [i,j].join(',');
    if (seen.has(key)) continue;
    seen.add(key);
    const p = [start[0]+i*.07,start[1]+j*.07];
    if (!contains(bounds,p,-radius) || boxes.some(([l,b,r,t]) =>
      Math.hypot(Math.max(0,l-p[0],p[0]-r),Math.max(0,b-p[1],p[1]-t)) <= radius)) continue;
    if (Math.hypot(goal[0]-p[0],goal[1]-p[1]) < 1e-6) return;
    queue.push([i-1,j],[i+1,j],[i,j+1],[i,j-1]);
  }
  assert.fail('Could not reach the goal through measured floor at '+radius+' m clearance.');
}

function makeRoom(axis:string,scale:number,tilt:number) {
  const k = 'xyz'.indexOf(axis.slice(-1)), sign = axis.startsWith('-') ? -1 : 1;
  const points:number[] = [];
  function raw(x:number,y:number,z:number) {
    const p = [0,0,0];
    p[(k+1)%3] = (x-3)/scale;
    p[(k+2)%3] = (y-2)/scale;
    p[k] = sign*(z+tilt*x-.5*tilt*y+.7)/scale;
    return p;
  }
  for (let x=0; x<6; x+=.06) for (let y=0; y<4; y+=.06) {
    if (x<.9 && y>2.2 && y<3) continue;
    points.push(...raw(x,y,0));
    if (2.1<x && x<2.8 && y<2.35) points.push(...raw(x,y,.7));
  }
  return {points:new Float32Array(points),raw};
}

test('signed axes, metric scales and floor tilts preserve evidence and a real detour', () => {
  for (const axis of ['x','-x','y','-y','z','-z']) for (const scale of [.1,1,3]) {
    const {points,raw} = makeRoom(axis,scale,scale===1 ? 0 : .042);
    const {manifest:room,matrix,up,coverage} = compileScan(points,{...defaults,scale});
    assert.equal(up,axis);
    assert.ok(coverage > .8 && coverage < 1);
    const obstacle = world(matrix,raw(2.45,1,.7)), hole = world(matrix,raw(.5,2.6,0));
    assert.ok(room.obstacles.some(box=>contains(box,obstacle) && box[4]>=obstacle[2]-1e-4));
    assert.ok(room.unknown.some(box=>contains(box,hole)));
    assert.ok(Math.abs(world(matrix,raw(5,1,0))[2]) < .001);
    assert.ok(Math.abs(Math.hypot(...matrix.slice(0,3))-scale) < 1e-6);
    const mid = room.start.map((x,i)=>(x+room.stops.goal[i])/2);
    assert.ok(room.obstacles.some(box=>contains(box,mid,.45)), 'direct route should be obstructed');
    reachable(room);
  }
});

test('rejects invalid points, nonmetric scales, ambiguous planes and sparse coverage', () => {
  const {points} = makeRoom('z',1,0);
  for (const scale of [0,-.5,NaN,Infinity]) assert.throws(()=>compileScan(points,{...defaults,scale}),/scale/);
  assert.throws(()=>compileScan(points.subarray(1),defaults),/XYZ/);
  for (const bad of [NaN,Infinity,-Infinity]) {
    const broken = points.slice();
    broken[broken.length-1] = bad;
    assert.throws(()=>compileScan(broken,defaults),/coordinates/);
  }
  const sparse:number[] = [];
  for (let x=0; x<5; x+=.5) for (let y=0; y<5; y+=.5) sparse.push(x,y,0);
  assert.throws(()=>compileScan(new Float32Array(sparse),defaults),/Ambiguous/);
  assert.throws(()=>compileScan(new Float32Array(sparse),{...defaults,up:'z'}),/continuous measured floor/);
  assert.throws(()=>compileScan(new Float32Array(300),defaults),/stable floor/);
});

test('missing floor divides a room even with overhead returns across the gap', () => {
  const points:number[] = [];
  for (let x=0; x<5; x+=.05) for (let y=0; y<3; y+=.05) {
    points.push(x,y,2.4);
    if (x<2 || x>3) points.push(x,y,0);
  }
  const {manifest:room} = compileScan(new Float32Array(points),{...defaults,up:'z'});
  assert.ok(room.unknown.some(box=>contains(box,[0,0])));
  assert.ok(room.start[0]*room.stops.goal[0]>0);
  reachable(room);
});

test('fragmented scans respect the rectangle budget without turning holes into free space', () => {
  const points:number[] = [];
  for (let x=0; x<200; x++) for (let y=0; y<120; y++) {
    if (x>50 && (x+y)%2) continue;
    points.push(x*.14,y*.14,0);
  }
  const {manifest:room,matrix} = compileScan(new Float32Array(points),{...defaults,up:'z'});
  assert.ok(room.unknown.length <= 1200);
  for (let x=55; x<195; x+=2) {
    assert.ok(room.unknown.some(box=>contains(box,world(matrix,[x*.14,40*.14,0]))));
  }
  reachable(room);
});

test('generated holes and obstacles never become traversable through registration or merging', () => {
  let seed = 967;
  const rand = () => (seed = seed*16807 % 2147483647)/2147483647;
  for (let trial=0; trial<24; trial++) {
    const points:number[] = [];
    const width = 28+Math.floor(rand()*18), height = 19+Math.floor(rand()*12);
    // Keep a clear corridor for every seed. The rest has holes, raised
    // surfaces with and without visible floor beneath, and subcell jitter.
    for (let i=0; i<width; i++) for (let j=0; j<height; j++) {
      const x = (i+.5)*.14, y = (j+.5)*.14;
      const state = j<12 ? 1 : rand();
      if (state>.3) points.push(x,y,0);
      if (state>.1 && state<.5) points.push(x,y,.1+rand()*1.6);
      if (j<12) points.push(x+.04*(rand()-.5),y+.04*(rand()-.5),0);
    }
    const {matrix,manifest:room} = compileScan(new Float32Array(points),{...defaults,up:'z'});
    const [left,bottom,right,top] = room.bounds;
    const observed = new Set<string>(), obstructed = new Set<string>();
    for (let i=0; i<points.length; i+=3) {
      const [x,y,z] = world(matrix,points.slice(i,i+3).map(Math.fround));
      const key = [Math.floor((x-left)/.14),Math.floor((y-bottom)/.14)].join(',');
      (z>.065 ? obstructed : observed).add(key);
    }
    for (let i=0; i<Math.round((right-left)/.14); i++) for (let j=0; j<Math.round((top-bottom)/.14); j++) {
      const p = [left+(i+.5)*.14,bottom+(j+.5)*.14], key = [i,j].join(',');
      if (room.unknown.some(box=>contains(box,p)) || room.obstacles.some(box=>contains(box,p))) continue;
      assert.ok(observed.has(key) && !obstructed.has(key), 'free cell must have floor support and no raised return');
    }
  }
});

function fixture(file:URL) {
  const bytes = gunzipSync(readFileSync(file));
  assert.equal(bytes.readUInt32LE(0),0x5053474e);
  assert.equal(bytes.readUInt32LE(4),2);
  const count = bytes.readUInt32LE(8), xyz = new Float32Array(3*count);
  let size = 0;
  for (let i=0; i<count; i++) if (bytes[16+count*9+i]/255 >= .3) {
    for (let j=0; j<3; j++) xyz[size++] = bytes.readIntLE(16+i*9+j*3,3)*2**-bytes[13];
  }
  return xyz.subarray(0,size);
}

for (const [path,expectedFloor] of [
  ['public/samples/rustic-kitchen-500k.spz',-1.04],
  ['.morpheus/training/scans/elegant_library_with_fireplace.spz',-.76],
  ['.morpheus/training/scans/warm_traditional_kitchen_interior.spz',-.97],
] as const) {
  const file = new URL('../'+path,import.meta.url);
  test(path.split('/').at(-1)+' fits a tilted negative-Y floor and a buffered route', {
    skip:existsSync(file) ? false : 'Optional local SPZ fixture missing.',
  }, () => {
    const points = fixture(file);
    const result = compileScan(points,defaults);
    assert.equal(result.up,'-y');
    assert.ok(Math.abs(result.floor-expectedFloor) < .05);
    assert.ok(result.coverage > .5 && result.coverage < 1);
    assert.ok(result.manifest.obstacles.length > 0 && result.manifest.unknown.length > 0);
    const {start,stops:{goal},obstacles} = result.manifest;
    assert.ok(Array.from({length:101},(_,i) => start.map((x,j)=>x+(goal[j]-x)*i/100))
      .some(([x,y]) => obstacles.some(([l,b,r,t]) => Math.hypot(Math.max(0,l-x,x-r),Math.max(0,b-y,y-t)) < .58)),
      'maintaining the 58 cm training margin should require a detour');
    reachable(result.manifest,.58);
    assert.deepEqual(compileScan(points,defaults),result);
  });
}

for (const name of ['iPhone_room_120_no_outliers.splat','museum1.splat']) {
  const file = new URL('../.morpheus/training/scans/'+name,import.meta.url);
  test(name+' declines unsupported floor estimates at unverified scales', {
    skip:existsSync(file) ? false : 'Optional local SPLAT fixture missing.',
  }, () => {
    const bytes = readFileSync(file);
    assert.equal(bytes.length%32,0);
    const xyz = new Float32Array(bytes.length/32*3);
    let size = 0;
    for (let i=0; i<bytes.length; i+=32) if (bytes[i+27]/255 >= .3) {
      for (let j=0; j<3; j++) xyz[size++] = bytes.readFloatLE(i+4*j);
    }
    for (const scale of [1,.08,.1]) assert.throws(() => compileScan(xyz.subarray(0,size),{...defaults,scale}),
      /stable floor|Ambiguous floor|continuous measured floor/);
  });
}
