// The full-resolution centers supply evidence. Only plane fitting and cropping use a sample.
const axes = ['x', '-x', 'y', '-y', 'z', '-z'] as const;
type Up = typeof axes[number];
export type ScanOptions = {name: string; up: Up | 'auto'; scale: number};
type Vector = [number, number, number];
const cell = .14;
const noPath = 'No continuous measured floor for a 1 m route. Check up direction and scale, or scan more floor.';

function dot(a: Vector, b: Vector) {
  return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

function unit(v: Vector): Vector {
  const length = Math.hypot(...v);
  return [v[0]/length, v[1]/length, v[2]/length];
}

function cross(a: Vector, b: Vector): Vector {
  return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
}

// Fit a near-horizontal supporting plane for one signed axis. Consensus on a lower
// tail handles tilt without letting a small number of low floaters set floor height.
function planeFor(sample: Vector[], up: Up) {
  const k = 'xyz'.indexOf(up.slice(-1)), sign = up.startsWith('-') ? -1 : 1;
  const i = (k+1)%3, j = (k+2)%3;
  const sorted = sample.slice().sort((a,b) => sign*(a[k]-b[k]));
  const n = sample.length;
  let score = 0, a = 0, b = 0, c = 0;
  function consider(u: number, v: number, w: number) {
    if (!(Math.hypot(u,v) <= .2)) return;
    let low = 0, support = 0;
    for (const p of sample) {
      const h = sign*p[k]-u*p[i]-v*p[j]-w;
      if (h < -.07) low++;
      if (Math.abs(h) <= .045) support++;
    }
    if (low <= n*.025 && support-3*low > score) {
      score = support-3*low;
      a = u; b = v; c = w;
    }
  }
  for (const q of [.005, .02, .05, .1, .16]) consider(0,0,sign*sorted[Math.floor(n*q)][k]);
  let state = 179;
  const pick = () => sorted[Math.floor(((state = state*16807 % 2147483647)/2147483647)*n*.24)];
  for (let t = 0; t < 128; t++) {
    const p = pick(), q = pick(), r = pick();
    const dx = q[i]-p[i], dy = q[j]-p[j], ex = r[i]-p[i], ey = r[j]-p[j];
    const area = dx*ey-dy*ex;
    if (Math.abs(area) < .1) continue;
    const u = sign*((q[k]-p[k])*ey-(r[k]-p[k])*dy)/area;
    const v = sign*((r[k]-p[k])*dx-(q[k]-p[k])*ex)/area;
    consider(u,v,sign*p[k]-u*p[i]-v*p[j]);
  }
  if (score < Math.max(24,n*.015)) return;
  const height = (p: Vector) => sign*p[k]-a*p[i]-b*p[j]-c;
  // Least squares on the consensus set, centered to avoid cancellation far from zero.
  for (let pass = 0; pass < 3; pass++) {
    const floor = sample.filter(p => Math.abs(height(p)) <= .045);
    const mean = (d:number) => floor.reduce((sum,p) => sum+p[d],0)/floor.length;
    const x = mean(i), y = mean(j), z = mean(k);
    let xx=0, yy=0, xy=0, xz=0, yz=0;
    for (const p of floor) {
      const dx = p[i]-x, dy = p[j]-y, dz = sign*(p[k]-z);
      xx += dx*dx; yy += dy*dy; xy += dx*dy; xz += dx*dz; yz += dy*dz;
    }
    const det = xx*yy-xy*xy;
    if (!(det > 0)) return;
    a = (xz*yy-yz*xy)/det; b = (yz*xx-xz*xy)/det;
    c = sign*z-a*x-b*y;
  }
  if (Math.hypot(a,b) > .2) return;
  // A ceiling can have more splats than a floor. Prefer the side with more
  // structure just above the plane. User review of orientation remains necessary.
  let near = 0, high = 0, below = 0, support = 0;
  for (const p of sample) {
    const h = height(p);
    if (Math.abs(h) < .045) support++;
    if (h < -.07) below++;
    if (h > .12 && h < .95) near++;
    if (h >= .95 && h < 1.78) high++;
  }
  if (below > .025*n || support < Math.max(24,n*.015)) return;
  const normal: Vector = [0,0,0];
  normal[i] = -a; normal[j] = -b; normal[k] = sign;
  const structure = Math.max(-support*.5, Math.min(support*.5, near-high));
  return {up, z:unit(normal), floor:c/Math.hypot(...normal), score:support + structure - 4*below};
}

function registration(sample: Vector[], options: ScanOptions) {
  const planes = axes.filter(axis => options.up === 'auto' || axis === options.up)
    .map(axis => planeFor(sample,axis)).filter(p => p !== undefined).sort((a,b) => b.score-a.score);
  if (!planes.length) throw Error('No stable floor found. Check scale and up direction, or rescan a level floor.');
  if (planes.length > 1 && planes[0].score-planes[1].score < sample.length*.015)
    throw Error('Ambiguous floor orientation. Choose the up direction and review the room.');
  const {z,floor,up} = planes[0];
  const y = unit(cross(z,Math.abs(z[0]) > .9 ? [0,1,0] : [1,0,0]));
  const x = cross(y,z);
  function extent(axis: Vector) {
    const coords = sample.map(p => dot(p,axis)).sort((a,b) => a-b);
    const trim = Math.floor(.003*coords.length);
    const lo = coords[trim], hi = coords[coords.length-1-trim];
    return {center:(lo+hi)/2,size:Math.ceil((hi-lo)/cell)};
  }
  const horizontal = extent(x), vertical = extent(y);
  const width = horizontal.size, height = vertical.size;
  if (Math.max(width,height)*cell > 60) throw Error('Room exceeds 60 m. Check scale or crop to a single room.');
  if (Math.min(width,height) < 7) throw Error(noPath);
  const matrix = [0,1,2].flatMap(i => [x[i]*options.scale,y[i]*options.scale,z[i]*options.scale,0]);
  matrix.push(-horizontal.center,-vertical.center,-floor,1);
  return {up, floor, matrix, width, height};
}

// -1 unknown, 0 observed floor, positive obstacle height. Any elevated return
// in the robot envelope blocks its whole cell, even if floor is also visible.
function evidence(points: Float32Array, {matrix:m,width:w,height:h}: ReturnType<typeof registration>) {
  const cells = new Float64Array(w*h).fill(-1);
  for (let t=0; t<points.length; t+=3) {
    const a = points[t], b = points[t+1], c = points[t+2];
    const x = Math.floor((a*m[0]+b*m[4]+c*m[8]+m[12])/cell+w/2);
    const y = Math.floor((a*m[1]+b*m[5]+c*m[9]+m[13])/cell+h/2);
    if (x<0 || y<0 || x>=w || y>=h) continue;
    const z = a*m[2]+b*m[6]+c*m[10]+m[14], index = y*w+x;
    if (z > .065 && z <= 1.95) cells[index] = Math.max(cells[index],z);
    else if (Math.abs(z) <= .05 && cells[index] < 0) cells[index] = 0;
  }
  return cells;
}

const edge = (index:number,size:number) => Number(((index-size/2)*cell).toFixed(5));

function rectangles(cells: Float64Array, w: number, h: number) {
  const unknown:number[][] = [], obstacles:number[][] = [];
  let previous = new Map<string,number[]>();
  for (let y = 0; y<h; y++) {
    const row = new Map<string,number[]>();
    for (let x=0; x<w;) {
      let top = cells[y*w+x];
      if (!top) { x++; continue; }
      const left = x++;
      while (x < w && Math.sign(cells[y*w+x]) === Math.sign(top)) top = Math.max(top,cells[y*w+x++]);
      const key = [left,x,Math.sign(top)].join(',');
      let rect = previous.get(key);
      if (!rect) {
        rect = [edge(left,w),edge(y,h),edge(x,w),0];
        (top > 0 ? obstacles : unknown).push(rect);
      }
      rect[3] = edge(y+1,h);
      if (top > 0) rect[4] = Math.max(rect[4] ?? 0,Math.ceil(top*100)/100);
      row.set(key,rect);
    }
    previous = row;
  }
  return {unknown,obstacles};
}

function compact(cells: Float64Array,w:number,h:number) {
  let boxes = rectangles(cells,w,h);
  for (let stride=2; boxes.obstacles.length+boxes.unknown.length>1200; stride*=2) {
    // Coarsening can only remove traversable floor, never fill in missing cells.
    for (let y=0; y<h; y+=stride) for (let x=0; x<w; x+=stride) {
      const end = Math.min(w,x+stride), bottom = Math.min(h,y+stride);
      let value = 0;
      for (let j=y; j<bottom; j++) for (let i=x; i<end; i++) {
        const v = cells[j*w+i];
        if (v < 0) value = -1;
        else if (value >= 0) value = Math.max(value,v);
      }
      for (let j=y; j<bottom; j++) cells.fill(value,j*w+x,j*w+end);
    }
    boxes = rectangles(cells,w,h);
  }
  return boxes;
}

function direct(start:number[],goal:number[],boxes:number[][],radius:number) {
  const dx = goal[0]-start[0], dy = goal[1]-start[1], length2 = dx*dx+dy*dy;
  return !boxes.some(rect => {
    if (rect[0] > Math.max(start[0],goal[0])+radius || rect[2] < Math.min(start[0],goal[0])-radius ||
        rect[1] > Math.max(start[1],goal[1])+radius || rect[3] < Math.min(start[1],goal[1])-radius) return false;
    let low = 0, high = 1;
    for (let d=0; d<2; d++) {
      const delta = goal[d]-start[d];
      const left = rect[d]-start[d], right = rect[d+2]-start[d];
      if (!delta) {
        if (left>0 || right<0) { low = 2; break; }
      } else {
        low = Math.max(low,Math.min(left/delta,right/delta));
        high = Math.min(high,Math.max(left/delta,right/delta));
      }
    }
    if (low<=high) return true;
    // Both endpoints are already clear. A near miss can only touch a corner
    // of the rectangle or an edge parallel to the path.
    for (const x of [rect[0],rect[2]]) for (const y of [rect[1],rect[3]]) {
      const u = x-start[0], v = y-start[1], along = u*dx+v*dy;
      if (along>=0 && along<=length2 && (u*dy-v*dx)**2 <= radius*radius*length2) return true;
    }
    return false;
  });
}

function suggest(cells:Float64Array,width:number,height:number,boxes:number[][],radius:number) {
  // Search half-cell positions, including the center of an even-width aisle.
  // For each row the disk overlaps, query a prefix sum of blocked cells over
  // its chord. Four-neighbor steps cannot jump a rectangle edge on this grid.
  const prefix = new Uint16Array((width+1)*height);
  for (let j=0; j<height; j++) for (let i=0; i<width; i++) {
    const k = j*(width+1)+i;
    prefix[k+1] = prefix[k]+Number(cells[j*width+i] !== 0);
  }
  const w = 2*width+1, h = 2*height+1, r = radius/cell, margin = Math.ceil(2*r);
  const free = new Uint8Array(w*h);
  for (let y=margin; y<h-margin; y++) {
    const chords = [];
    for (let j=Math.floor(y/2-r); j<=Math.floor(y/2+r); j++) {
      const dy = Math.max(j-y/2,y/2-j-1,0);
      chords.push({row:j*(width+1),span:Math.sqrt(r*r-dy*dy)});
    }
    for (let x=margin; x<w-margin; x++) {
      if (chords.every(({row,span}) => prefix[row+Math.floor(x/2-span)] === prefix[row+Math.floor(x/2+span)+1]))
        free[y*w+x] = 1;
    }
  }
  const point = (id:number) => [edge((id%w)/2,width),edge(Math.floor(id/w)/2,height)];
  const seen = new Uint8Array(free.length), queue = new Int32Array(free.length);
  const parent = new Int32Array(free.length);
  function sweep(start:number,mark:number) {
    let size = 1;
    queue[0] = start; seen[start] = mark;
    for (let p=0; p<size; p++) {
      const id = queue[p];
      for (const next of [id+1,id-1,id+w,id-w]) if (free[next] && seen[next] !== mark) {
        queue[size++] = next; seen[next] = mark; parent[next] = id;
      }
    }
    return size;
  }
  let best = 0, proposal;
  for (let p=0; p<free.length; p++) if (free[p] && !seen[p]) {
    const a = queue[sweep(p,1)-1], size = sweep(a,2), start = point(a);
    // Prefer a genuine detour to a diagonal in open space. Keep search bounded
    // even for scans with many small disconnected measured islands.
    for (let k=size-1; k>0; k-=Math.ceil(size/16)) {
      const b = queue[k], goal = point(b);
      const length = Math.hypot(goal[0]-start[0],goal[1]-start[1]);
      if (length < 1 || length+.25 <= best) continue;
      const straight = direct(start,goal,boxes,radius);
      const score = length + (straight ? 0 : .25);
      if (score <= best) continue;
      let first = goal;
      if (!straight) {
        // Face along the longest visible prefix of the grid route, rather than
        // the first axis-aligned step of a staircase approximation.
        const path = [b];
        while (parent[path.at(-1)!] !== a) path.push(parent[path.at(-1)!]);
        let j = path.length-1;
        for (let i=1; i<path.length; i+=Math.ceil(path.length/32)) {
          if (!direct(start,point(path[i]),boxes,radius)) continue;
          j = i;
          break;
        }
        first = point(path[j]);
      }
      best = score;
      proposal = {start,stops:{goal},headingDegrees:Math.atan2(first[1]-start[1],first[0]-start[0])*180/Math.PI};
    }
  }
  return proposal;
}

export function compileScan(points:Float32Array, options:ScanOptions) {
  if (!(points instanceof Float32Array) || points.length%3 || points.length<300 || points.length>30_000_000)
    throw Error('Expected 100 to 10 million XYZ splat centers.');
  if (!Number.isFinite(options.scale) || options.scale<=0) throw Error('Enter a positive scale in metres per unit.');
  if (options.up !== 'auto' && !axes.includes(options.up)) throw Error('Select a valid up direction.');
  const name = options.name.trim().slice(0,64);
  if (!name || /\p{C}/u.test(name)) throw Error('Give this room a short printable name.');
  const sample: Vector[] = [];
  // Seeded reservoir sampling avoids losing whole layers in interleaved scans.
  let seed = 137;
  for (let i=0; i<points.length; i+=3) {
    const x = points[i]*options.scale, y = points[i+1]*options.scale, z = points[i+2]*options.scale;
    if (!(Math.max(Math.abs(x),Math.abs(y),Math.abs(z)) <= 1e6)) throw Error('Invalid or non-finite splat coordinates.');
    const slot = i/3 < 8192 ? i/3 : Math.floor((seed = seed*16807 % 2147483647)/2147483647*(i/3+1));
    if (slot < 8192) sample[slot] = [x,y,z];
  }
  const reg = registration(sample,options);
  const {up,matrix,floor,width:w,height:h} = reg;
  const cells = evidence(points,reg);
  const coverage = cells.reduce((sum,v) => sum+Number(v>=0),0)/cells.length;
  const boxes = compact(cells,w,h);
  const bounds = [edge(0,w),edge(0,h),edge(w,w),edge(h,h)];
  const blocked = [...boxes.unknown,...boxes.obstacles];
  // Prefer the same buffered radii as the native planner. Leave room for gait
  // drift even when a narrower route would be mathematically collision-free.
  const route = suggest(cells,w,h,blocked,.58) ?? suggest(cells,w,h,blocked,.51);
  if (!route) throw Error(noPath);
  const manifest = {version:2 as const,name,units:'m' as const,scaleConfirmed:false,bounds,...boxes,...route};
  return {manifest,matrix,up,floor,coverage};
}
