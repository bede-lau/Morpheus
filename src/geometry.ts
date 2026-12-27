/**
 * Reviewable collision proposals, not semantic reconstruction.
 * Coordinates are metres, right-handed Z-up. Sizes are full extents.
 * Dense surface samples are preferred; bare triangle vertices can miss surfaces.
 * The column approximation fills space below observed obstacles and cannot
 * represent openings under tables, overhangs, stairs, or moving parts.
 */
export type Vec3 = [number, number, number];
export type Quaternion = [number, number, number, number]; // w, x, y, z

export interface Collider {
  id: string;
  name: string;
  type: 'box';
  position: Vec3;
  size: Vec3;
  quaternion: Quaternion;
  source: 'geometry-proposal';
  role: 'floor' | 'obstacle';
  enabled: boolean;
}

export interface Bounds {
  min: Vec3;
  max: Vec3;
  center: Vec3;
  size: Vec3;
  pointCount: number;
}

export interface ProposalOptions {
  cellSize?: number;
  floorZ?: number;
  maxBoxes?: number;
  /** A known ceiling plane; exclude samples in its top 10 cm. */
  ceilingZ?: number;
  /** Minimum samples per occupied XY cell. Set to 1 for sparse geometry. */
  minPoints?: number;
  trimFraction?: number;
  floorThickness?: number;
  /** Ignore samples this close to the floor. Defaults to 8 cm. */
  floorClearance?: number;
}

const finite = (n: number) => Number.isFinite(n);
const round = (n: number) => Math.round(n * 1e6) / 1e6;
const quantile = (sorted: number[], fraction: number) => {
  const index = (sorted.length - 1) * fraction;
  const lo = Math.floor(index);
  return sorted[lo] + (sorted[Math.ceil(index)] - sorted[lo]) * (index - lo);
};

function validPoints(points: Float32Array): Vec3[] {
  if (points.length % 3 !== 0) throw new Error('Point data must contain complete XYZ triples.');
  const result: Vec3[] = [];
  for (let i = 0; i < points.length; i += 3) {
    const p: Vec3 = [points[i], points[i + 1], points[i + 2]];
    if (p.every(finite)) result.push(p);
  }
  if (!result.length) throw new Error('No finite 3D points were found.');
  return result;
}

function boundsOf(points: Vec3[], trimFraction: number): Bounds {
  if (!finite(trimFraction) || trimFraction < 0 || trimFraction >= 0.25) {
    throw new Error('trimFraction must be between 0 and 0.25 (exclusive).');
  }
  const axes = [0, 1, 2].map(axis => points.map(p => p[axis]).sort((a, b) => a - b));
  const min = axes.map(axis => quantile(axis, trimFraction)) as Vec3;
  const max = axes.map(axis => quantile(axis, 1 - trimFraction)) as Vec3;
  return {
    min, max,
    center: min.map((value, axis) => (value + max[axis]) / 2) as Vec3,
    size: min.map((value, axis) => max[axis] - value) as Vec3,
    pointCount: points.length,
  };
}

/** Percentile bounds suppress distant floaters; use trimFraction=0 for exact bounds. */
export function computeBounds(points: Float32Array, trimFraction = 0.01): Bounds {
  return boundsOf(validPoints(points), trimFraction);
}

/**
 * Display-only: bounds of the main room footprint. Builds an XY occupancy grid
 * and keeps the contiguous band of columns/rows whose occupancy is at least
 * `keep` of the busiest one, dropping thin exterior appendages (a garden seen
 * through a window, a strip of street) that percentile bounds keep. Z comes
 * from the points inside the kept footprint. Never used for exported geometry.
 */
export function roomFootprintBounds(points: Float32Array, trimFraction = 0.01, cellSize = 0.25, keep = 0.45): Bounds {
  const all = validPoints(points);
  const outer = boundsOf(all, trimFraction);
  const cell = Math.max(cellSize, outer.size[0] / 400, outer.size[1] / 400, 1e-6);
  const nx = Math.max(1, Math.ceil(outer.size[0] / cell)), ny = Math.max(1, Math.ceil(outer.size[1] / cell));
  const counts = new Uint32Array(nx * ny);
  for (const [x, y] of all) {
    const ix = Math.floor((x - outer.min[0]) / cell), iy = Math.floor((y - outer.min[1]) / cell);
    if (ix >= 0 && ix < nx && iy >= 0 && iy < ny) counts[iy * nx + ix]++;
  }
  const nonzero = [...counts].filter(n => n > 0);
  const threshold = Math.max(2, 0.1 * nonzero.reduce((sum, n) => sum + n, 0) / Math.max(1, nonzero.length));
  let x0 = 0, x1 = nx - 1, y0 = 0, y1 = ny - 1;
  // Expand from the busiest line while lines stay well occupied.
  const band = (occupancy: number[]) => {
    const best = occupancy.indexOf(Math.max(...occupancy)), limit = occupancy[best] * keep;
    let lo = best, hi = best;
    while (lo > 0 && occupancy[lo - 1] >= limit) lo--;
    while (hi < occupancy.length - 1 && occupancy[hi + 1] >= limit) hi++;
    return [lo, hi] as const;
  };
  for (let pass = 0; pass < 2; pass++) {
    const columns = Array.from({ length: x1 - x0 + 1 }, (_, i) => {
      let n = 0; for (let iy = y0; iy <= y1; iy++) if (counts[iy * nx + x0 + i] >= threshold) n++; return n;
    });
    const [cx0, cx1] = band(columns); x1 = x0 + cx1; x0 = x0 + cx0;
    const rows = Array.from({ length: y1 - y0 + 1 }, (_, i) => {
      let n = 0; for (let ix = x0; ix <= x1; ix++) if (counts[(y0 + i) * nx + ix] >= threshold) n++; return n;
    });
    const [ry0, ry1] = band(rows); y1 = y0 + ry1; y0 = y0 + ry0;
  }
  const minX = outer.min[0] + x0 * cell, maxX = Math.min(outer.max[0], outer.min[0] + (x1 + 1) * cell);
  const minY = outer.min[1] + y0 * cell, maxY = Math.min(outer.max[1], outer.min[1] + (y1 + 1) * cell);
  const inside = all.filter(([x, y]) => x >= minX && x <= maxX && y >= minY && y <= maxY);
  const z = boundsOf(inside.length ? inside : all, trimFraction);
  const min: Vec3 = [minX, minY, z.min[2]], max: Vec3 = [maxX, maxY, z.max[2]];
  return {
    min, max,
    center: min.map((value, axis) => (value + max[axis]) / 2) as Vec3,
    size: min.map((value, axis) => max[axis] - value) as Vec3,
    pointCount: inside.length,
  };
}

/** Lower-height histogram mode. A proposal only: user must verify the floor plane. */
export function estimateFloorZ(points: Float32Array): number {
  const zs = validPoints(points).map(p => p[2]).sort((a, b) => a - b);
  const low = quantile(zs, 0.01);
  const high = quantile(zs, 0.35);
  const binWidth = Math.max(0.02, (high - low) / 32);
  const bins = new Map<number, number[]>();
  for (const z of zs) {
    if (z < low || z > high) continue;
    const index = Math.floor((z - low) / binWidth);
    const values = bins.get(index) ?? [];
    values.push(z);
    bins.set(index, values);
  }
  let winner: number[] = [low];
  for (const values of bins.values()) if (values.length > winner.length) winner = values;
  return round(quantile(winner, 0.5));
}

/** Determine uniform scale from a measured reference; never infer metric scale from appearance. */
export function scaleFromMeasurement(a: Vec3, b: Vec3, distanceMeters: number): number {
  if (![...a, ...b, distanceMeters].every(finite) || distanceMeters <= 0) {
    throw new Error('Reference coordinates must be finite and measured distance must be positive.');
  }
  const measured = Math.hypot(...a.map((v, i) => v - b[i]));
  if (measured < 1e-8) throw new Error('Choose two distinct reference points.');
  return distanceMeters / measured;
}

/** Apply scale, rotation (wxyz), then translation. Invalid input points stay invalid. */
export function transformPoints(
  points: Float32Array,
  scale = 1,
  translation: Vec3 = [0, 0, 0],
  quaternion: Quaternion = [1, 0, 0, 0],
): Float32Array {
  if (points.length % 3) throw new Error('Point data must contain complete XYZ triples.');
  if (![scale, ...translation, ...quaternion].every(finite) || scale <= 0) {
    throw new Error('Transform must be finite and scale must be positive.');
  }
  const length = Math.hypot(...quaternion);
  if (length < 1e-8) throw new Error('Rotation quaternion must be nonzero.');
  const [w, x, y, z] = quaternion.map(v => v / length);
  const result = new Float32Array(points.length);
  for (let i = 0; i < points.length; i += 3) {
    const px = points[i] * scale, py = points[i + 1] * scale, pz = points[i + 2] * scale;
    // v' = v + 2w(q_xyz cross v) + 2(q_xyz cross (q_xyz cross v)).
    const tx = 2 * (y * pz - z * py), ty = 2 * (z * px - x * pz), tz = 2 * (x * py - y * px);
    result[i] = px + w * tx + y * tz - z * ty + translation[0];
    result[i + 1] = py + w * ty + z * tx - x * tz + translation[1];
    result[i + 2] = pz + w * tz + x * ty - y * tx + translation[2];
  }
  return result;
}

type Cell = { x: number; y: number; count: number; top: number };
type Rect = { x: number; y: number; width: number; depth: number; height: number };

function occupiedRectangles(points: Vec3[], bounds: Bounds, floor: number, cellSize: number,
  clearance: number, ceiling: number, minPoints: number): Rect[] {
  const cells = new Map<string, Cell>();
  const nx = Math.max(1, Math.ceil(bounds.size[0] / cellSize));
  const ny = Math.max(1, Math.ceil(bounds.size[1] / cellSize));
  for (const [x, y, z] of points) {
    if (x < bounds.min[0] || x > bounds.max[0] || y < bounds.min[1] || y > bounds.max[1]
      || z <= floor + clearance || z > bounds.max[2] || z >= ceiling) continue;
    const gx = Math.min(nx - 1, Math.floor((x - bounds.min[0]) / cellSize));
    const gy = Math.min(ny - 1, Math.floor((y - bounds.min[1]) / cellSize));
    const key = `${gx},${gy}`;
    const cell = cells.get(key) ?? { x: gx, y: gy, count: 0, top: floor };
    cell.count++;
    cell.top = Math.max(cell.top, z);
    cells.set(key, cell);
  }
  // Quantize upwards so merging never lowers observed obstacle height.
  const heights = new Map<string, number>();
  for (const [key, cell] of cells) {
    if (cell.count >= minPoints) heights.set(key, Math.ceil((cell.top - floor) / 0.1) * 0.1);
  }
  const consumed = new Set<string>();
  const rectangles: Rect[] = [];
  const sorted = [...cells.values()].sort((a, b) => a.y - b.y || a.x - b.x);
  for (const cell of sorted) {
    const key = `${cell.x},${cell.y}`;
    const height = heights.get(key);
    if (height === undefined || consumed.has(key)) continue;
    const matches = (x: number, y: number) => !consumed.has(`${x},${y}`) && heights.get(`${x},${y}`) === height;
    let width = 1, depth = 1;
    while (cell.x + width < nx && matches(cell.x + width, cell.y)) width++;
    outer: while (cell.y + depth < ny) {
      for (let dx = 0; dx < width; dx++) if (!matches(cell.x + dx, cell.y + depth)) break outer;
      depth++;
    }
    for (let dy = 0; dy < depth; dy++) for (let dx = 0; dx < width; dx++) consumed.add(`${cell.x + dx},${cell.y + dy}`);
    rectangles.push({ x: cell.x, y: cell.y, width, depth, height });
  }
  return rectangles;
}

/**
 * Produces one floor box and obstacle columns. No inferred perimeter walls:
 * inventing a closed perimeter would seal real doorways. If the box budget is
 * exceeded, coarsen the grid rather than silently dropping occupied cells.
 */
export function proposeColliders(points: Float32Array, options: ProposalOptions = {}): Collider[] {
  const samples = validPoints(points);
  const bounds = boundsOf(samples, options.trimFraction ?? 0.01);
  const floor = options.floorZ ?? estimateFloorZ(points);
  let cellSize = options.cellSize ?? 0.25;
  const budget = options.maxBoxes ?? 200;
  const minPoints = options.minPoints ?? 3;
  const thickness = options.floorThickness ?? 0.1;
  const clearance = options.floorClearance ?? 0.08;
  if (![floor, cellSize, budget, minPoints, thickness, clearance].every(finite)
    || cellSize <= 0 || !Number.isInteger(budget) || budget < 2
    || !Number.isInteger(minPoints) || minPoints < 1 || thickness <= 0 || clearance < 0) {
    throw new Error('Invalid proposal options: positive cell size/thickness, maxBoxes >= 2, minPoints >= 1 required.');
  }
  if (bounds.size[0] < 0.05 || bounds.size[1] < 0.05) throw new Error('The scan needs a nonzero floor footprint.');
  if (Math.max(...bounds.size) > 200) throw new Error('Scene exceeds 200 metres. Verify its scale and crop distant points.');
  if (floor > bounds.max[2] + 0.1) throw new Error('Floor is above all scan points. Verify floor height.');
  if (options.ceilingZ !== undefined && (!finite(options.ceilingZ) || options.ceilingZ <= floor + clearance)) {
    throw new Error('Ceiling must be finite and above the floor.');
  }
  // No automatic ceiling exclusion: a high shelf is not necessarily a ceiling.
  const ceiling = options.ceilingZ === undefined ? Infinity : options.ceilingZ - 0.1;
  let rectangles = occupiedRectangles(samples, bounds, floor, cellSize, clearance, ceiling, minPoints);
  for (let attempts = 0; rectangles.length + 1 > budget && attempts < 24; attempts++) {
    cellSize *= 1.35;
    rectangles = occupiedRectangles(samples, bounds, floor, cellSize, clearance, ceiling, minPoints);
  }
  if (rectangles.length + 1 > budget) throw new Error('Too many collision boxes. Crop the scan or increase maxBoxes.');
  const make = (id: string, name: string, role: 'floor' | 'obstacle', position: Vec3, size: Vec3): Collider => ({
    id, name, type: 'box', position: position.map(round) as Vec3, size: size.map(round) as Vec3,
    quaternion: [1, 0, 0, 0], source: 'geometry-proposal', role, enabled: true,
  });
  const result = [make('floor', 'Proposed floor', 'floor',
    [bounds.center[0], bounds.center[1], floor - thickness / 2],
    [bounds.size[0] + 0.1, bounds.size[1] + 0.1, thickness])];
  rectangles.forEach((rect, index) => {
    const x = bounds.min[0] + rect.x * cellSize;
    const y = bounds.min[1] + rect.y * cellSize;
    const width = Math.min(rect.width * cellSize, bounds.max[0] - x);
    const depth = Math.min(rect.depth * cellSize, bounds.max[1] - y);
    if (width <= 0 || depth <= 0) return;
    result.push(make(`obstacle_${index + 1}`, `Proposed obstacle ${index + 1}`, 'obstacle',
      [x + width / 2, y + depth / 2, floor + rect.height / 2], [width, depth, rect.height]));
  });
  return result;
}

/** The lowest height that a clear part of a surface has, and a box for each thing standing on it. Null when there is no such surface. */
function standing(points: number[][], cell = 0.02, step = 0.012): { level: number; things: { low: number[]; high: number[] }[] } | null {
  const [xs, ys, zs] = points, x0 = xs[0], y0 = ys[0];
  const grid = new Map<string, { top: number; at: [number, number]; members: number[] }>();
  for (let i = 0; i < zs.length; i++) {
    const at: [number, number] = [Math.floor((xs[i] - x0) / cell), Math.floor((ys[i] - y0) / cell)], key = at.join();
    const c = grid.get(key); if (!c) grid.set(key, { top: zs[i], at, members: [i] }); else { c.top = Math.max(c.top, zs[i]); c.members.push(i); }
  }
  const tops = [...grid.values()].map(c => c.top).sort((a, b) => a - b);
  let first = 0, count = 0;
  for (let i = 0, j = 0; i < tops.length; i++) { while (j < tops.length && tops[j] <= tops[i] + step) j++;
    if (j - i >= Math.max(20, .2 * tops.length) && j - i > count && (!count || tops[i] <= tops[first] + step)) { count = j - i; first = i; } }
  if (!count) return null;
  const level = tops[first + Math.floor(count / 2)], left = new Map([...grid].filter(([, c]) => c.top > level + step)), things: { low: number[]; high: number[] }[] = [];
  while (left.size) {
    const [start] = left.keys(), queue = [left.get(start)!], members: number[] = []; left.delete(start);
    for (const c of queue) { members.push(...c.members.filter(i => zs[i] > level + step / 2));
      for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) { const key = `${c.at[0] + dx},${c.at[1] + dy}`, next = left.get(key); if (next) { left.delete(key); queue.push(next); } } }
    if (members.length < 4) continue;
    const sides = [xs, ys, zs].map(v => members.map(i => v[i]));
    things.push({ low: [sides[0].reduce((a, b) => Math.min(a, b)), sides[1].reduce((a, b) => Math.min(a, b)), level], high: sides.map(v => v.reduce((a, b) => Math.max(a, b))) });
  }
  return { level, things };
}

/**
 * Proposed boxes are whole grid cells, rounded up. Pull their tops and free sides in to where the scan really ends, so a table top is as
 * high as the table and pieces of one surface are level. Something standing on a surface gets a box of its own instead of lifting all of it. Boxes only shrink, and a side moves only when it hangs over by more than 3 cm.
 */
export function fitToScan(boxes: Collider[], points: ArrayLike<number>, hang = 0.03): Collider[] {
  const quantile = (v: number[], q: number) => v[Math.min(v.length - 1, Math.max(0, Math.round(q * (v.length - 1))))];
  const tops: { box: Collider; top: number; area: number }[] = [];
  const extra: Collider[] = [];
  const next = boxes.map(box => {
    if (box.role === 'floor' || (box.quaternion && Math.abs(box.quaternion[0]) < 1 - 1e-9)) return box;
    const low = box.position.map((v, i) => v - box.size[i] / 2), high = box.position.map((v, i) => v + box.size[i] / 2), inside: number[][] = [[], [], []];
    for (let i = 0; i + 2 < points.length; i += 3) {
      if (points[i + 2] < low[2] + 0.02 || [0, 1, 2].some(k => points[i + k] < low[k] - 1e-6 || points[i + k] > high[k] + 1e-6)) continue;
      for (let k = 0; k < 3; k++) inside[k].push(points[i + k]);
    }
    if (inside[0].length < 24) return box;
    const seen = standing(inside);
    inside.forEach((v, k) => { inside[k] = [...v].sort((a, b) => a - b); });
    for (const k of [0, 1]) {
      const a = quantile(inside[k], .002), b = quantile(inside[k], .998);
      if (b - a > .02) { if (a - low[k] > hang) low[k] = a; if (high[k] - b > hang) high[k] = b; }
    }
    let top = quantile(inside[2], .99);
    if (seen && seen.things.length && seen.things.length <= 12 && seen.level - low[2] > .02) {
      top = seen.level;
      seen.things.forEach((t, n) => { const size = t.high.map((v, i) => Math.max(v - t.low[i], .01)) as Vec3;
        extra.push({ ...box, id: `${box.id}_on${n + 1}`, name: `${box.name}, thing ${n + 1}`, position: t.low.map((v, i) => v + size[i] / 2) as Vec3, size }); });
    }
    if (top - low[2] > .02) high[2] = Math.min(high[2], top);
    const fitted: Collider = { ...box, position: low.map((v, i) => (v + high[i]) / 2) as Vec3, size: low.map((v, i) => high[i] - v) as Vec3 };
    tops.push({ box: fitted, top: high[2], area: fitted.size[0] * fitted.size[1] });
    return fitted;
  });
  tops.sort((a, b) => a.top - b.top);
  for (let i = 0; i < tops.length;) {
    let j = i + 1; while (j < tops.length && tops[j].top - tops[i].top < .012) j++;
    const same = tops.slice(i, j), level = same.reduce((best, t) => t.area > best.area ? t : best).top;
    for (const { box, top } of same) { const bottom = box.position[2] - box.size[2] / 2; if (top !== level) { box.size[2] = level - bottom; box.position[2] = (level + bottom) / 2; } }
    for (const thing of extra) for (const { box } of same) if (thing.id.startsWith(box.id + '_on')) {
      const top = thing.position[2] + thing.size[2] / 2; thing.size[2] = Math.max(.01, top - level); thing.position[2] = level + thing.size[2] / 2; }
    i = j;
  }
  return [...next, ...extra];
}
