/** Measured rooms kept by the simulator on this computer. The worker owns the rules; this file only talks to it. */
import type { Collider, Vec3 } from './types';

export type Distance = { name: string; a: Vec3; b: Vec3; metres: number; sigmaM?: number };
export type UpAxis = 'x' | '-x' | 'y' | '-y' | 'z' | '-z';
export type RoomObject = { id: string; label: string; assetId: string | null; position: Vec3; quaternion: [number, number, number, number]; dimensions: Vec3;
  shape: 'box' | 'cylinder' | 'ellipsoid' | null; massKg: number; inertia: Vec3; friction: Vec3; movable: boolean; rgba: number[]; estimates: string[]; reviewed: boolean;
  replaces: { position: Vec3; size: Vec3; surfaceZ: number } | null };
export type Calibration = { status: 'measured' | 'unknown'; base: number[]; references: Distance[]; check: Distance | null; scale?: number; matrix?: number[];
  residual?: { rmsM: number; maxM: number; perReferenceM: number[] }; checkResult?: { measuredM: number; predictedM: number; errorM: number; toleranceM: number; passed: boolean } | null };
export type RoomRecord = { id: string; name: string; revision: number; digest: string; savedAt: string; source: { fileName: string; sha256: string; format: string; axes: { up: UpAxis } };
  calibration: Calibration; environment: { colliders: Collider[]; reviewed: boolean }; statics: Collider[]; objects: RoomObject[] };
export type RoomProblem = { code: string; message: string; fix: string; object?: string; action?: 'rest' };
export type RoomCheck = { ready: boolean; digest: string; problems: RoomProblem[]; warnings: string[]; workArea: { examples: string[]; objects: string[]; outOfReach: string[] } | null };
export type RoomSummary = { id: string; name: string; revision: number; digest: string; savedAt: string; objects: string[]; measured: boolean; scan: string };

const api = '/api/training/rooms';
export const isRoomId = (value: unknown): value is string => typeof value === 'string' && /^room-[0-9a-f]{12}$/.test(value);
export class RoomsOffline extends Error {}

async function call<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(api + path, options).catch(() => { throw new RoomsOffline('The simulator isn’t running.'); });
  if (!response.ok) {
    const failure = await response.json().catch(() => null) as { error?: string } | null;
    if (!failure && response.status >= 500) throw new RoomsOffline('The simulator isn’t running.');
    throw new Error(failure?.error ?? `The simulator returned ${response.status}.`);
  }
  return response.json();
}
const post = (body: unknown): RequestInit => ({ method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });

export const listRooms = () => call<RoomSummary[]>('');
export const readRoom = (id: string) => call<RoomRecord>('/' + id);
export const uploadScan = (scan: Blob, name: string) => call<{ sha256: string; bytes: number; format: string }>('/scans?name=' + encodeURIComponent(name), { method: 'PUT', body: scan });
export const createRoom = (room: unknown) => call<RoomRecord>('', post(room));
/** Saves the next version. The worker refuses when someone else saved in between. */
export const changeRoom = (room: Pick<RoomRecord, 'id' | 'digest'>, change: Record<string, unknown>) => call<RoomRecord>('/' + room.id, post({ baseDigest: room.digest, ...change }));
export const checkRoom = (room: Pick<RoomRecord, 'id' | 'digest'>) => call<RoomCheck>(`/${room.id}/check`, post({ digest: room.digest }));
export const scanUrl = (id: string) => `${api}/${id}/scan`;

const length = (d: Distance) => Math.hypot(d.a[0] - d.b[0], d.a[1] - d.b[1], d.a[2] - d.b[2]);
/** Metres per scan unit that fits all distances best, or null. Mirrors `calibrate` in pipeline/calibrated_room.py, which decides. */
export function fitDistances(references: Distance[]): number | null {
  let top = 0, bottom = 0;
  for (const r of references) { const d = length(r), w = (r.sigmaM ?? .005) ** -2; top += w * d * r.metres; bottom += w * d * d; }
  return bottom > 0 && top > 0 ? top / bottom : null;
}
/** How far each distance is off, in metres, once the scan has this scale. */
export const offBy = (d: Distance, scale: number) => scale * length(d) - d.metres;
export const allowedFit = (metres: number) => Math.max(.02, .015 * metres);
export const allowedCheck = (metres: number) => Math.max(.015, .01 * metres);

/** Two lengths that agree and a third that confirms them. The worker decides again when the room is saved. */
export const measuredWell = (references: Distance[], check: Distance | null, scale: number) => references.length >= 2 && !!check
  && references.every(r => Math.abs(offBy(r, scale)) <= allowedFit(r.metres)) && Math.abs(offBy(check, scale)) <= allowedCheck(check.metres);

const words: Record<string, string> = { massKg: 'weight', inertia: 'balance', friction: 'grip', shape: 'solid shape', dimensions: 'size' };
/** The fields of an object nobody measured, in plain words. */
export const estimatedWords = (o: Pick<RoomObject, 'estimates'>) => o.estimates.map(e => words[e] ?? e);
export const centimetres = (d: readonly number[]) => d.map(v => Number((v * 100).toFixed(1))).join(' × ') + ' cm';
/** Where in the app a problem can be fixed. */
export function fixPlace(problem: RoomProblem, id: string): { label: string; href: string } {
  return problem.object || problem.code === 'no_workspace' ? { label: 'Open the objects', href: `/?view=objects&room=${id}` } : { label: 'Open the Room builder', href: `/?view=builder&room=${id}` };
}
/** Objects after the room was measured again: same real size, standing at the matching place, and to be checked again. */
export function rescaled(objects: RoomObject[], ratio: number): RoomObject[] {
  const all = (v: Vec3) => v.map(x => x * ratio) as Vec3;
  return objects.map(o => { const half = o.dimensions[2] / 2, [x, y, z] = o.position;
    return { ...o, reviewed: false, position: [x * ratio, y * ratio, (z - half) * ratio + half], replaces: o.replaces && { position: all(o.replaces.position), size: all(o.replaces.size), surfaceZ: o.replaces.surfaceZ * ratio } }; });
}
/** The part of the scan that disappears where an object was replaced: from the surface up, never below it. */
export function hiddenBox({ position, size, surfaceZ }: NonNullable<RoomObject['replaces']>, margin = .01): { position: Vec3; size: Vec3 } {
  const top = position[2] + size[2] / 2 + margin;
  return { position: [position[0], position[1], (surfaceZ + top) / 2], size: [size[0] + 2 * margin, size[1] + 2 * margin, Math.max(.001, top - surfaceZ)] };
}
