import { isOwnRoom, rooms, type Room, type Run } from '../discovery-player';

/** Finished discovery runs, remembered in this browser only. The worker has no endpoint that lists them. */
export type Recent = { id: string; room: Room; task: string; status: 'passed' | 'failed'; passed: number; total: number; at: number };
const key = 'morpheus-recent-runs';
export function parseRecent(raw: string | null): Recent[] {
  try {
    const list: unknown = JSON.parse(raw ?? '[]');
    return Array.isArray(list) ? list.filter((r): r is Recent => !!r && /^[0-9a-f]{24}$/.test(r.id) && typeof r.task === 'string'
      && ((rooms as readonly string[]).includes(r.room) || isOwnRoom(r.room)) && ['passed', 'failed'].includes(r.status) && Number.isFinite(r.at)
      && Number.isFinite(r.passed) && Number.isFinite(r.total)).slice(0, 8) : [];
  } catch { return []; }
}
export function addRecent(list: Recent[], run: Run, at: number): Recent[] {
  if (run.status === 'refine') return list;
  const old = list.find(r => r.id === run.id);
  const entry: Recent = { id: run.id, room: run.room, task: run.task, status: run.status, passed: run.revalidation.passed, total: run.revalidation.total, at: old?.at ?? at };
  return old ? list.map(r => r.id === run.id ? entry : r) : [entry, ...list].slice(0, 8);
}
export function readRecent(): Recent[] { try { return parseRecent(localStorage.getItem(key)); } catch { return []; } }
export function saveRecent(run: Run): Recent[] {
  const next = addRecent(readRecent(), run, Date.now());
  try { localStorage.setItem(key, JSON.stringify(next)); } catch { /* storage unavailable */ }
  return next;
}
