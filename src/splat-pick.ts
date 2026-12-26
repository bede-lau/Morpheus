import * as THREE from 'three';

/** Calls back for every splat of a scan, in the scan's own coordinates. */
export type EachSplat = (visit: (index: number, centre: THREE.Vector3, scales: THREE.Vector3, quaternion: THREE.Quaternion, opacity: number) => void) => void;

/**
 * The surface a person sees under the pointer: splats are blended front to back along the ray, as they are drawn, and the hit is where
 * half of the light is stopped. A plain ray test slips between thin splats and lands on whatever is behind them.
 */
export function visibleSurface(each: EachSplat, ray: THREE.Ray, keep: (centre: THREE.Vector3) => boolean = () => true): THREE.Vector3 | null {
  const found: { t: number; alpha: number }[] = [], turn = new THREE.Quaternion(), o = new THREE.Vector3(), d = new THREE.Vector3();
  each((_, centre, scales, quaternion, opacity) => {
    if (opacity < .02) return;
    const reach = 3 * Math.max(scales.x, scales.y, scales.z);
    if (ray.distanceSqToPoint(centre) > reach * reach || !keep(centre)) return;
    turn.copy(quaternion).invert(); const thin = reach * 1e-3;
    o.copy(ray.origin).sub(centre).applyQuaternion(turn); d.copy(ray.direction).applyQuaternion(turn);
    for (const axis of ['x', 'y', 'z'] as const) { const s = Math.max(scales[axis], thin); o[axis] /= s; d[axis] /= s; }
    const t = -o.dot(d) / d.lengthSq(), r2 = o.addScaledVector(d, t).lengthSq();
    if (t > 0 && r2 < 9) found.push({ t, alpha: Math.min(1, opacity) * Math.exp(-r2 / 2) });
  });
  found.sort((a, b) => a.t - b.t);
  let clear = 1;
  for (const { t, alpha } of found) { clear *= 1 - alpha; if (clear <= .5) return ray.at(t, new THREE.Vector3()); }
  return null;
}
