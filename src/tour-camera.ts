import { Vector3 } from 'three';

type Footprint = { min: Vector3; max: Vector3 };

/** Approach from inside the walls. A scan with no mesh can include points far above the ceiling. */
export function closeUpEye(target: Vector3, heading: Vector3, distance: number, bounds: Footprint | null, scanFloor?: number) {
  const h = heading.clone().setZ(0).normalize();
  const inward = bounds ? bounds.min.clone().lerp(bounds.max,.5).sub(target).setZ(0) : new Vector3();
  const flat = inward.lengthSq() > .04 ? inward.normalize().multiplyScalar(.7).addScaledVector(h,.3).normalize() : h;
  const edge = bounds ? Math.min(target.x-bounds.min.x,bounds.max.x-target.x,target.y-bounds.min.y,bounds.max.y-target.y) : Infinity;
  const dir = flat.multiplyScalar(edge < .9 ? .38 : .8).setZ(1).normalize();
  const eye = target.clone().addScaledVector(dir,distance);
  if (bounds) for (const axis of ['x','y'] as const) {
    const low = bounds.min[axis], high = bounds.max[axis], span = high-low;
    const inset = Math.min(span/2, scanFloor === undefined ? .35 : Math.max(.35,span/4));
    eye[axis] = Math.max(low+inset, Math.min(high-inset,eye[axis]));
  }
  if (scanFloor !== undefined) eye.z = Math.min(eye.z,scanFloor+2);
  return eye;
}
