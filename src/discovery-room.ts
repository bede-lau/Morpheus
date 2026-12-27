import * as THREE from 'three';
import { SparkRenderer, SplatEdit, SplatEditRgbaBlendMode, SplatEditSdf, SplatEditSdfType, SplatFileType, SplatMesh } from '@sparkjsdev/spark';
import { createSplatCutaway } from './cutaway';
import { drawnSize, objectNode, slicedMesh, solidMesh, SOLID_ORDER } from './room-objects';
import { scanUrl } from './rooms';
import type { MeasuredObject, MeasuredProp, OwnRoomScene } from './discovery-player';

const place = (node: THREE.Object3D, position: readonly number[], q: readonly number[]) => { node.position.fromArray(position); node.quaternion.set(q[1], q[2], q[3], q[0]); };

/** A measured room behind a run: the scan in the robot's frame with the replaced things hidden, and the shapes the robot can really touch. */
export function ownRoomLayer(scene: THREE.Scene, view: THREE.WebGLRenderer, data: OwnRoomScene, invalidate: () => void, fail: (message: string) => void) {
  let disposed = false, solid = false, missing = false;
  const spark = new SparkRenderer({ renderer: view, maxStdDev: 2.7, onDirty: () => { if (!disposed) invalidate(); } });
  const fileType = { spz: SplatFileType.SPZ, ply: SplatFileType.PLY, splat: SplatFileType.SPLAT }[data.scan.format];
  const room = new SplatMesh({ url: scanUrl(data.name), fileName: data.scan.fileName, fileType, raycastable: false });
  new THREE.Matrix4().fromArray(data.scan.matrix).decompose(room.position, room.quaternion, room.scale);
  scene.add(spark, room); room.updateMatrixWorld(true);
  const cut = createSplatCutaway(room, data.height + 1.15); cut.setEnabled(true);
  if (data.scan.sites.length) {
    const edit = new SplatEdit({ rgbaBlendMode: SplatEditRgbaBlendMode.MULTIPLY, softEdge: 0 });
    for (const site of data.scan.sites) { const mask = new SplatEditSdf({ type: SplatEditSdfType.BOX, opacity: 0 }); place(mask, site.position, site.quaternion); mask.scale.fromArray(site.size).multiplyScalar(.5); edit.add(mask); }
    edit.updateMatrixWorld(true); room.edits = [...(room.edits ?? []), edit]; room.updateVersion();
  }
  const shapes = new THREE.Group(), glass = new THREE.MeshStandardMaterial({ color: '#d9822b', transparent: true, opacity: .32, depthWrite: false }), plain = new THREE.MeshStandardMaterial({ color: '#b9b3a6', roughness: .9 });
  const walls = data.statics.map(([, position, quaternion, dimensions]) => { const mesh = solidMesh({ dimensions, shape: 'box', rgba: [] }, glass); mesh.renderOrder = SOLID_ORDER; place(mesh, position, quaternion); shapes.add(mesh); return mesh; });
  scene.add(shapes);
  const nodes = new Map<string, ReturnType<typeof objectNode> & { shell: THREE.Mesh }>();
  const sizes: Record<string, number[]> = {};
  // Measured from the drawn triangles, for scripts/calibrated-room-browser.py.
  const note = (id: string) => { const n = nodes.get(id); if (n?.node.children.length) { sizes[id] = drawnSize(n.node); view.domElement.dataset.drawnSizes = JSON.stringify(sizes); } };
  function show(id: string, item: MeasuredObject, position: readonly number[], quaternion: readonly number[], ident?: string) {
    let entry = nodes.get(id);
    if (!entry) {
      const node = objectNode({ assetId: item.asset, dimensions: item.dimensions, shape: item.shape, rgba: item.rgba }, () => { if (!disposed) { note(id); invalidate(); } }, () => { if (!disposed) fail('An object model could not load, so its plain shape is shown.'); });
      const slices = ident ? data.solids?.[ident] : undefined, shell = slices ? slicedMesh(slices, item.dimensions, glass) : solidMesh(item, glass); shell.renderOrder = SOLID_ORDER; entry = Object.assign(node, { shell }); nodes.set(id, entry); scene.add(node.node, shell); note(id);
    }
    entry.node.visible = true; place(entry.node, position, quaternion); place(entry.shell, position, quaternion); entry.shell.scale.fromArray(item.dimensions).multiplyScalar(1.004); entry.shell.visible = solid;
  }
  const shapesShown = () => { shapes.visible = solid || missing; for (const wall of walls) wall.material = missing && !solid ? plain : glass; for (const n of nodes.values()) n.shell.visible = solid && n.node.visible; invalidate(); };
  for (const o of data.fixed) show('fixed-' + o.ident, o, [...o.xy, o.half_height], o.quaternion, o.ident);
  shapesShown();
  room.initialized.then(() => { if (!disposed) { view.domElement.dataset.room = 'ready'; invalidate(); } })
    .catch(() => { if (!disposed) { missing = true; shapesShown(); fail('The scan could not load. The solid shapes are shown instead.'); } });
  return {
    draw(props?: MeasuredProp[]) {
      for (const [id, n] of nodes) if (!id.startsWith('fixed-')) { n.node.visible = false; n.shell.visible = false; }
      if (props) for (const p of props) show(p.name, { ...p, shape: data.objects.find(o => o.name === p.name)?.shape ?? 'box' }, p.pos, p.quat, p.id);
      else for (const o of data.objects) show(o.name, o, [...o.xy, data.height + o.half_height], o.quaternion, o.ident);
    },
    setSolid(on: boolean) { solid = on; shapesShown(); },
    dispose() { disposed = true; cut.dispose(); scene.remove(room, spark, shapes); room.dispose(); spark.dispose(); for (const n of nodes.values()) { n.dispose(); n.shell.removeFromParent(); n.shell.geometry.dispose(); } for (const w of walls) w.geometry.dispose(); glass.dispose(); plain.dispose(); },
  };
}
