import { getJson } from './backend';

/** The object set that ships with the repository, so the tour runs without the object service. */
const files = import.meta.glob('../output/simready/prepared/*/{model.glb,preview.jpg}', { query: '?url', import: 'default', eager: true }) as Record<string, string>;
const savedScene = import.meta.glob('../output/simready/scene.json', { import: 'default' });
let live = false;

/** Read the user's saved objects. If the service does not answer, use the shipped set and say so with `live: false`. */
export async function loadTourObjects(): Promise<{ scene: unknown; live: boolean }> {
  try {
    const scene = await getJson('/api/objects/scene');
    live = true;
    return { scene, live };
  } catch (error) {
    const read = savedScene['../output/simready/scene.json'];
    if (!read) throw error;
    live = false;
    return { scene: await read(), live };
  }
}

export const objectFile = (assetId: string, file: 'model.glb' | 'preview.jpg') =>
  (live ? undefined : files[`../output/simready/prepared/${assetId}/${file}`]) ?? `/api/objects/assets/${encodeURIComponent(assetId)}/${file}`;
