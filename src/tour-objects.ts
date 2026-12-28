import { getJson } from './backend';
import type { Asset } from './object-scene';

/** The object set that ships with the repository, so the tour and the object page work without the object service. */
const files = import.meta.glob('../output/simready/prepared/*/{model.glb,preview.jpg}', { query: '?url', import: 'default', eager: true }) as Record<string, string>;
const savedScene = import.meta.glob('../output/simready/scene.json', { import: 'default' });
const shipped = import.meta.glob('../output/simready/prepared/*/metadata.json', { import: 'default' }) as Record<string, () => Promise<Asset>>;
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

/** List the models to swap in, with the same fallback. Without the service nothing can be matched, saved or exported. */
export async function loadCatalogue(): Promise<{ assets: Asset[]; count: number; keyReady: boolean; live: boolean }> {
  try {
    const [data, status] = await Promise.all([getJson('/api/objects/catalogue'), getJson('/api/objects/status')]) as
      [{ assets: Asset[]; catalogueCount: number }, { decisionsConfigured: boolean }];
    live = true;
    return { assets: data.assets, count: data.catalogueCount, keyReady: status.decisionsConfigured, live };
  } catch {
    live = false;
    const assets = await Promise.all(Object.keys(shipped).sort().map(key => shipped[key]()));
    return { assets, count: assets.length, keyReady: false, live };
  }
}

export const objectFile = (assetId: string, file: 'model.glb' | 'preview.jpg') =>
  (live && !(import.meta.env?.VITE_MORPHEUS_VERCEL==='1' && file==='model.glb') ? undefined : files[`../output/simready/prepared/${assetId}/${file}`]) ?? `/api/objects/assets/${encodeURIComponent(assetId)}/${file}`;
