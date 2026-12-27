import {createHash} from 'node:crypto';
import {readdir,readFile,writeFile} from 'node:fs/promises';
import {gzipSync} from 'node:zlib';

const url='https://wlt-ai-cdn.art/example_exports/rustic_kitchen_with_natural_light/rustic_kitchen_with_natural_light_collider.glb';
const response=await fetch(url,{signal:AbortSignal.timeout(60000)});
if(!response.ok)throw new Error(`Kitchen collider returned HTTP ${response.status}`);
const asset=Buffer.from(await response.arrayBuffer());
const digest=createHash('sha256').update(asset).digest('hex');
if(digest!=='38b9f692edeb671b7106f3e36cfe7f4c55be20e98fe90c014a8714b09874f6fa'){
  throw new Error('Kitchen collider checksum did not match the deployed fixture');
}
await writeFile(new URL('../output/kitchen/collider.glb',import.meta.url),asset);
const prepared=new URL('../output/simready/prepared/',import.meta.url);
for(const asset of await readdir(prepared,{withFileTypes:true})){
  if(!asset.isDirectory())continue;
  // The measured book already ships as visual.obj.gz, without a visual.obj to compress.
  if(!(await readdir(new URL(`${asset.name}/`,prepared))).includes('visual.obj'))continue;
  const mesh=new URL(`${asset.name}/visual.obj`,prepared);
  await writeFile(new URL(`${mesh.href}.gz`),gzipSync(await readFile(mesh)));
}
