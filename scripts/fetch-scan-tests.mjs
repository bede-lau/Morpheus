/** Optional public test data, kept outside the app and source control. */
import {fileURLToPath} from 'node:url';
import {fetchAsset} from './fetch-sample.mjs';

const directory=fileURLToPath(new URL('../.morpheus/training/scans/',import.meta.url));
const rooms=[
  ['elegant_library_with_fireplace',7707659,'c89fb6606929faf7cefcf2577f54fa141b1bceaf55af070d54f7b986fab96870'],
  ['warm_traditional_kitchen_interior',7642113,'93de2e34f8c34f9118e37895701b39a15ef51a0b16469c49e3f8412d185475f9'],
];
for(const [scene,bytes,sha256] of rooms){
  const url='https://wlt-ai-cdn.art/example_exports/'+scene+'/'+scene+'_500k.spz';
  await fetchAsset({name:scene+'.spz',bytes,sha256,url},directory);
}
const captures=[
  ['iPhone_room_120_no_outliers.splat',56131232,'4131ee3bd207e4a2cbad8a2452964077aa52af041fb4e7defd5ace2252a951a8'],
  ['museum1.splat',10286880,'d9b8bf7cfd27bd257ae3be54cc2ca1c2d2bc495e537520d2bf06dee872d93697'],
];
for(const [name,bytes,sha256] of captures){
  const url='https://huggingface.co/datasets/Carsamba/gaussian-splats/resolve/main/'+name;
  await fetchAsset({name,bytes,sha256,url},directory);
}
for(const [name,bytes,sha256] of [
  ['fireplace.spz',4377719,'f11fe4c9bbf0c5aaff9ce4886e59cc8e325f4bacca535a934eb0ab813b7437a0'],
  ['forge.spz',5966265,'cd2d0b27dad6d82bc6d74b2a0bb59b17dcb850a34b97fd968c4554533502c2e2'],
]){
  await fetchAsset({name,bytes,sha256,url:'https://sparkjs.dev/assets/splats/'+name},directory);
}
