import {createHash} from 'node:crypto';
import type {Plugin} from 'vite';
import verified from '../cloudflare/models/verified.json';

// Keep unpublished or revised models in the build until their exact bytes have
// been verified on the Worker. Local builds and Railway stay self-contained.
export function modelCDN(): Plugin {
  const remote = new Set(verified.hashes);
  const path = /^assets\/models\/([a-f0-9]{64}\.glb)$/;
  return {
    name:'morpheus-r2-models',
    apply:'build',
    enforce:'post',
    config(){
      return {
        build:{rollupOptions:{output:{assetFileNames(asset){
          if(asset.names.some(n=>n.endsWith('.glb'))){
            const digest=createHash('sha256').update(asset.source).digest('hex');
            if(remote.has(digest))return 'assets/models/'+digest+'.glb';
          }
          return 'assets/[name]-[hash][extname]';
        }}}},
        experimental:{renderBuiltUrl(filename){
          const match=path.exec(filename);
          if(match)return verified.origin+'/v1/'+match[1];
        }},
      };
    },
    generateBundle(_,bundle){
      for(const name of Object.keys(bundle))if(path.test(name))delete bundle[name];
    },
  };
}
