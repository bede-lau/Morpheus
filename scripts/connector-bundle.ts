import {readFileSync} from 'node:fs';
import {gzipSync} from 'node:zlib';
import type {Plugin} from 'vite';

// Pack source only. Never include environment files, user scans, weights or run data.
export function connectorSource(){
  const read=(p:string)=>readFileSync(p,'utf8');
  const files=['requirements-training.txt','requirements-warp.txt','extensions/capture/arm.py',
    'pipeline/__init__.py','pipeline/export.py'];
  const modules=['agents','compute','connector','environment','health','learning','modal_runner',
    'native_ppo','physics','plan','preflight','prepare','server','so101','so101_camera','so101_ppo',
    'so101_warp','steering','trial'];
  for(const name of modules)files.push('pipeline/training/'+name+'.py');
  const data=JSON.stringify(Object.fromEntries(files.map(p=>[p,read(p)])));
  return read('scripts/connector-template.py').replace('__MORPHEUS_PAYLOAD__',gzipSync(data).toString('base64'));
}
export function connectorBundle():Plugin{
  const fileName='morpheus-connect.py';
  return {name:'morpheus-connect',
    configureServer(server){
      server.middlewares.use('/'+fileName,(_req,res)=>{
        res.setHeader('Content-Disposition','attachment; filename='+fileName);
        res.end(connectorSource());
      });
    },
    generateBundle(){this.emitFile({type:'asset',fileName,source:connectorSource()});}
  };
}
