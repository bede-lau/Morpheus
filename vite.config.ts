import {modelCDN} from './scripts/model-cdn';
import {connectorBundle} from './scripts/connector-bundle';
import { defineConfig, loadEnv } from 'vite';
import react from '@vitejs/plugin-react';
import { objectService } from './dev-services';
export default defineConfig(({mode})=>{
  // An optional second local worker keeps a long arm run independent of kitchen jobs.
  const armPort=Number(loadEnv(mode,process.cwd(),'MORPHEUS_ARM_PORT').MORPHEUS_ARM_PORT||8097);
  return {plugins:[react(),objectService(),connectorBundle(),process.env.VITE_MORPHEUS_VERCEL==='1'&&modelCDN()],server:{
    fs:{deny:['.env','.env.*','*.{crt,pem}','**/.git/**','**/.morpheus/**']},port:5174,
    proxy:{
      '/api/training/vision':{target:'http://127.0.0.1:8099',changeOrigin:false},
      '/api/training/so101':{target:'http://127.0.0.1:'+armPort,changeOrigin:false,
        rewrite:path=>path.replace('/api/training/so101','/api/training')},
      '/api/training':{target:'http://127.0.0.1:8097',changeOrigin:false},
      '/api/objects':'http://127.0.0.1:8001','/api':'http://127.0.0.1:8000'
    }
  },build:{chunkSizeWarningLimit:1200,copyPublicDir:false}};
});
