import React from 'react';
import type { ComponentType } from 'react';
import { apiHeaders, HOSTED, ownerNamespace, type LocalView } from './hosted';
import { createRoot } from 'react-dom/client';

// A random browser-local bearer ID keeps hosted saves separate without an account.
const visitorKey = 'morpheus-visitor-v1';
const randomVisitor = () => Array.from(crypto.getRandomValues(new Uint8Array(32)), n => n.toString(16).padStart(2, '0')).join('');
const localVisitor = () => {
  try {
    const stored = localStorage.getItem(visitorKey);
    // Existing saves remain readable even if the browser can no longer write.
    if (stored && /^[0-9a-f]{64}$/.test(stored)) return stored;
    const visitor = randomVisitor();
    localStorage.setItem(visitorKey, visitor);
    return visitor;
  } catch { return randomVisitor(); }
};
const siteOrigin = 'https://morpheus-robot-simulation.bedelau59.chatgpt.site';
const visitor = window.parent === window ? Promise.resolve(localVisitor()) : new Promise<string>(resolve => {
  let settled = false;
  const finish = (value: string) => {
    if (settled) return;
    settled = true;
    window.removeEventListener('message', receive);
    resolve(value);
  };
  const receive = (event: MessageEvent) => {
    if (event.origin === siteOrigin && event.source === window.parent && event.data?.type === 'morpheus-visitor' && /^[0-9a-f]{64}$/.test(event.data?.visitor)) finish(event.data.visitor);
  };
  window.addEventListener('message', receive);
  window.parent.postMessage({type: 'morpheus-visitor-request'}, siteOrigin);
  setTimeout(() => finish(localVisitor()), 1500);
});
const nativeFetch = globalThis.fetch.bind(globalThis);
globalThis.fetch = async (input, init) => {
  const url = new URL(input instanceof Request ? input.url : String(input), location.href);
  if (url.origin !== location.origin || !url.pathname.startsWith('/api/')) return nativeFetch(input, init);
  const headers = apiHeaders(url, location.origin, HOSTED, await visitor, input instanceof Request ? input.headers : undefined, init?.headers);
  if (HOSTED && headers.has('X-Morpheus-Worker')) init = { ...init, redirect: 'error' };
  if(import.meta.env.VITE_MORPHEUS_VERCEL==='1'&&typeof init?.body==='string'&&init.body.length>1_000_000){
    const {gzipSync,strToU8}=await import('fflate');
    const body=gzipSync(strToU8(init.body));
    headers.set('X-Morpheus-Body-Encoding','gzip');
    return nativeFetch(input,{...init,headers,body:new Blob([body.slice().buffer])});
  }
  return nativeFetch(input, { ...init, headers });
};

const view=new URLSearchParams(location.search).get('view');
const root=()=>document.getElementById('root')!;
// Embedded and top-level visits must use the same owner for requests and saved run IDs.
const ownerKey = HOSTED ? visitor.then(ownerNamespace).catch(() => randomVisitor()) : undefined;
// Views that need the loopback MuJoCo workers show a setup handoff on hosted
// builds; everywhere else they load exactly as before.
const gated=(kind:LocalView,load:()=>Promise<{default:ComponentType}>)=>{
  if(HOSTED){void import('./local-worker').then(({WorkerHandoff})=>createRoot(root()).render(<WorkerHandoff kind={kind}/>));return;}
  void load().then(({default:View})=>createRoot(root()).render(<View/>));
};
// `/` is home; the page map is in docs/DESIGN.md.
if (view === 'robots') {
  void import('./robot-library').then(({ default: RobotLibrary }) => {
    createRoot(root()).render(<RobotLibrary/>);
  });
} else if (view === 'crossing') {
  gated('crossing',()=>import('./crossing'));
} else if (view === 'vision') {
  gated('vision',()=>import('./vision'));
} else if (view === 'discover') {
  if (HOSTED) {
    void Promise.all([import('./local-worker'),ownerKey]).then(([{ HostedDiscovery },key])=>
      createRoot(root()).render(<HostedDiscovery ownerKey={key}/>));
  } else {
    void import('./discovery-view').then(({default: Discovery})=>createRoot(root()).render(<Discovery/>));
  }
} else if (view === 'train' && new URLSearchParams(location.search).get('robot')==='so101') {
  void import('./so101-training').then(({default:Arm})=>createRoot(root()).render(<Arm/>));
} else if (view === 'train') {
  gated('train',()=>import('./training'));
} else if (view === 'objects') {
  void import('./object-workspace').then(({ default: Objects }) => {
    createRoot(document.getElementById('root')!).render(<Objects/>);
  });
} else if (view === 'builder') {
  void import('./builder');
} else if (view === 'workspace') {
  void Promise.all([import('./workspace'), ownerKey]).then(([{ default: Workspace },key]) => {
    createRoot(root()).render(<Workspace ownerKey={key}/>);
  });
} else if (view !== 'demo') {
  void Promise.all([import('./home'), ownerKey]).then(([{ default: Home },key]) => {
    createRoot(root()).render(<Home ownerKey={key}/>);
  });
} else {
  void import('./demo').then(({ default: Demo }) => {
    createRoot(document.getElementById('root')!).render(<Demo/>);
  });
}
