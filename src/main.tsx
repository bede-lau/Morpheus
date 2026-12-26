import React from 'react';
import { createRoot } from 'react-dom/client';

// A random browser-local bearer ID keeps hosted saves separate without an account.
const visitorKey = 'morpheus-visitor-v1';
const randomVisitor = () => Array.from(crypto.getRandomValues(new Uint8Array(32)), n => n.toString(16).padStart(2, '0')).join('');
const localVisitor = () => {
  try {
    const stored = localStorage.getItem(visitorKey);
    const visitor = stored && /^[0-9a-f]{64}$/.test(stored) ? stored : randomVisitor();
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
  const headers = new Headers(input instanceof Request ? input.headers : undefined);
  new Headers(init?.headers).forEach((value, key) => headers.set(key, value));
  headers.set('X-Morpheus-Visitor', await visitor);
  if(import.meta.env.VITE_MORPHEUS_VERCEL==='1'&&typeof init?.body==='string'&&init.body.length>1_000_000){
    const {gzipSync,strToU8}=await import('fflate');
    const body=gzipSync(strToU8(init.body));
    headers.set('X-Morpheus-Body-Encoding','gzip');
    return nativeFetch(input,{...init,headers,body:new Blob([body.slice().buffer])});
  }
  return nativeFetch(input, { ...init, headers });
};

const view=new URLSearchParams(location.search).get('view');
// `/` is home; the page map is in docs/DESIGN.md.
if (view === 'robots') {
  void import('./robot-library').then(({ default: RobotLibrary }) => {
    createRoot(document.getElementById('root')!).render(<RobotLibrary/>);
  });
} else if (view === 'crossing') {
  void import('./crossing').then(({default: Crossing})=>{
    createRoot(document.getElementById('root')!).render(<Crossing/>);
  });
} else if (view === 'vision') {
  void import('./vision').then(({default: Vision})=>{
    createRoot(document.getElementById('root')!).render(<Vision/>);
  });
} else if (view === 'discover') {
  void import('./discovery-view').then(({default: Discovery})=>{
    createRoot(document.getElementById('root')!).render(<Discovery/>);
  });
} else if (view === 'train' && new URLSearchParams(location.search).get('robot')==='so101') {
  void import('./so101-training').then(({default: ArmTraining})=>{
    createRoot(document.getElementById('root')!).render(<ArmTraining/>);
  });
} else if (view === 'train') {
  void import('./training').then(({ default: Training }) => {
    createRoot(document.getElementById('root')!).render(<Training/>);
  });
} else if (view === 'objects') {
  void import('./object-workspace').then(({ default: Objects }) => {
    createRoot(document.getElementById('root')!).render(<Objects/>);
  });
} else if (view === 'builder') {
  void import('./builder');
} else if (view === 'workspace') {
  void import('./workspace').then(({ default: Workspace }) => {
    createRoot(document.getElementById('root')!).render(<Workspace/>);
  });
} else if (view !== 'demo') {
  void import('./home').then(({ default: Home }) => {
    createRoot(document.getElementById('root')!).render(<Home/>);
  });
} else {
  void import('./demo').then(({ default: Demo }) => {
    createRoot(document.getElementById('root')!).render(<Demo/>);
  });
}
