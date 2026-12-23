import React from 'react';
import { createRoot } from 'react-dom/client';

const view=new URLSearchParams(location.search).get('view');
// `/` (and the `?view=demo` alias) is the showpiece demo; the full workspace lives at `?view=workspace`.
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
} else {
  void import('./demo').then(({ default: Demo }) => {
    createRoot(document.getElementById('root')!).render(<Demo/>);
  });
}
