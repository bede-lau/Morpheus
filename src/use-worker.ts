import { useEffect, useState } from 'react';
import { HOSTED } from './hosted';

type Worker = 'discovery' | 'experiments';
type Availability = 'checking' | 'ready' | 'unavailable' | 'offline';

export async function workerStatus(worker: Worker, signal: AbortSignal): Promise<Availability> {
  try {
    const response = await fetch('/api/workers/status', { signal, cache: 'no-store', redirect: 'error' });
    if (!response.ok) return 'offline';
    const data = await response.json();
    if (typeof data?.experiments !== 'boolean' || typeof data?.discovery !== 'boolean') return 'offline';
    return data[worker] ? 'ready' : 'unavailable';
  } catch { return 'offline'; }
}

/** Check before opening a hosted worker. Already-open runs handle their own reconnects. */
export function useWorker(worker: Worker) {
  const [state, setState] = useState<Availability>(HOSTED ? 'checking' : 'ready');
  const [attempt, setAttempt] = useState(0);
  const retry = () => { setState('checking'); setAttempt(n => n + 1); };
  useEffect(() => {
    if (!HOSTED) return;
    let live = true;
    const abort = new AbortController();
    const timer = setTimeout(() => abort.abort(), 8000);
    void workerStatus(worker, abort.signal).then(result => {
      clearTimeout(timer);
      if (live) setState(result);
    });
    return () => { live = false; clearTimeout(timer); abort.abort(); };
  }, [worker, attempt]);
  useEffect(() => {
    if (state !== 'offline') return;
    window.addEventListener('online', retry);
    return () => window.removeEventListener('online', retry);
  }, [state]);
  return { state, retry };
}
