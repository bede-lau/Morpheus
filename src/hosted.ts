// Hosted builds expose only the worker features advertised by the same origin.
export type LocalView = 'train' | 'discover' | 'vision' | 'crossing';

/** True for builds made for a hosted deployment: Vercel sets
 *  VITE_MORPHEUS_VERCEL=1; the Docker/Railway image builds with
 *  VITE_MORPHEUS_HOSTED=1. Unmarked builds (local dev, custom self-hosting)
 *  keep every view fully functional. */
export function hostedBuild(env: unknown): boolean {
  const flags = env as { VITE_MORPHEUS_VERCEL?: unknown; VITE_MORPHEUS_HOSTED?: unknown } | undefined;
  return flags?.VITE_MORPHEUS_VERCEL === '1' || flags?.VITE_MORPHEUS_HOSTED === '1';
}

/** True when running on Vercel's serverless adapter, where background threads
 *  are terminated after the request returns and the temporary directory is
 *  destroyed. Robustness experiments require a persistent worker deployment. */
export function serverlessBuild(env: unknown): boolean {
  const flags = env as { VITE_MORPHEUS_VERCEL?: unknown } | undefined;
  return flags?.VITE_MORPHEUS_VERCEL === '1';
}

export const HOSTED = hostedBuild(import.meta.env);
export const SERVERLESS = serverlessBuild(import.meta.env);

const visitorKey = 'morpheus-visitor-v1';
export const randomVisitor = () => Array.from(crypto.getRandomValues(new Uint8Array(32)), n => n.toString(16).padStart(2, '0')).join('');

function savedVisitor() {
  const id = localStorage.getItem(visitorKey);
  return id && /^[0-9a-f]{64}$/.test(id) ? id : undefined;
}

/** First visits must agree on an owner before taking any visitor-specific launch lock. */
export async function localVisitor(hosted = HOSTED): Promise<string> {
  function readOrCreate() {
    try {
      const existing = savedVisitor();
      if (existing) return existing;
      const id = randomVisitor();
      localStorage.setItem(visitorKey, id);
      return id;
    } catch { return randomVisitor(); }
  }
  if (!hosted) return readOrCreate();
  try {
    const existing = savedVisitor();
    if (existing) return existing;
    const locks = navigator.locks;
    if (locks) return await locks.request(visitorKey, readOrCreate);
  } catch { /* Hosted launches independently require Web Locks. */ }
  return readOrCreate();
}

// Use the documented example only. Hosted tasks and saved run IDs stay on their original site.
export const CHORE_TASK = 'Pick up the blue mug, place it beside the sink, then bring the sponge to the table.';
export const choreLaunch = { room: 'sequence-demo', task: CHORE_TASK, controller: 'steps', robot: 'g1' } as const;
export const choreHref = '/?view=discover&room=sequence-demo';
export const isChoreRunId = (value: unknown): value is string => typeof value === 'string' && /^[0-9a-f]{24}$/.test(value);

export function supportsHostedChore(search: string) {
  const params = new URLSearchParams(search);
  return Object.entries(choreLaunch).every(([key, value]) =>
    !params.has(key) || (params.getAll(key).length === 1 && params.get(key) === value)
  ) && (!params.has('run') || (params.getAll('run').length === 1 && isChoreRunId(params.get('run'))));
}

export function hostedChoreLocation(search: string) {
  const run = new URLSearchParams(search).get('run');
  return { room: choreLaunch.room, run: supportsHostedChore(search) && isChoreRunId(run) ? run : undefined };
}

/** A non-bearer namespace for this browser's saved IDs, including embedded visits. */
export async function ownerNamespace(visitor: string) {
  const bytes = new TextEncoder().encode('morpheus-browser-saves-v1/' + visitor);
  const digest = await crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, '0')).join('');
}

export function apiHeaders(url: URL, origin: string, hosted: boolean, visitor: string,
  input?: HeadersInit, overrides?: HeadersInit) {
  const headers = new Headers(input);
  new Headers(overrides).forEach((value, key) => headers.set(key, value));
  if (url.origin === origin && url.pathname.startsWith('/api/')) {
    headers.set('X-Morpheus-Visitor', visitor);
    if (hosted && /^\/api\/experiments(?:\/|$)/.test(url.pathname)) headers.set('X-Morpheus-Worker', '1');
  }
  return headers;
}

export const LOCAL_CHORE = {
  guide: 'https://github.com/bede-lau/Morpheus/blob/main/docs/DISCOVER_ROOM_CHORE.md',
  url: 'http://127.0.0.1:5197/?' + new URLSearchParams({ view: 'discover', room: 'sequence-demo', task: CHORE_TASK }),
};

export const LOCAL_VIEW_INFO: Record<LocalView, { title: string; blurb: string; guide: string }> = {
  train: {
    title: 'Train a robot',
    blurb: 'Training runs MuJoCo 4.1 on your computer and needs the local training worker, its robot models and the multi-GB kitchen assets.',
    guide: 'https://github.com/bede-lau/Morpheus/blob/main/docs/TRAINING.md',
  },
  discover: {
    title: 'Discover skills',
    blurb: 'The blue mug and sponge chore needs the local G1 simulator. Choose Chore because the default Kitchen lacks the blue mug. This tabletop simulation uses a blue cylinder for the mug and a yellow block for the sponge.',
    guide: 'https://github.com/bede-lau/Morpheus/blob/main/docs/discovery.md',
  },
  vision: {
    title: 'Camera tracking',
    blurb: 'First-person tracking renders MuJoCo depth on your computer through the local vision worker.',
    guide: 'https://github.com/bede-lau/Morpheus/blob/main/docs/KITCHEN_VISION.md',
  },
  crossing: {
    title: 'Moving obstacles',
    blurb: 'Camera navigation and obstacle trials run in a local MuJoCo vision worker on your computer.',
    guide: 'https://github.com/bede-lau/Morpheus/blob/main/docs/KITCHEN_VISION.md',
  },
};

export const ROBUSTNESS_UNAVAILABLE_MESSAGE = 'The experiment worker is unavailable here. You can run Robustness with the local development server.';
