// Views that drive the loopback MuJoCo workers (training :8097, arm worker,
// vision :8099) cannot run on hosted deployments, which only serve the read API.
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

// Use the documented example only. Hosted tasks and saved run IDs stay on their original site.
const choreTask = 'Pick up the blue mug, place it beside the sink, then bring the sponge to the table.';
export const LOCAL_CHORE = {
  guide: 'https://github.com/bede-lau/Morpheus/blob/main/docs/DISCOVER_ROOM_CHORE.md',
  url: 'http://127.0.0.1:5197/?' + new URLSearchParams({ view: 'discover', room: 'sequence-demo', task: choreTask }),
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

export const ROBUSTNESS_UNAVAILABLE_MESSAGE = 'Robustness experiments run background evaluation threads that require a persistent worker deployment. This serverless deployment cannot maintain experiment state across requests. Run the development server locally or deploy to Railway for full experiment functionality.';
