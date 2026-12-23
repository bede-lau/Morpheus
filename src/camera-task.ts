export const cameraTaskExample = 'Go to the cup, wait one second, stop 1.35 m short of the avocado, wait one second, then approach the avocado, then wait one second.';
export const twoTargetExample = 'Go to the cup, wait one second, stop 1.35 m short of the avocado, wait one second, then approach the water bottle, then wait one second.';
export type CameraRobot = 'g1' | 'go2';
export type CameraPlan = {
  target: string;
  instructions: string[];
  targetRange: [number, number];
  targets?: Record<string, [number, number]>;
  runTask?: string;
  modelCalls?: number;
};
export type CameraDraft = {id: string; robot: CameraRobot; task: string; plan: CameraPlan};

const draftKey = 'morpheusCameraTaskDraft';

export async function previewCameraTask(robot: CameraRobot, task: string, interpret=false): Promise<CameraPlan> {
  const route = interpret ? 'interpret' : 'plan';
  const response = await fetch('/api/training/vision/'+route, {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({robot, task}),
  });
  if (!response.headers.get('content-type')?.includes('application/json')) {
    throw Error('Start the local camera worker to check this task.');
  }
  const plan = await response.json();
  if (!response.ok) throw Error(plan.error || 'Could not check this camera task.');
  return plan;
}

export function openCameraTask(robot: CameraRobot, task: string, plan: CameraPlan) {
  const id = crypto.randomUUID();
  sessionStorage.setItem(draftKey, JSON.stringify({id, robot, task, plan}));
  location.assign('/?view=vision&draft='+id);
}

export function readCameraDraft(): CameraDraft | null {
  const id = new URLSearchParams(location.search).get('draft');
  if (!id || !/^[a-f0-9-]{36}$/.test(id)) return null;
  try {
    const raw = sessionStorage.getItem(draftKey);
    const draft = raw ? JSON.parse(raw) : null;
    if (!draft || id !== draft.id || !['g1','go2'].includes(draft.robot) ||
        typeof draft.task !== 'string' || draft.task.length > 4096) return null;
    const plan = draft.plan;
    const validRange = (value: unknown) => Array.isArray(value) && value.length === 2 && value.every(Number.isFinite);
    if (typeof plan?.target !== 'string' || !Array.isArray(plan?.instructions) ||
        !plan.instructions.every((step: unknown) => typeof step === 'string') ||
        !validRange(plan.targetRange) ||
        (plan.runTask !== undefined && (typeof plan.runTask !== 'string' || plan.runTask.length>4096)) ||
        (plan.targets && !Object.values(plan.targets).every(validRange))) return null;
    return draft;
  } catch {
    return null;
  }
}
