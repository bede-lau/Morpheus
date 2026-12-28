import * as T from 'three'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import {
  SplatMesh,
  SplatEdit,
  SplatEditSdf,
  SplatEditSdfType,
  SplatEditRgbaBlendMode,
} from '@sparkjsdev/spark'
import { ArticulatedRobot } from '../../src/robot-model'
import meta from '../../src/catalog/so101.json'

const $ = (id) => document.getElementById(id)
const joints = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']
const phases = ['Reach', 'Close', 'Lift', 'Carry', 'Release', 'Settle']
const loader = new GLTFLoader()
let modelPromise

// Separate the selected splats in the calibrated world frame without rewriting the source asset.
function separate(viewer, cfg) {
  const source = viewer.splat
  source.updateWorldMatrix(true, false)
  const matrix = source.matrixWorld.clone()
  const rotation = new T.Quaternion().setFromRotationMatrix(new T.Matrix4().extractRotation(matrix))
  const scale = new T.Vector3().setFromMatrixScale(matrix).x
  const center = new T.Vector3().fromArray(cfg.position)
  const half = new T.Vector3().fromArray(cfg.size).multiplyScalar(0.5)
  center.z = half.z
  const clip = new SplatEdit({ rgbaBlendMode: SplatEditRgbaBlendMode.MULTIPLY, softEdge: 0.0001 })
  const sdf = new SplatEditSdf({ type: SplatEditSdfType.BOX, opacity: 0 })
  sdf.position.copy(center)
  // Clip just above the desktop, retaining the scan underneath the lifted item.
  sdf.position.z += 0.0012
  sdf.scale.copy(half).add(new T.Vector3(0.002, 0.002, 0.0008))
  clip.add(sdf)
  clip.updateMatrixWorld(true)
  let count = 0
  const piece = new SplatMesh({
    constructSplats: (packed) => {
      source.forEachSplat((i, p, s, q, opacity, color) => {
        const pt = p.clone().applyMatrix4(matrix)
        if (
          Math.abs(pt.x - center.x) > half.x + 0.002 ||
          Math.abs(pt.y - center.y) > half.y + 0.002 ||
          pt.z < 0.0004 ||
          pt.z > 2 * half.z + 0.002
        )
          return
        packed.pushSplat(
          pt.sub(center),
          s.clone().multiplyScalar(scale),
          q.clone().premultiply(rotation),
          opacity,
          color,
        )
        count++
      })
    },
  })
  source.edits = [...(source.edits ?? []), clip]
  source.updateVersion()
  return {
    piece,
    count: () => count,
    remove() {
      source.edits = (source.edits ?? []).filter((e) => e !== clip)
      source.updateVersion()
      piece.dispose()
    },
  }
}

function stage(viewer, cfg, body) {
  const zone = new T.Group()
  viewer.scene.add(zone)
  zone.position.set(...cfg.origin, 0)
  zone.rotation.z = cfg.yaw
  const robot = body.clone(true)
  robot.rotation.z = -Math.PI / 2
  robot.position.z = -meta.liftZ
  zone.add(robot)
  const arm = new ArticulatedRobot(robot, meta)
  const moving = new T.Group()
  const crop = separate(viewer, cfg)
  const fallback = new T.Mesh(
    new T.BoxGeometry(...cfg.size),
    new T.MeshStandardMaterial({ color: 0xe16b25 }),
  )
  moving.add(crop.piece, fallback)
  crop.piece.initialized.then(() => {
    fallback.visible = crop.count() < 12
  })
  zone.add(moving)
  const virtual = new T.Group()
  if (!cfg.bowl) {
    const r = cfg.radius,
      h = cfg.height
    const mat = new T.MeshStandardMaterial({ color: 0x2f9aa9, side: T.DoubleSide })
    const wall = new T.Mesh(new T.CylinderGeometry(r, r, h, 48, 1, true), mat)
    wall.rotation.x = Math.PI / 2
    wall.position.z = h / 2
    const base = new T.Mesh(new T.CylinderGeometry(r, r, 0.006, 48), mat)
    base.rotation.x = Math.PI / 2
    base.position.z = 0.003
    virtual.add(wall, base)
    virtual.position.set(...cfg.goal, 0)
    zone.add(virtual)
  }
  viewer.orbit.target.copy(zone.localToWorld(new T.Vector3(0.105, 0.046, 0.11)))
  viewer.camera.position.copy(zone.localToWorld(new T.Vector3(0.22, -0.62, 0.48)))
  viewer.orbit.update()
  function frame(f) {
    joints.forEach((name, i) => arm.set(name, f[i + 1]))
    moving.position.fromArray(f, 7)
    moving.quaternion.set(f[11], f[12], f[13], f[10]).normalize()
    $('phase').hidden = false
    $('phase').textContent = phases[f[0]].toUpperCase()
  }
  return {
    frame,
    dispose() {
      viewer.scene.remove(zone)
      crop.remove()
      fallback.geometry.dispose()
      fallback.material.dispose()
      virtual.children.forEach((o) => {
        o.geometry.dispose()
        o.material.dispose()
      })
      $('phase').hidden = true
    },
  }
}

export function armPanel({ api, say, warn, syncMenus, layers }) {
  let key,
    scene,
    viewer,
    state,
    display,
    timer,
    raf,
    allowed = false,
    epoch = 0,
    animation = 0,
    waiting = false
  let latest,
    playing = false,
    displayJob,
    ignoredJob
  const running = () => state?.status === 'training'
  const remote = () => !['cpu', 'cuda'].includes($('arm-device').value)
  function controls() {
    const device = $('arm-device')
    $('arm-gpu-label').hidden = device.value !== 'modal'
    $('arm-sensor-note').hidden = $('arm-sensor').value !== 'camera'
    $('arm-consent').hidden = !remote() || running() || waiting
    if (remote()) {
      const provider = device.selectedOptions[0].label
      const gpu = device.value === 'modal' ? ' · ' + $('arm-gpu').value : ''
      $('arm-disclosure').textContent =
        'Send desk dimensions, object and obstacle geometry, mass, arm placement and any imported weights to ' +
        provider + gpu + ' for this run. Charges may apply. The raw scan stays local.'
    }
    $('arm-start').disabled = !allowed || running() || waiting || !$('pickup').value ||
      (remote() && !$('arm-share').checked)
    for (const id of ['pickup', 'bowl', 'grams', 'arm-instruction', 'arm-device', 'arm-gpu',
      'arm-sensor', 'arm-initial', 'arm-reset-model', 'arm-share'])
      $(id).disabled = running() || waiting
    $('arm-stop').hidden = !running()
    $('arm-before').disabled = !state?.before || state.status !== 'complete'
    $('arm-after').disabled = !state?.episode || state.status !== 'complete'
    $('arm-policy').hidden = state?.status !== 'complete'
    $('arm-json').hidden = state?.status !== 'complete' || !state?.setup
    $('arm-start').textContent = running()
      ? 'Training…'
      : state?.status === 'complete'
        ? 'Retrain and watch'
        : 'Train and watch'
    $('geometry').inert = running()
    syncMenus()
  }
  function dispose() {
    animation++
    cancelAnimationFrame(raf)
    display?.dispose()
    display = null
    latest = null
    playing = false
  }
  function clear() {
    epoch++
    clearTimeout(timer)
    dispose()
    key = null
    state = null
    ignoredJob = null
    waiting = false
    $('arm-device').value = 'cpu'
    $('arm-share').checked = false
    $('arm-initial').value = ''
    $('arm-live').hidden = true
    $('geometry').inert = false
  }
  function replay(episode, speed = 1) {
    if (!episode?.frames.length || !display) return
    const token = ++animation,
      start = performance.now()
    playing = true
    function tick(now) {
      if (token !== animation) return
      const i = Math.max(0, Math.floor(((now - start) * speed) / 20))
      display.frame(episode.frames[Math.min(episode.frames.length - 1, i)])
      if (i < episode.frames.length - 1) {
        raf = requestAnimationFrame(tick)
        return
      }
      playing = false
      if (latest) {
        const next = latest
        latest = null
        replay(next, running() ? 2 : 1)
      } else
        $('phase').textContent = episode.placed ? 'PLACED' : episode.collision ? 'CONTACT' : 'MISSED'
    }
    tick(start)
  }
  function render(data) {
    const p = data.history.at(-1)
    const done = data.status === 'complete'
    $('arm-live').hidden = false
    const device = data.setup?.device ?? 'cpu'
    const compute = {cpu: 'Local CPU', cuda: 'Local CUDA', modal: 'Modal'}[device] ?? device
    const sensor = data.setup?.sensor === 'camera' ? 'Simulated RGB-D' : 'Simulator state'
    const issue = data.episode?.camera?.failure
    $('arm-run-info').textContent = [
      compute, data.hardware ?? data.setup?.gpu, sensor, data.imported ? 'Imported policy' : '',
      issue, done && data.tests.some(t => t.camera?.failure)
        ? data.tests.filter(t => t.camera?.failure).length + ' camera stops' : '',
    ].filter(Boolean).join(' · ')
    $('arm-step').textContent = done
      ? 'Checkpoint ' + data.selected
      : data.status + ' · ' + (p?.update ?? 0) + '/40'
    $('arm-count').textContent = (p?.episodes ?? 0).toLocaleString() + ' episodes'
    $('arm-result').textContent = done
      ? data.tests.filter((t) => t.placed).length + '/' + data.tests.length + ' held out'
      : p
        ? p.placed + '/' + p.trials + ' placed'
        : data.status === 'training' ? 'Building scene' : 'No completed trial'
    $('arm-detail').textContent = done
      ? 'Selected policy · ' +
        (data.episode.placed ? 'Placed on this desk' : 'Missed on this desk') +
        ' · ' +
        Math.round(data.episode.error * 1000) +
        ' mm from centre'
      : data.error ||
        (p
          ? p.lifted + '/' + p.trials + ' lifted · ' + Math.round(p.meanError * 1000) + ' mm mean error'
          : data.status === 'training' ? 'Loading MuJoCo…' : 'Start a new run to continue.')
    $('series').setAttribute(
      'points',
      data.history.map((v) => [v.update * 7, 67 - (64 * v.placed) / v.trials].join(',')).join(' '),
    )
    $('arm-policy').href = '/api/' + key + '/so101.pt'
    $('arm-json').href = '/api/' + key + '/so101.json'
    controls()
  }
  async function receive(data) {
    if (!data || data.job === ignoredJob) return
    const previous = state
    if (
      previous?.job === data.job &&
      previous.status === data.status &&
      previous.hardware === data.hardware &&
      previous.history.length === data.history.length
    )
      return
    const fresh = previous?.job !== data.job
    if (fresh) {
      dispose()
      $('pickup').value = data.config.target
      $('item').value = data.config.target
      $('item').dispatchEvent(new Event('change'))
      $('bowl').value = data.config.bowl || ''
      $('grams').value = data.config.mass
      $('arm-instruction').value = data.config.instruction
      layers(false)
    }
    state = data
    render(data)
    if (data.status !== 'complete' && !running()) {
      dispose()
      layers(true)
      return say(data.error || 'Training stopped. Start a new run to continue.')
    }
    say(
      running()
        ? 'Live PPO · latest full practice attempt at 2×'
        : 'SO-101 · selected policy replay · ' + data.config.label,
    )
    if (!display || displayJob !== data.job) {
      const token = epoch
      modelPromise ??= loader.loadAsync('/robots/so101.glb')
      const model = await modelPromise
      if (token !== epoch || state?.job !== data.job) return
      display = stage(viewer, data.config, model.scene)
      displayJob = data.job
    }
    if (!data.episode) return
    if (playing && running()) latest = data.episode
    else {
      latest = null
      replay(data.episode, running() ? 2 : 1)
    }
  }
  async function poll(token) {
    if (token !== epoch || !key) return
    try {
      const status = await api('/' + key + '/arm')
      if (token === epoch && !waiting && status) await receive(status)
    } catch (err) {
      warn(err)
    }
    if (token === epoch) timer = setTimeout(() => poll(token), running() ? 450 : 2500)
  }
  function revise() {
    if (!key || running() || waiting) return
    $('arm-share').checked = false
    if (!state) return controls()
    ignoredJob = state.job
    state = null
    dispose()
    $('arm-live').hidden = true
    layers(true)
    say('Setup changed · train to evaluate this selection.')
    controls()
  }
  $('bowl').onchange = revise
  $('grams').oninput = revise
  $('arm-instruction').oninput = revise
  for (const id of ['arm-device', 'arm-sensor', 'arm-gpu', 'arm-initial'])
    $(id).onchange = revise
  $('arm-share').onchange = controls
  $('arm-reset-model').onclick = () => {
    $('arm-initial').value = ''
    revise()
  }
  function pick(id) {
    if (!key || running()) return
    const el = $('pickup')
    if ([...el.options].some((o) => o.value === id)) {
      if (state?.config.target !== id) revise()
      el.value = id
      if ($('bowl').value === id) $('bowl').value = ''
      controls()
    }
  }
  async function open(id, s, v) {
    key = id
    scene = s
    viewer = v
    const items = s.objects.slice(1).filter((o) => o.enabled !== false)
    const opts = (o) => new Option(o.label + ' · ' + o.id, o.id)
    const small = items.filter((o) => Math.max(...o.size.slice(0, 2)) <= 0.05)
    $('pickup').replaceChildren(...items.map(opts))
    $('pickup').value = (small[0] || items[0])?.id || ''
    $('bowl').replaceChildren(new Option('Virtual bowl', ''), ...items.map(opts))
    const suggested = items.find((o) => o.id !== $('pickup').value && /bowl/i.test(o.label))
    $('bowl').value = suggested?.id || ''
    $('arm-note').textContent = s.source.reviewed
      ? 'Click an object with boxes visible or choose it below. Select a bowl and check the mass.'
      : 'Set the scan width and compile your reviewed desktop below.'
    const c = new T.Vector3(0, 0, 0.035)
    viewer.orbit.target.copy(c)
    viewer.camera.position
      .set(0.24, -0.66, 0.71)
      .multiplyScalar(Math.max(0.55, s.objects[0].size[0] / 0.8))
    viewer.orbit.update()
    if ($('pickup').value) {
      $('item').value = $('pickup').value
      $('item').dispatchEvent(new Event('change'))
    }
    layers(true)
    const token = epoch
    try {
      const modes = await api('/compute')
      if (token !== epoch) return
      $('arm-device').replaceChildren(
        new Option('Local CPU', 'cpu'),
        ...(modes.cuda ? [new Option('Local CUDA', 'cuda')] : []),
        ...(modes.modal ? [new Option('Modal · ' + modes.image + ' image', 'modal')] : []),
        ...modes.workers.map(name => new Option(name, 'worker:' + name)),
      )
      $('arm-gpu').replaceChildren(...modes.gpus.map(name => new Option(name, name)))
    } catch (err) {
      if (token !== epoch) return
      $('arm-device').replaceChildren(new Option('Local CPU', 'cpu'))
      warn(err)
    }
    controls()
    await poll(epoch)
  }
  $('arm-start').onclick = async () => {
    if (!allowed || running() || waiting) return
    const token = epoch
    const setup = { device: $('arm-device').value, sensor: $('arm-sensor').value }
    if (setup.device === 'modal') setup.gpu = $('arm-gpu').value
    if (remote()) {
      if (!$('arm-share').checked) return
      setup.consent = true
    }
    $('arm-share').checked = false
    waiting = true
    controls()
    try {
      const file = $('arm-initial').files[0]
      if (file && file.size > 256 * 1024) throw Error('Use an SO-101 JSON policy under 256 KiB.')
      const initial = file ? JSON.parse(await file.text()) : undefined
      if (file && !initial) throw Error('Choose a valid SO-101 policy JSON file.')
      if (token !== epoch) return
      const data = await api('/arm', {
        setup, initial,
        id: key,
        revision: scene.revision,
        target: $('pickup').value,
        bowl: $('bowl').value || null,
        mass: Number($('grams').value),
        instruction: $('arm-instruction').value,
      })
      if (token !== epoch) return
      clearTimeout(timer)
      await receive(data)
      timer = setTimeout(() => poll(token), 400)
    } catch (err) {
      warn(err)
    } finally {
      waiting = false
      controls()
    }
  }
  $('arm-stop').onclick = () => api('/stop-arm', { id: key, job: state.job }).catch(warn)
  $('arm-before').onclick = () => {
    say('Initial policy · same desk')
    replay(state.before)
  }
  $('arm-after').onclick = () => {
    say('SO-101 · policy replay')
    replay(state.episode)
  }
  $('pickup').onchange = () => {
    if ($('bowl').value === $('pickup').value) $('bowl').value = ''
    $('item').value = $('pickup').value
    $('item').dispatchEvent(new Event('change'))
  }
  return {
    open,
    clear,
    pick,
    running,
    invalidate() {
      if (key) clear()
    },
    enable(value) {
      allowed = value
      controls()
    },
  }
}
