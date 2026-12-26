import { installCaptureMenus } from '../../src/reui-dropdown'
import { armPanel } from './arm-view'
import * as THREE from 'three'
import { RoomViewer } from '../../src/viewer'
import { loadRobotModel, ArticulatedRobot } from '../../src/robot-model'
const $ = (id) => document.getElementById(id)
const say = (text) => ($('notice').textContent = text)
const warn = (error) => say(error.message || String(error))
const options = (el, items) =>
  el.replaceChildren(...items.map(([value, text]) => new Option(text, value)))
let id = '',
  scene,
  viewer,
  edits = {},
  run,
  zone,
  generation = 0,
  replay = 0,
  dirty = false,
  busy = false,
  measured,
  modified,
  pendingEdit = false
const syncMenus = installCaptureMenus()
const arm = armPanel({ api, say, warn, syncMenus, layers })
const objects = () => scene.objects.slice(1)
const base = () => scene.objects[0].size[0]
const scale = () => Number($('width').value) / base() || 1
const fmt = (x) => Number(x.toFixed(4))
const item = () => objects().find((o) => o.id === $('item').value)
async function api(path = '', data) {
  const res = await fetch(
    '/api' + path,
    data
      ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) }
      : {},
  )
  if (!res.ok) throw Error((await res.json()).error)
  return res.json()
}
function visibility() {
  const reviewed = scene?.source.reviewed && !dirty
  $('train').disabled = !reviewed || busy
  arm.enable(reviewed && !busy)
  syncMenus()
  $('review').disabled = busy || pendingEdit || !$('confirm').checked || !$('width').value
  $('export').hidden = !reviewed
  $('play').hidden = $('actor').hidden = $('results').hidden = !run || dirty
  $('play').disabled = !run?.frames.length
}
async function task(fn) {
  if (busy) return
  busy = true
  $('files').disabled = true
  $('panel').inert = true
  visibility()
  try {
    await fn()
  } catch (error) {
    warn(error)
  } finally {
    busy = false
    $('files').disabled = false
    $('panel').inert = false
    visibility()
  }
}
async function poll() {
  const data = await api()
  $('busy').textContent = data.busy || 'Watching inbox'
  $('folder').textContent = data.inbox
  $('errors').textContent = Object.entries(data.errors)
    .map(([k, v]) => k + ' · ' + v)
    .join(' · ')
  const old = $('inbox').value
  options(
    $('inbox'),
    data.files.map((n) => [n, n]),
  )
  if (data.files.includes(old)) $('inbox').value = old
  $('retry').disabled = !data.files.length || busy
  const items = data.scans.map((s) => [s.id, s.name + ' · ' + s.up + ' · ' + s.id.slice(0, 5)])
  const latest = items[0]?.[0]
  if ($('files').dataset.newest !== latest) {
    const previous = $('files').dataset.newest
    options($('files'), items)
    $('files').dataset.newest = latest || ''
    if (latest && !busy && !dirty && !arm.running()) {
      const requested = new URLSearchParams(location.search).get('id')
      await open(!previous && items.some(([key]) => key === requested) ? requested : latest)
    } else if (id) {
      $('files').value = id
      if (dirty) say('New scan available in the capture menu. Your edits are still open.')
    }
  } else if (
    id &&
    !busy &&
    !dirty &&
    !data.busy &&
    data.scans.find((s) => s.id === id)?.modified !== modified
  ) {
    await open(id)
  }
}
function redraw() {
  const s = scale()
  const boxes = objects().map((o) => ({
    ...o,
    size: o.size.map((n) => n * s),
    position: o.position.map((n) => n * s),
    ...edits[o.id],
  }))
  viewer.setBoxes(boxes.filter((o) => o.enabled !== false))
  viewer.transform.detach()
  $('extent').textContent =
    scene.objects[0].size
      .slice(0, 2)
      .map((x) => fmt(x * s))
      .join(' × ') + ($('width').value ? ' m' : ' source units · scale unconfirmed')
  $('units').textContent = $('width').value
    ? 'Full dimensions and centre in metres.'
    : 'Set a measured scale before editing.'
  $('save').disabled = !$('width').value
  populate()
}
function populate() {
  const original = item()
  if (!original) return
  pendingEdit = false
  visibility()
  const o = {
    ...original,
    size: original.size.map((n) => n * scale()),
    position: original.position.map((n) => n * scale()),
    ...edits[original.id],
  }
  $('label').value = o.label
  $('enabled').checked = o.enabled !== false
  for (const [prefix, key] of [
    ['s', 'size'],
    ['p', 'position'],
  ])
    for (const [i, axis] of [...'xyz'].entries()) {
      const el = $(prefix + axis)
      el.value = fmt(o[key][i])
      el.dataset.initial = el.value
    }
  viewer.select(o.id)
  viewer.transform.detach()
}
function layers(on) {
  viewer.setLayers(true, false, on)
  viewer.transform.detach()
  $('boxes').textContent = on ? 'Hide boxes' : 'Show boxes'
}
function changed() {
  arm.invalidate()
  dirty = true
  $('confirm').checked = false
  clearReplay()
  visibility()
}
function clearReplay() {
  replay++
  if (zone) {
    viewer.scene.remove(zone)
    zone.userData.line.geometry.dispose()
    zone.userData.line.material.dispose()
    zone = null
  }
}
async function open(key) {
  arm.clear()
  const seq = ++generation
  clearReplay()
  const result = await api('/' + key + '/state')
  if (seq !== generation) return
  id = key
  scene = result.scene
  run = result.run
  modified = result.modified
  edits = structuredClone(scene.edits || {})
  dirty = false
  history.replaceState({}, '', '?id=' + key)
  $('empty').hidden = true
  $('nav').hidden = false
  $('panel').hidden = false
  $('files').value = key
  $('arm-controls').hidden = !scene.source.desk
  $('go2-controls').hidden = !!scene.source.desk
  $('geometry').open = !scene.source.desk || !scene.source.reviewed
  $('confirm').checked = false
  $('reference').hidden = true
  $('width').value = scene.source.measuredWidth ?? ''
  $('info').textContent =
    (scene.source.sample && !scene.source.desk ? 'Sample · estimated scale only · ' : '') +
    scene.source.geometrySource +
    ' · ' +
    objects().length +
    ' boxes including ' +
    objects().filter((o) => o.role === 'surface-item').length +
    ' raised objects · ' +
    scene.source.recognition
  options(
    $('item'),
    objects().map((o) => [o.id, o.label + ' · ' + o.id]),
  )
  options($('target'), [
    ['', 'Longest clear approach'],
    ...objects()
      .filter((o) => o.enabled !== false)
      .map((o) => [o.id, 'Approach ' + o.label + ' · ' + o.id]),
  ])
  $('export').href = '/api/' + id + '/bundle.zip'
  $('actor').href = '/api/' + id + '/actor.pt'
  if (run) {
    $('target').value = run.route.target || ''
    $('score').textContent =
      run.trials.filter((t) => t.passed).length +
      '/3 trials passed · ' +
      run.route.distance.toFixed(2) +
      ' m'
    $('trials').replaceChildren(
      ...run.trials.map((t) => {
        const row = document.createElement('div')
        row.textContent =
          Math.round(t.margin * 1000) +
          ' mm margin · ' +
          (t.delayMs || 0) +
          ' ms lag · ' +
          Math.round(t.error * 100) +
          ' cm error' +
          (t.passed ? ' ✓' : ' · ' + t.reason)
        return row
      }),
    )
  }
  visibility()
  if (!viewer)
    viewer = new RoomViewer($('view'), {
      onStatus: say,
      onSelect: (key) => {
        if (!key) return
        $('item').value = key
        arm.pick(key)
        populate()
      },
      onChange: () => {},
      onMeasure: (d) => {
        measured = d
        viewer.setMeasuring(false)
        $('reference').hidden = false
        say('Enter the physical distance for this ' + fmt(d) + ' unit segment.')
      },
    })
  if (viewer.loadedId !== id) {
    const loaded = await viewer.load(
      '/api/' + id + '/scan',
      undefined,
      scene.name,
      'upload',
      scene.source.fileName,
      scene.source.up,
    )
    if (!loaded || seq !== generation) return
    viewer.loadedId = id
  }
  viewer.setMeasuring(false)
  viewer.applyWorldTransform(scene.source.transform.matrix)
  redraw()
  layers(false)
  say(
    scene.source.reviewed
      ? 'Scene compiled · simulation only'
      : 'Review floor orientation and set scale before training.',
  )
  viewer.setCutaway(!scene.source.desk)
  if (scene.source.desk) await arm.open(id, scene, viewer)
  else if (run?.frames.length) await play()
  syncMenus()
}
async function play() {
  clearReplay()
  const token = replay
  const { scene: body, meta } = await loadRobotModel('go2')
  if (token !== replay) return
  layers(false)
  const dog = body.clone(true),
    root = dog.getObjectByName('robot'),
    base = dog.getObjectByName('base')
  root.quaternion.identity()
  root.position.set(0, 0, 0)
  const robot = new ArticulatedRobot(dog, meta)
  const { route, frames } = run
  zone = new THREE.Group()
  zone.position.set(...route.origin, 0)
  zone.rotation.z = route.yaw
  zone.add(dog, new THREE.HemisphereLight(0xffffff, 0xabb3bb, 2.1))
  const line = new THREE.Mesh(
    new THREE.CylinderGeometry(0.01, 0.01, route.distance, 10),
    new THREE.MeshBasicMaterial({ color: 0x21ffcf }),
  )
  line.rotation.z = Math.PI / 2
  line.position.set(route.distance / 2, 0, 0.055)
  zone.userData.line = line
  zone.add(line)
  viewer.scene.add(zone)
  const centre = zone.localToWorld(new THREE.Vector3(route.distance / 2, 0, 0.26))
  viewer.orbit.target.copy(centre)
  viewer.camera.position.copy(zone.localToWorld(new THREE.Vector3(-0.85, -0.32, 1.38)))
  viewer.orbit.update()
  say('Go2 · MuJoCo replay · ' + $('score').textContent)
  const start = performance.now()
  function tick(now) {
    if (token !== replay) return
    // A queued frame can be timestamped just before playback began.
    const t = Math.max(0, now - start) / 1000
    const f = frames[Math.min(frames.length - 1, Math.floor(t / 0.04))]
    base.position.fromArray(f.base)
    base.quaternion.set(f.base[4], f.base[5], f.base[6], f.base[3])
    for (const [joint, value] of Object.entries(f.joints)) robot.set(joint, value)
    if (t < frames.at(-1).time) requestAnimationFrame(tick)
  }
  tick(start)
}
$('play').onclick = () => play().catch(warn)
$('top').onclick = () => viewer.top()
$('orbit').onclick = () => viewer.home()
$('inside').onclick = () => viewer.interior()
$('boxes').onclick = () => layers($('boxes').textContent === 'Show boxes')
$('item').onchange = () => {
  arm.pick($('item').value)
  layers(true)
  populate()
}
$('measure').onclick = () => {
  layers(false)
  viewer.setMeasuring(true)
  say('Click both ends of a known distance on the scan.')
}
$('apply').onclick = () => {
  if (!(measured > 0 && Number($('known').value) > 0)) return say('Choose a positive length.')
  $('width').value = fmt((base() * scale() * Number($('known').value)) / measured)
  $('width').onchange()
  $('reference').hidden = true
}
$('width').onchange = () => {
  changed()
  if (scale() > 0) {
    const matrix = scene.source.transform.matrix.map((v, i) => (i === 15 ? v : v * scale()))
    viewer.applyWorldTransform(matrix)
    redraw()
  }
  say('Check dimensions. Existing manual values stay in metres.')
}
$('save').onclick = () => {
  const o = item(),
    key = o.id
  const vals = (p) => [...'xyz'].map((a) => Number($(p + a).value))
  const size = vals('s'),
    position = vals('p')
  if (size.some((x) => !(x > 0)) || !$('label').value.trim())
    return say('Name and three positive dimensions required.')
  if ($('pz').value === $('pz').dataset.initial)
    position[2] += (size[2] - Number($('sz').dataset.initial)) / 2
  edits[key] = { size, position, label: $('label').value, enabled: $('enabled').checked }
  changed()
  redraw()
  layers(true)
  $('item').selectedOptions[0].textContent = edits[key].label + ' · ' + key
  say('Object edit staged. Compile to save your changes.')
}
$('confirm').onchange = visibility
for (const field of ['label', 'sx', 'sy', 'sz', 'px', 'py', 'pz', 'enabled']) {
  $(field).oninput = () => {
    pendingEdit = true
    changed()
    say('Apply this object edit before compiling.')
  }
}
$('review').onclick = () =>
  task(async () => {
    await api('/review', { id, revision: scene.revision, width: Number($('width').value), edits })
    await open(id)
  })
$('train').onclick = () =>
  task(async () => {
    say('Training Go2, then testing three MuJoCo starts…')
    await api('/train', { id, revision: scene.revision, target: $('target').value || null })
    await open(id)
  })
$('files').onchange = () => task(() => open($('files').value))
$('sample').onclick = $('demo').onclick = () =>
  task(async () => {
    say('Preparing the sample…')
    await open((await api('/sample', {})).id)
  })
$('desk-link').onclick = () => task(async () => open((await api('/desk', {})).id))
$('desk-import').onclick = () =>
  task(async () =>
    open((await api('/import', { name: $('inbox').value, up: $('axis').value, desk: true })).id),
  )
$('retry').onclick = () =>
  task(async () => open((await api('/import', { name: $('inbox').value, up: $('axis').value })).id))
$('nav').style.display = 'none'
async function refresh() {
  try {
    await poll()
    syncMenus()
    if (id) $('nav').style.display = 'flex'
    else $('help').open = true
  } catch (error) {
    warn(error)
  }
  setTimeout(refresh, 2200)
}
refresh()
