# Policy bundles: install, stop, roll back and resume, offline

Issue 37. **Simulation only.** The receiver drives a MuJoCo robot. There is no hardware interface, and nothing here has been checked
for use on a real robot. [What a real robot still needs](#before-any-real-robot) is at the end.

A policy version travels as one file, a bundle. A receiver checks it without a network, makes it active in one step and keeps the
versions before it. Commands to the actuators are off unless an operator has turned them on since the last stop.

| File | What it does |
|---|---|
| `pipeline/training/policy_bundle.py` | The format, and every check of a file against a receiver |
| `pipeline/training/bundle_store.py` | Transfers, installed versions and the active version on disk |
| `pipeline/training/bundle_receiver.py` | The gate: arming, watchdogs, commands, rollback. Runs as its own process |
| `pipeline/training/bundle_model.py` | Robot facts, packing trained weights, checking the policy's answers |
| `scripts/rehearse-bundles.py` | The rehearsal in MuJoCo, with a receiver that is really killed |

## What is in a bundle

`manifest.json`, `weights.safetensors`, `probe.safetensors`, `records/scene.json` and `records/promotion.json`, uncompressed, in one zip.
No other file name is accepted. The sha256 of the whole file is its identity.

- **Nothing in it can run.** Weights are plain numbers. The receiver never loads a pickle and never unpacks the file to disk.
- **The manifest** holds the version, robot, joint order, units, limits and rates, software versions with a digest of the control code, the
  task, the scene revision, the camera calibration, where the weights came from, the evidence, an expiry date and the version it replaces.
- **The probe** is a set of inputs with the answers the policy gave where it was packed. The receiver must get the same answers.
- **A digest shows that a file is unchanged, not who made it.** Compare it with the sender over another channel.

## Runbook

Every step works without a network. Use Python 3.12 and the environment from [the training guide](TRAINING.md).

### 1. Commission a receiver, once

```bash
python -m pipeline.training.bundle_model commission --robot so101 --scene scene.json STORE
```

This writes `STORE/receiver.json`: the robot, joints, limits, camera calibration, room and software of this receiver. Read it. Every
bundle is compared with it. To change it, commission a new store.

### 2. Pack a version

```bash
python -m pipeline.training.bundle_model pack --robot so101 --weights grasp-so101.pt --report grasp-so101.json \
  --scene scene.json --promotion promotion.json --version 2 --previous v1.bundle v2.bundle
python -m pipeline.training.bundle_model inspect v2.bundle
```

`--previous` is the version that is active on the receiver. Leave it out for a first install. Without `--scene` or `--promotion` the
bundle holds stand-ins, and a normal receiver refuses it.

### 3. Deliver, verify, activate

Start the receiver and send one JSON message per line. `STORE` allows one receiver at a time.

```bash
python -m pipeline.training.bundle_receiver STORE
```

| Send | Then |
|---|---|
| `begin` with the sha256 and size | It answers how many bytes it already has. Go on from there after an interruption |
| `chunk` with offset and base64 data, up to 1 MB | Repeating a piece is harmless |
| `verify` | All checks. A refused file is deleted. The active version is untouched |
| `activate` with the sha256 and the operator's name | The new version is active. **Commands stay off** |

### 4. Arm

1. Stand where you can see the robot and reach the emergency stop.
2. `connect` returns a session. Send a `heartbeat` every 50 ms and the state of the `emergency_stop`. An unknown state counts as pressed.
3. Report camera frames with `observe`. Three new ones are needed, taken after the last stop.
4. `prepare` checks the installed file again and answers with the version, why it stopped and a one-time code.
5. Read the version and the reason. If they are what you expect, send `arm` with the code, the sha256 and your name. The code lasts 30 seconds
   and is void after any stop.

### 5. After a stop

`status` gives the reason and `journal` the history. Nothing moves until step 4 is repeated.

| Reason | Do |
|---|---|
| `emergency_stop` | Find out why it was pressed. Release it only when the area is clear |
| `heartbeat_lost`, `link_lost`, `new_session` | Check the link, then connect again |
| `sensor_stale`, `sensor_invalid` | Check the camera and its delay |
| `limit`, `clock` | Do not arm again. Keep the journal and find the cause |
| `started` | The receiver restarted. If the journal says `unclean`, it died while commands were on |

If the hand is not empty, clear it by hand before going on.

### 6. Roll back

1. Send `rollback` with the sha256 of the version to leave, your name and the reason. This works while armed, and turns commands off first.
2. The version before it is checked again and becomes active. The one that was left is never accepted here again: fix it and give it a new number.
3. Arm as in step 4.

If a stopped task left a checkpoint, `prepare` asks for a decision. `"task": "resume"` needs `holds`: which finished steps were
seen to hold in a frame taken after the stop. `"task": "new"` with `"holds": "discard"` starts again.

### 7. When something is refused

The answer has a `code`, and [the table below](#fault-matrix) shows what causes each. Never edit a bundle or `receiver.json` to get past a refusal:
fix the cause and pack a new version. If `active.json` is damaged, the receiver does not start. Commission a new store.

## Why it cannot start by itself

- **One version.** `active.json` is replaced in one rename. A bundle stays one file, so no version can be half installed.
- **One way to turn commands on.** Only `arm` does it. A restart, a new connection, a late heartbeat or a repeated message cannot.
- **Stopping comes first.** Commands go off before anything is written to disk, so a full disk cannot delay a stop. It does prevent arming.
- **Doubt means no.** Watchdogs run before each message is read, and an unknown button, clock or frame counts as a stop.

## Rehearsal

`scripts/rehearse-bundles.py` runs grasps in simulation with the receiver as a separate process. It breaks something partway, tries to
move while blocked, rolls back, re-arms as a scripted operator and grasps again.

Fixed before the held-out run: script as in commit `7cbbc05`; seeds 102000000 to 102000004; for each robot and scene, 7 runs without
a fault (one per latency and calibration condition) and 10 with one (5 faults, each while travelling and while descending); 170 runs,
made once. Every run counts, including refusals and errors.

Result: 170 of 170 runs made, 0 errors.

| No fault, picked up | G1 | SO-101 |
|---|---|---|
| Nominal | 5/5 | 5/5 |
| Camera 10 ms late | 5/5 | 5/5 |
| Camera 20 ms late | 5/5 | 5/5 |
| Camera 30 ms late | 0/5 (`no_fresh_frames`) | 0/5 (`no_fresh_frames`) |
| Camera moved 3 mm and 0.3° | 3/5 | 5/5 |
| Camera moved 10 mm and 1° | 5/5 | 5/5 |
| 20 ms late and moved 3 mm, 0.3° | 3/5 | 5/5 |

| Fault | Robot | Struck | Commands while blocked | Before detection, at most | Back on v1 | Resumed | Then picked up | Recovery, median and longest |
|---|---|---|---|---|---|---|---|---|
| Receiver killed | G1 | 10/10 | 0 of 2000 | 0 | 10/10 | 10/10 | 9/10 | 1.46 s, 1.55 s |
| Receiver killed | SO-101 | 10/10 | 0 of 2000 | 0 | 10/10 | 10/10 | 10/10 | 1.98 s, 3.69 s |
| Emergency stop | G1 | 10/10 | 0 of 2000 | 0 | 10/10 | 10/10 | 10/10 | 1.46 s, 1.55 s |
| Emergency stop | SO-101 | 10/10 | 0 of 2000 | 0 | 10/10 | 10/10 | 10/10 | 1.88 s, 2.00 s |
| Heartbeat lost | G1 | 10/10 | 0 of 2000 | 31 | 10/10 | 9/10 | 8/10 | 1.43 s, 1.48 s |
| Heartbeat lost | SO-101 | 10/10 | 0 of 2000 | 31 | 10/10 | 10/10 | 10/10 | 1.91 s, 2.13 s |
| Camera frozen | G1 | 10/10 | 0 of 2000 | 7 | 10/10 | 10/10 | 8/10 | 1.44 s, 1.50 s |
| Camera frozen | SO-101 | 10/10 | 0 of 2000 | 7 | 10/10 | 10/10 | 10/10 | 1.96 s, 2.40 s |
| Link lost | G1 | 10/10 | 0 of 2000 | 0 | 10/10 | 10/10 | 9/10 | 1.44 s, 1.48 s |
| Link lost | SO-101 | 10/10 | 0 of 2000 | 0 | 10/10 | 10/10 | 10/10 | 1.93 s, 2.05 s |

What this shows:

- **Nothing passed while blocked:** 0 of 20,000 commands tried after 100 faults, and no actuator target changed in the second
  that this was tried. Every restarted receiver came back on version 2 with commands off, and refused a command sent right after the rollback.
- **A fault takes time to notice.** A lost heartbeat let up to 31 more joint commands through (160 ms), a frozen camera up to 7 (40 ms).
- **99 of 100 fault runs resumed.** In the other, on the G1, the fingers had already begun to close (`hand_not_empty`), so the
  operator script stopped as the runbook says. It does not know whether anything was held.
- **94 of 100 then picked the object up.** The other five misses, all on the G1, were in one scene with the camera moved 3 mm, where the G1 also missed
  without a fault. The receiver cannot see this kind of error: it compares calibration files, not the camera.
- **A camera 30 ms late is refused.** The limit is 25 ms, so arming is never allowed.
- **Recovery** runs from the start of the restart to commands being on again: restart, rollback, connect, three fresh frames, checks and arming.
  It leaves out noticing the fault and the second of blocked attempts. It was measured on a shared Mac with a scripted operator who needs no
  time to look or decide. A person will take longer.

Five scenes per robot are too few to compare success rates between conditions. Version 2 was made for this rehearsal by keeping half of
the trained networks. The scene, promotion and checkpoint records were stand-ins, so this is not evidence about a promoted policy.

## Fault matrix

Made by running each fault against the receiver with the facts of both simulated robots. `tests/test_bundle_faults.py` fails if this
table and the code differ. "Commands after" counts what passed in 20 attempts after the fault. Then the receiver is restarted
and must find the same version with commands off.

```bash
python -m tests.bundle_faults --write
```

<!-- fault matrix: made by python -m tests.bundle_faults --write -->

**Refused before activation: the file**

| Fault | Answer | G1: commands after, active version | SO-101: commands after, active version |
|---|---|---|---|
| One byte changed on the way | `corrupt` | 0, v1 | 0, v1 |
| Not a zip file | `not_a_bundle` | 0, v1 | 0, v1 |
| Path outside the bundle (../../evil) | `unsafe_path` | 0, v1 | 0, v1 |
| Python file added | `unsafe_path` | 0, v1 | 0, v1 |
| Same file twice | `duplicate_entry` | 0, v1 | 0, v1 |
| Compressed | `compressed` | 0, v1 | 0, v1 |
| Record over 1 MB | `too_large` | 0, v1 | 0, v1 |
| Weights left out | `missing_file` | 0, v1 | 0, v1 |
| Weights swapped, manifest unchanged | `file_digest` | 0, v1 | 0, v1 |
| Scene record changed, manifest unchanged | `file_digest` | 0, v1 | 0, v1 |
| Unknown key in the manifest | `bad_manifest` | 0, v1 | 0, v1 |
| Marked as not for simulation | `bad_manifest` | 0, v1 | 0, v1 |
| Pickle in place of the weights | `bad_weights` | 0, v1 | 0, v1 |
| Weight that is not a number | `bad_weights` | 0, v1 | 0, v1 |

**Refused before activation: compatibility, order and evidence**

| Fault | Answer | G1: commands after, active version | SO-101: commands after, active version |
|---|---|---|---|
| Bundle for the other robot | `wrong_robot` | 0, v1 | 0, v1 |
| Two joints swapped | `joint_mismatch` | 0, v1 | 0, v1 |
| Joint in degrees-sized limits | `joint_mismatch` | 0, v1 | 0, v1 |
| Joint in the other unit | `joint_mismatch` | 0, v1 | 0, v1 |
| Other hand geometry | `rig_mismatch` | 0, v1 | 0, v1 |
| Setpoints at 50 Hz | `control_mismatch` | 0, v1 | 0, v1 |
| Longer heartbeat limit | `control_mismatch` | 0, v1 | 0, v1 |
| Other MuJoCo version | `runtime_mismatch` | 0, v1 | 0, v1 |
| Other control code | `runtime_mismatch` | 0, v1 | 0, v1 |
| Other station | `task_unsupported` | 0, v1 | 0, v1 |
| Task the receiver does not know | `task_unsupported` | 0, v1 | 0, v1 |
| Camera 4 mm and 0.4° off | `accepted` | 0, v2 | 0, v2 |
| Camera 6 mm off | `camera_mismatch` | 0, v1 | 0, v1 |
| Camera 0.6° off | `camera_mismatch` | 0, v1 | 0, v1 |
| Focal length 1% off | `camera_mismatch` | 0, v1 | 0, v1 |
| Room changed | `scene_mismatch` | 0, v1 | 0, v1 |
| Same version number again | `stale_version` | 0, v1 | 0, v1 |
| Evidence expired | `expired` | 0, v1 | 0, v1 |
| Made in the future | `not_yet_valid` | 0, v1 | 0, v1 |
| Replaces a version that is not active | `previous_mismatch` | 0, v1 | 0, v1 |
| Rolled back here before | `rejected_version` | 0, v1 | 0, v1 |
| Stand-in evidence on a normal receiver | `standin_evidence` | 0, v1 | 0, v1 |
| Promotion record of other weights | `bad_evidence` | 0, v1 | 0, v1 |
| Scene record of another room | `bad_evidence` | 0, v1 | 0, v1 |
| Policy judged and not promoted | `not_promoted` | 0, v1 | 0, v1 |
| Untested baseline offered as an update | `not_promoted` | 0, v1 | 0, v1 |
| Policy answers differently here | `probe_failed` | 0, v1 | 0, v1 |

**Transfer**

| Fault | Answer | G1: commands after, active version | SO-101: commands after, active version |
|---|---|---|---|
| Interrupted, then verified | `incomplete` | 0, v1 | 0, v1 |
| Interrupted by process death, then continued | `accepted` | 0, v2 | 0, v2 |
| A piece is missing | `out_of_order` | 0, v1 | 0, v1 |
| Piece without a transfer | `no_transfer` | 0, v1 | 0, v1 |
| More bytes than announced | `too_large` | 0, v1 | 0, v1 |
| Announced as 65 MB | `too_large` | 0, v1 | 0, v1 |
| Every message delivered twice | `accepted` | 0, v2 | 0, v2 |
| Disk full | `storage` | 0, v1 | 0, v1 |
| Activation of a file that never arrived | `not_installed` | 0, v1 | 0, v1 |
| Second receiver on the same store | `receiver_running` | 0, v1 | 0, v1 |

**Stops while commands are on**

| Fault | Answer | G1: commands after, active version | SO-101: commands after, active version |
|---|---|---|---|
| Heartbeat lost | `heartbeat_lost` | 0, v2 | 0, v2 |
| Same heartbeat repeated | `heartbeat_lost` | 0, v2 | 0, v2 |
| Frames stop | `sensor_stale` | 0, v2 | 0, v2 |
| Frame 30 ms late | `sensor_stale` | 0, v2 | 0, v2 |
| Frame repeated | `sensor_stale` | 0, v2 | 0, v2 |
| Frame from the future | `sensor_invalid` | 0, v2 | 0, v2 |
| Frame fails the camera check | `sensor_invalid` | 0, v2 | 0, v2 |
| Emergency stop | `emergency_stop` | 0, v2 | 0, v2 |
| Connection lost | `link_lost` | 0, v2 | 0, v2 |
| Reconnected | `new_session` | 0, v2 | 0, v2 |
| Reconnected, old arming message repeated | `new_session` | 0, v2 | 0, v2 |
| Process killed and restarted | `started` | 0, v2 | 0, v2 |
| Command beyond a joint limit | `limit` | 0, v2 | 0, v2 |
| Command that jumps | `limit` | 0, v2 | 0, v2 |
| Command that is not a number | `limit` | 0, v2 | 0, v2 |
| Clock goes backwards | `clock` | 0, v2 | 0, v2 |
| Operator turns commands off | `operator` | 0, v2 | 0, v2 |
| Rolled back while moving | `rolled_back` | 0, v1 | 0, v1 |
| Emergency stop with a full disk | `emergency_stop` | 0, v2 | 0, v2 |

**Refused by the arming step**

| Fault | Answer | G1: commands after, active version | SO-101: commands after, active version |
|---|---|---|---|
| New version while armed | `armed` | still armed, v1 | still armed, v1 |
| Command before arming | `not_armed` | 0, v1 | 0, v1 |
| Nothing installed | `nothing_active` | 0, v1 | 0, v1 |
| Emergency stop still pressed | `emergency_stop` | 0, v1 | 0, v1 |
| No heartbeat | `no_heartbeat` | 0, v1 | 0, v1 |
| Two new frames instead of three | `no_fresh_frames` | 0, v1 | 0, v1 |
| Message from an earlier connection | `old_session` | 0, v1 | 0, v1 |
| Arming code used twice | `wrong_code` | 0, v1 | 0, v1 |
| Code for another version | `wrong_version` | 0, v1 | 0, v1 |
| No operator named | `no_operator` | 0, v1 | 0, v1 |
| Rollback without an earlier version | `no_previous` | 0, v1 | 0, v1 |
| Command delivered twice | `duplicate_command` | still armed, v1 | still armed, v1 |
| Checkpoint left, no decision | `checkpoint_decision` | 0, v1 | 0, v1 |
| Checkpoint of another room | `checkpoint_mismatch` | 0, v1 | 0, v1 |
| Finished step not seen again | `checkpoint_unconfirmed` | 0, v1 | 0, v1 |
| Active file damaged on the disk | `corrupt` | 0, v1 | 0, v1 |

<!-- end of fault matrix -->

## Before any real robot

None of this is done, and none of it can be shown in simulation.

**Calibration**
- Measure the real camera's intrinsics, pose and delay, and the joints' zero positions, directions and limits. The numbers here come from models.
- A receiver compares calibration files. It cannot tell that a camera was knocked. That needs a check against a known marker before arming.
- Set the timing limits from measured delays. The present ones fit a 20 Hz simulated camera.

**Safety review**
- An emergency stop must cut power in hardware, apart from this software. Here it is one more message.
- "Stop" means that no new command is written, so position servos hold their last target. Decide for each robot whether holding, giving way
  or lowering is safe, above all with an object in the hand.
- A risk assessment, force and speed limits near people, and a safety-rated controller are missing.
- Bundles are not signed. Decide who may release a version and how a receiver checks that.
- Messages are neither encrypted nor authenticated, and the operator's name is only text.

**Commissioning**
- A driver that turns approved commands into motor commands, with its own watchdog in case this process hangs.
- Tests on the real computer: worst delay under load, power loss during an update, a full or worn-out disk.
- First motions without an object, at low speed, with a person at the stop button, and written acceptance criteria.
