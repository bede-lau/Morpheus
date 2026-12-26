# Measured rooms

Teach a robot in your own scan, at its real size. Simulation only: nothing here shows that a real robot would succeed.

## In the app

1. **Room builder.** Import a scan. If it lies on its side, change "Which way is up". Measure two lengths and one check length: click both ends, then type the tape value. Generate the solid shapes, look through them and save.
2. **Swap in objects.** Replace things in the scan with real models. Check the weight, grip and shape of each. They are estimates until you type a value.
3. **Discover skills.** Choose the room under "Your rooms". If it is not ready, the page lists what to fix and links to the place. "Show what is solid" draws the shapes the robot can touch.

In your own room the robot can push things ("Push the tea box 10 cm to the left"). The page suggests 10 cm pushes. You can ask for up to 50 cm, but longer pushes fail more often. Lifting still works only in the demo kitchen.

## What is checked before training

| Refused when | Limit |
| --- | --- |
| Nobody measured the room, or no separate length confirms it | two lengths and one check |
| The check length is off | max(15 mm, 1 %) |
| A fitted length is off, or the scale is uncertain | max(20 mm, 1.5 %), 2 % |
| The scan, the measurements or the shapes no longer belong together | any difference |
| Something has no solid shape, or nobody reviewed it | always |
| A shape still fills the place of a replaced object | 10 mm above its surface |
| Objects overlap, float, slide or fall over | 2 mm, 3 mm, 10 mm or 5° in 2 s |
| The solid shapes and the scan disagree in the robot's camera | median 50 mm, warning at 20 mm |
| The room was changed since you chose it | any physical change |

Drawn, solid and saved sizes must agree within 1 mm on every axis.

## The record

`pipeline/calibrated_room.py` defines it, `pipeline/room_physics.py` checks it in MuJoCo, and `pipeline/training/room_service.py` keeps it in `output/rooms` (set `MORPHEUS_ROOMS` to change that). Every save is a new file named by the SHA-256 of its content, so a run always says which version it used. A run on an old version is refused with status 409, and a result is dropped if the room changes while it runs. A learned skill is reused only in the version it was learned in.

Metres, kilograms, Z up, quaternions `w x y z`, full sizes. `calibration.matrix` turns raw scan points into room metres. Apply it once, to the scan only. Physics uses `statics`, which is `environment.colliders` with the replaced objects cut out.

`simready-replacements` files stay at version 1. An object may now have `dimensions` in metres, or three numbers in `scale`. Old files with one `scale` still work.

| Address | What |
| --- | --- |
| `PUT /api/training/rooms/scans?name=` | Upload a scan |
| `GET`, `POST /api/training/rooms` | List rooms, or make one |
| `GET`, `POST /api/training/rooms/{id}` | Open a room, or save the next version (`baseDigest` names the one you changed) |
| `GET /api/training/rooms/{id}/scan` | The scan file |
| `POST /api/training/rooms/{id}/check` | Everything there is to fix |
| `POST /api/training/discovery` | As before. Your own rooms also need `room_digest` |

## Try it with the synthetic rooms

`tests/fixtures/rooms` holds a galley kitchen and a reading room, made by `scripts/make-room-fixtures.py` and free to share. Private scans and run data stay out of Git.

```sh
python -m pytest tests/test_calibrated_room.py tests/test_calibrated_room_service.py
python scripts/calibrated-room-demo.py --room galley
python scripts/calibrated-room-demo.py --room reading-room
python scripts/calibrated-room-browser.py --demo output/room-demo      # needs the app and its workers
```
