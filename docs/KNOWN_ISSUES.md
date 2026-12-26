# Known issues

Problems that exist with and without the interface redesign (#32).

## "Frame has no objects" on the cupboard task

`scripts/discovery-browser.py` stops here with the kitchen task "Open the cupboard". It is a mistake in the check, not in the page or the run.

```bash
python scripts/discovery-browser.py --url http://127.0.0.1:5174 --room kitchen --task "Open the cupboard"
```

- **Result:** `AssertionError: ('Frame has no objects', {'time': 0.0, 'phase': 'control', ...})`, on the first recorded frame.
- **Same on both versions:** seen with the pages at `85ab628`, before the redesign, and with the redesigned pages. The redesign changes no file in `pipeline/`.
- **Cause:** the check reads the finished job from the worker, not the page. A task that only opens the door has no loose object in the scene, so every frame records `objects: []`. `evaluate()` requires at least one object and then measures how far one moved.
- **To fix:** for a door task, check the hinge angle in the job's evidence instead of an object's movement.

## Crowd speed check

`scripts/crowd-browser.py` fails now and then on its speed assertion, on the pages from before and after the redesign. It measures real time, so it needs an otherwise idle computer. On an idle one (26 December 2026) it passed 12 of 12 runs of the default scene: both robots, both sides, three times each, at 12.9 to 13.7 decisions a second. The other scenes and the interruption modes were not repeated.
