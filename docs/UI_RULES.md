# Interface rules

These must be true in every state of every page, whatever someone clicks, types, resizes or loses connection to. `scripts/ui-properties.py` explores the pages at random and checks them after each action.

```bash
python scripts/ui-properties.py --url http://127.0.0.1:5174 --seeds 1-3
```

Add `--channel chrome` to use an installed Chrome. A failure prints the page, the seed and the last actions. Repeat it with `--pages discover --seeds 8` and the same `--steps`. Timing varies a little, so a rare failure can need several tries.

## Rules

| | Rule | Meaning |
| --- | --- | --- |
| R1 | Page always appears | One main heading and real content within six seconds, also with junk in the address or in saved browser data |
| R2 | No uncaught errors | No exception, unhandled rejection or console error |
| R3 | No raw values in text | Never `undefined`, `NaN`, `Infinity` or `[object Object]` |
| R4 | No sideways scrolling | From 320 px to 1440 px wide |
| R5 | Every control has a name | For screen readers |
| R6 | No repeated ids | |
| R7 | One main button | At the foot of the panel |
| R8 | Main button in sight | Never below the fold |
| R9 | A blocked button says why | Within 1.5 seconds |
| R10 | Simulated views are labelled | The robot library is a model viewer, so it is exempt |
| R11 | Progress stays in range | Bars and sliders stay between their limits |
| R12 | Alerts say something | |
| R13 | Typed text stays text | HTML typed into a field never runs |
| R14 | 3D views are cleaned up | No more than four canvases |
| R15 | A result is never softened | A failed run never reads "Verified" and always gives its reason. An unverified camera backdrop is always named |
| R16 | Work always finishes | Once connections recover, nothing stays on "Loading…" |
| R17 | The page keeps responding | |
| R18 | A dropped connection does not lose a run | Discover shows the final result of a run it was following |
| R19 | One press starts one run | Also with a double click |

R1 to R15 and R19 are safety rules: something bad never happens. R16 to R18 are progress rules: something good does happen in the end.

## How it works

The method follows [Bombadil](https://github.com/antithesishq/bombadil): random actions plus rules that hold over time, not scripted examples. Bombadil itself is not used.

- Reads reach the real workers if they run. Without them, the pages' offline states are tested.
- Changes never reach a worker. Discover gets a pretend run with a random result. Other pages get a refusal.
- Some requests are dropped, delayed or answered with an error page on purpose.

`src/discovery-player.model.test.ts` borrows the idea behind [TLA+](https://github.com/tlaplus/tlaplus). It tries every order of events on the replay controls instead of a sample, and runs with `npm test`.

## Not covered

- Runs that succeed on the route, tabletop arm, object following and obstacle pages. Only their refusals are tested.
- File uploads, Safari, Firefox and real phones.
- Contrast. Check it when colours change.
