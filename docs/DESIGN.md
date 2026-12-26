# Design

Morpheus lets someone try home robots in a simulated copy of a room. The interface has one job: always show where you are, what the simulation is doing, and the one thing to do next.

## Page map

The top bar is the journey. Each step has its own row of pages, plus a "Next" link to the following step.

| Step | Pages | URL |
| --- | --- | --- |
| Home | Start here, and recent Discover runs from this browser | `/` |
| 1 Space | Import a scan | `/?view=train&room=custom` |
| | Room builder: measure, make solid, save | `/?view=builder` (`&room=`), `/builder.html` |
| | Swap in objects, and review those in a saved room | `/?view=objects` (`&room=`) |
| | Take the tour | `/?view=demo` |
| 2 Robot | Robot library | `/?view=robots` |
| 3 Teach | Discover skills, also in your own rooms | `/?view=discover` (`&room=`, `&run=`) |
| | Walk a route | `/?view=train` (`&room=`, `&robot=`) |
| | Tabletop arm | `/?view=train&robot=so101` |
| | Follow an object | `/?view=vision` |
| | Avoid obstacles | `/?view=crossing` (`&crowd=`, `&detour=`) |
| 4 Compare | Compare robots | `/?view=workspace` |

On phones the four steps and Home move to a bar at the bottom.

## Look

Calm and warm, so the robot and its results stand out more than the controls.

- **Colour**: warm off-white, white panels, near-black ink and one accent, navy. Filled buttons, chosen options and the simulation label use a soft navy gradient (`--fill`); lines, links and small marks use flat navy (`--tape`). Green, amber and red are only for verified, uncertain and failed, so the accent must never look like one of them. Soft coral means "live".
- **Simulation label**: a torn piece of navy tape names every simulated view, and fine white corner marks frame it.
- **Type**: Familjen Grotesk for headings, Instrument Sans for everything else. Nothing smaller than 13 px. Sentence case.

Tokens and shared styles are in `src/ui/theme.css`, the navigation in `src/ui/shell.tsx`, and shared parts in `src/ui/kit.tsx`. Use these before adding a page style. `src/ui/recent.ts` remembers runs opened in this browser.

## Page pattern

Every working page is a studio:

- a panel on the left with the choices, which scrolls on its own
- the 3D or camera view beside it, always in sight
- one main button at the foot of the panel, always in sight
- on phones, the view stays on top and the panel scrolls under it

Longer jobs (room builder, swapping objects) use a stepper and show one step at a time. Expert settings sit in folds that show their current value.

## Rules

1. One main button per screen. If it is disabled, say why next to it.
2. Say what happens in plain words. Keep technical detail available in a fold.
3. A result replaces the form at the top of the panel. Nobody should scroll to find out what happened.
4. Never hide or soften a failure, a refusal, an "experimental" label, an assumed scale or where a camera backdrop came from. Colour is never the only sign.
5. Label anything simulated as simulated, and scripted motion as scripted.
6. Every control works from the keyboard, has a visible focus ring and a name. Text meets WCAG AA contrast. Motion stops when the system asks for less.

The rules that a script can check are listed in [UI_RULES.md](UI_RULES.md).
