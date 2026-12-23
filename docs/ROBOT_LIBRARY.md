# Robot library

Run `npm ci` and `npm run dev`, then choose **Robot library** on the home page. The direct route is `/?view=robots&model=so101`. No API keys, backend, sample download or GPU rental are required.

The pinned [MuJoCo Menagerie registry](https://github.com/google-deepmind/mujoco_menagerie/blob/526cc497b73413ecd990200b926be9357c6e6b26/catalog.py) supplies 74 entries. We add 20 physical variants, including mirrored hands, alternate grippers and mobile platforms. The resulting 94 models include 16 end effectors, three biomechanics models and one sensor. The [humanoid list](https://github.com/jk4e/list-ai-humanoid-robots) is a discovery reference. The meshes and model definitions come from Menagerie.

- Search by name, manufacturer directory or category. Drag to orbit, scroll to zoom and use Reset to restore the home pose. Each model is framed independently. Use the XYZ measurements in millimetres to compare home poses.
- Sliders cover named, limited single-axis hinges and slides on single-joint links. They preview kinematics without enforcing contacts, coupled joints or balance. Geometry is simplified and uses material colours. The downloadable GLBs contain visual geometry only. The source link opens the corresponding MJCF.
- **Play arm motion** replays the six SO-101 joint positions recorded at 25 Hz in native MuJoCo. Five position commands exercise reach, gripper closure, lateral motion, release and return. Each endpoint must be within 0.025 radians of its command. This is an unloaded actuator check without a grasped object or learned policy.
- **Train pick and place** opens the [SO-101 training workbench](TRAINING.md#so-101-tabletop). This separate task uses a free cube, a physical bowl and a learned PPO controller.
- **Kitchen tasks** filters for Stretch 3, Go2 and G1. Only these profiles have saved kitchen rollouts. Individual tasks may use an alternate robot configuration. New models require their own controllers, task data and validation before being linked to kitchen results.

## Rebuild the assets

Use a clean source checkout and Python 3.12. From the Morpheus root after installing npm dependencies, run

```sh
git clone https://github.com/google-deepmind/mujoco_menagerie.git ../menagerie
git -C ../menagerie checkout 526cc497b73413ecd990200b926be9357c6e6b26
uv venv --python 3.12 .venv-catalog
uv pip install --python .venv-catalog/bin/python -r requirements.txt meshoptimizer==0.2.30a0 scipy==1.18.1 pillow==13.0.0 playwright==1.65.3
.venv-catalog/bin/playwright install chromium
.venv-catalog/bin/python scripts/import-menagerie.py ../menagerie
.venv-catalog/bin/python scripts/catalog-thumbnails.py
npm test
npm run build
```

The importer compiles the MJCF files, computes forward kinematics, converts visual meshes to Z-up GLBs in metres and records link transforms and joint limits. The three PAL entries use the position-actuated wrappers. Thumbnails are rendered from the exported meshes. Keep [the bundled license notices](../src/catalog/licenses.txt) with the modified assets. Model paths and license identifiers are in [the manifest](../src/catalog/index.json).
