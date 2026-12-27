# Local control benchmarks

The reference kitchen and the SO-101 tabletop answer different questions. The kitchen compares three ways to select speed and steering or arm extension. The tabletop compares three training algorithms on a contact task. Both use MuJoCo 4.1.0 on an Apple M5 Pro, PyTorch 2.15.0, and one CPU thread per benchmark process. Other work ran concurrently on the Mac. Treat elapsed times as approximate.

## Kitchen demo

Each controller passed all 48 trials, with 16 per robot. This panel did not establish a success-rate benefit from PPO. In particular the scripted Stretch controller reached the final stable hold faster than both learned alternatives.

| Robot | Controller | Passed | Mean final error (mm) | Mean simulated duration (s) | Fit time (s) |
|---|---|---:|---:|---:|---:|
| G1 | Teacher | 16/16 | 46.64 | 11.07 | 0 |
| G1 | Imitation | 16/16 | 36.77 | 11.29 | 0.065 |
| G1 | Imitation + PPO | 16/16 | 40.69 | 11.16 | 0.150 |
| Go2 | Teacher | 16/16 | 91.79 | 21.90 | 0 |
| Go2 | Imitation | 16/16 | 97.88 | 22.11 | 0.053 |
| Go2 | Imitation + PPO | 16/16 | 95.68 | 21.86 | 0.118 |
| Stretch | Teacher | 16/16 | 3.38 | 6.56 | 0 |
| Stretch | Imitation | 16/16 | 3.08 | 8.74 | 0.061 |
| Stretch | Imitation + PPO | 16/16 | 3.72 | 10.08 | 0.164 |

* G1 visited the bowl, waited one second and visited the sink. Go2 visited the cup and bowl, waited one second, visited the plate and returned home. Stretch pushed the bowl 6 cm, waited one second and reached 12 cm total travel.
* Each method used the same four reset seeds (410000–410003), each under clean, nudge, slowdown and combined conditions. The benchmark called the production verifier on the full ordered plan. Final error covers only the last goal. The two walking robots used their existing low-level locomotion policies throughout.
* The two students shared initialization seed 7, identical imitation batches and either zero or six reduced-dynamics PPO updates. All evaluations used full native physics. Fit time excludes environment creation and verification. The same mapped kitchen appeared in training and evaluation. Transfer to different layouts, perception errors and end-to-end locomotion learning remain unmeasured.

## SO-101 tabletop

| Algorithm | Placements by training seed (17, 18, 19) | Total placements | Mean final error (mm) | Mean end-to-end wall time per run (s) |
|---|---|---:|---:|---:|
| PPO | 23, 24, 24 | 71/72 | 4.92 | 27.31 |
| TD3 | 24, 24, 24 | 72/72 | 4.09 | 38.73 |
| TQC | 24, 24, 24 | 72/72 | 2.87 | 47.76 |

Every run lifted all 24 cubes. The sole placement miss was PPO on training seed 17, arrangement 200001. Mean final error is the horizontal cube-to-bowl-center distance across every trial, including that miss. All algorithms used the same 24 holdout arrangements across seeds. The 72 outcomes per algorithm therefore cover 24 distinct arrangements. The one-placement difference is weak evidence for switching policies. Keep PPO as the speed baseline and test TQC next on harder placement tolerances.

Each run used 1,920 native training episodes with the same initial configurations (0–1919). Each algorithm evaluated eight fixed selection starts at initialization and after each 48 episodes. Selection maximized placements, then lifts, then minimized mean error. The selected policy ran once on the same 24 unseen arrangements (200000–200023). The held-out score requires measured two-jaw grasp, lift, release and stable placement.

The production PPO implementation uses separate outputs for each phase. The optional [TD3](https://stable-baselines3.readthedocs.io/en/v2.7.1/modules/td3.html) and [TQC](https://sb3-contrib.readthedocs.io/en/v2.7.1/modules/tqc.html) implementations receive the same phase-tagged observations and choose one continuous scalar action at each phase. They use two hidden layers of width 48, discount 0.85, learning rate 0.001, replay batch 64 and a 144-transition warmup. TD3 uses exploration noise with standard deviation 0.2. The comparator is standard TD3. FastTD3's massively parallel training setup was outside this CPU run.

The budget matches training interactions and selection opportunities. Differences in architecture, optimizer, update count and exploration also affect the results. Wall time includes checkpoint selection and the final test. PPO additionally records one diagnostic replay per checkpoint. None of these policies trains from pixels or drives physical hardware.

## Reproduce

Prepare the [training assets, kitchen and tabletop](TRAINING.md) first. Run the kitchen benchmark in the normal training environment.

```sh
python scripts/benchmark-rl.py --suite kitchen --starts 4
```

The arm comparison uses optional packages. For an isolated install on the Mac, activate the training environment and use the following commands. The target directory is ignored by Git.

```sh
deps=.morpheus/training/benchmark-rl-deps
uv pip install --python "$(command -v python)" --target "$deps" --no-deps \
  stable-baselines3==2.7.1 sb3-contrib==2.7.1 gymnasium==1.2.3 \
  cloudpickle farama-notifications pandas matplotlib python-dateutil cycler \
  contourpy fonttools kiwisolver pyparsing six packaging Pillow typing-extensions
export PYTHONPATH="$deps" MPLCONFIGDIR=.morpheus/training/rl-mpl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_benchmark_rl.py
python scripts/benchmark-rl.py --suite arm --seed 17
for seed in 18 19
do
  python scripts/benchmark-rl.py --suite arm --seed "$seed" --out ".morpheus/training/benchmark-rl/seed-$seed"
done
```

The default output directory is `.morpheus/training/benchmark-rl/`. Each robot and method gets a JSON file with individual trials and measurements. Rerunning in the same directory replaces those files. The two extra seed runs use separate directories.
