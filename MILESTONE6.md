# Milestone 6 — Unmodified Conditional Flow Matching inference

Extract the update into the existing project root. No existing code, dataset or checkpoint needs to be replaced. Activate `me570` and run from the project root.

```bash
python -m pytest -q
python inference.py
```

Defaults: inference seed 99, checkpoint `checkpoints/cfm_seed99/best.pt`, dataset `data/expert_10000_seed99`, validation example 0, 100 Euler steps, CPU. If you trained with another seed, use `--checkpoint` to load that checkpoint without changing the inference seed. If you have not trained a model yet:

```bash
python train.py --epochs 100 --seed 99
```

Examples:

```bash
python inference.py --seed 99 --split val --index 10
python inference.py --seed 99 --scenario random --obstacles 5
python inference.py --seed 99 --split test --index 0 --no-show
python inference.py --seed 99 --steps 200 --output results/cfm_99_200
python inference.py --help
```

The validation split is the default so that the final test split can be kept untouched until the experimental comparison. `--scenario random` does not load the dataset: it generates a new environment using checkpoint geometry. Its environment RNG uses `SeedSequence([environment_seed, 1])` to separate it from the initial-waypoint RNG; it does not reproduce `main.py --seed 99` exactly. Use `--environment-seed` to vary the random environment independently. Seed 99 by default controls initial waypoint sampling, not the checkpoint weights. CPU execution is the tested device.

The result directory defaults to `results/cfm_seed99_val_0_steps100/` for the default command. Existing output directories are protected; specify a new `--output` to rerun. Output files:

- `rollout.npz`: all completed states (`history`, normally 101 x 64 x 2), `times`, `initial_trajectory`, `final_trajectory`, `condition`, `start`, `goal`, `obstacles`, `obstacle_mask`, optional `expert_trajectory` reference.
- `diagnostics.csv`: each state's waypoint/segment safety counts and minimum obstacle barrier; no-obstacle barriers are blank.
- `summary.json`: status, timing, geometry configuration, checkpoint SHA256, scenario and seed, final and initial diagnostics.
- `trajectory.png`: initial, intermediate and final states; red segments are unsafe; green dashed expert reference is visual only.

No A*, CBF, smoothing, clipping, or collision repair is used for generation. Initial waypoint safety is required, not initial polyline safety. A finite completed unsafe path is returned as `unsafe_path` without alteration. Numerical failures return `path=None`, status `nonfinite_velocity` or `nonfinite_state`, and only the completed partial history. Input/config errors raise explicit exceptions. Segment counts include unsafe endpoints; obstacle and boundary waypoint counts may overlap. Planner timing includes source preparation, integration and final validation, not checkpoint loading, environment construction, per-step postprocessing, plotting or saving. The initial and final path lengths are not optimization objectives in this milestone.

API for later CBF comparison:

```python
from model import load_model
from dataset import ExpertDataset
from inference import plan_cfm

model = load_model('checkpoints/cfm_seed99/best.pt')
ds = ExpertDataset.load('data/expert_10000_seed99', 'val')
env = ds.environment(0)
result = plan_cfm(env, model, seed=99, steps=100)
# Reuse result.initial_trajectory in the corrected planner later.
print(result.status, result.success, result.path_length)
```

The full project ZIP additionally includes a seed-99 smoke checkpoint trained for 30 epochs on the 100-demo dataset, not your trained full model. To reproduce the bundled smoke run (new output directory):

```bash
python inference.py --checkpoint checkpoints/smoke_seed99/best.pt --data-dir data/smoke100 --seed 99 --output results/reproduce_smoke99 --no-show
```

Tested: 138 pytest cases, including 14 new inference cases; real checkpoint inference on validation and randomly generated scenarios with seed 99. Neither the user's full dataset nor full checkpoint was available for testing.
