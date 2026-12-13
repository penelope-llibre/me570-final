# ME570 — Milestone 4: Conditional Flow Matching formulation

## Install into your existing VS Code project

Copy `flow_matching.py`, `inspect_flow.py`, `MILESTONE4.md`, and
`tests/test_flow_matching.py` into the matching locations in `ME570_Project`.
No existing source code needs replacing. Keep your existing `data/` folder.
No new dependencies are needed; use the same Python 3.11 `me570` environment.

From the project root:

```sh
conda activate me570
python inspect_flow.py --data-dir data/expert_10000_seed99 --seed 99
python -m pytest -q
```

The path is relative to the project root; if your dataset lives elsewhere, use its
actual path in quotes. The directory should contain `manifest.json`, `train.npz`,
`val.npz`, and `test.npz`. Do not regenerate it. The inspector defaults to
`data/expert_10000_seed99`, training split, batch size 128 and source RNG seed 42.
For the included smoke dataset instead:

```sh
python inspect_flow.py --data-dir data/smoke100 --index 17 --seed 99 --no-show
```

Use `--index 100`, `--time 0.25`, `--seed 7`, or `--batch-size 32` to vary the
example. `--time` sets the plotted example's interpolation time only: the actual
batch still samples independent uniform times. The plotted example has its own RNG
stream so changing batch size does not alter it. `--split val` lets you inspect a
validation example; leave test held out for final experiments. The default figure
is `figures/milestone4_flow.png`; use `--output` to retain multiple figures and
`--no-show` to suppress the window. The inspector selects up to the requested
batch size without replacement; if the split is smaller, it uses the whole split.

## Mathematics (paper Eqs. 2–4)

For each selected expert trajectory `tau1`, reconstruct its own environment and
sample `tau0` independently and uniformly over collision-free workspace points via
rejection sampling. Fix the original start and goal. Draw an independent flow time
for each pair from Uniform[0,1). Then `tau_t = (1-t)*tau0 + t*tau1` and
`u_t = tau1 - tau0`. Endpoints and endpoint velocities are explicitly preserved.
The interpolation is not a safe motion planner: initial *points* are safe, but
segments and intermediate points may collide. Do not filter such interpolations
out of the training distribution; the later CBF filter addresses waypoint safety.

## Python API

```python
import numpy as np
from dataset import ExpertDataset
from flow_matching import make_flow_batch

train = ExpertDataset.load('data/expert_10000_seed99', 'train')
rng = np.random.default_rng(99)  # keep this generator across calls
indices = rng.choice(len(train), size=128, replace=False)
batch = make_flow_batch(train, indices, rng)
print(batch.inputs.shape, batch.targets.shape)
# (128, 149), (128, 124) for the default schema
```

The supplied index order is preserved, and repeated indices are allowed for
sampling different source trajectories for the same expert. Each call draws fresh
source trajectories and times. For Milestone 5 use a separate reproducible RNG for
validation and do not train on validation or test data. No new dataset files are
created, and no existing expert dataset files are modified.

For batch size B, waypoint count N and padded obstacle capacity M:

| Field | Shape | Meaning |
|---|---|---|
| indices | (B,) | Expert indices in loaded split |
| tau0 | (B,N,2) | Random initial waypoints |
| tau1 | (B,N,2) | Expert waypoints |
| t | (B,1) | Generative time |
| tau_t | (B,N,2) | Linear interpolation |
| u_t | (B,N,2) | Target velocity |
| condition | (B,4+4M) | Start, goal, obstacle triples, mask |
| inputs | (B,2(N-2)+1+4+4M) | Interior coordinates, time, condition |
| targets | (B,2(N-2)) | Interior velocity components |

Flatten in row-major order: x1,y1,x2,y2,... (interior only in model arrays).
Condition order is start xy, goal xy, all padded physical (x,y,r) triples in saved
order, then mask as numeric 0/1. Safety margin and workspace are read from the
manifest. Model-facing arrays are still float64 in raw workspace units; no
normalization or PyTorch conversion occurs until Milestone 5. These dimensions
adapt to the loaded manifest. Fixed geometry parameters are not added as inputs;
if varying margins/workspace across training datasets later, revisit conditioning.

## Validation and limits

The full regression suite passed 115 tests (78 prior, 37 new), including
source safety, seed reproducibility, sampling failure limit, t=0/1, per-example
times, fixed endpoints, finite-difference derivative, conditioning order and
mask, batch shapes, and no dataset mutation. The new tests are self-contained
and do not require your 10,000 examples. The inspector ran on the bundled
100-example seed-42 dataset with a separate source seed 99; your local dataset
was not available in this environment. The 128-example batch test draws repeated
indices from a small synthetic fixture, and is not a training run. No neural
network, optimizer, CFM inference or CBF QP has been implemented at this milestone.
