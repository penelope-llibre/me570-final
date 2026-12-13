# Milestone 5: Conditional Flow Matching neural network

Extract the update into the existing ME570_Project root, preserving data/expert_10000_seed99. No existing files need replacement. Requires Python 3.11, NumPy, Matplotlib, pytest and PyTorch (CPU is sufficient). If PyTorch is absent, use `conda install -c conda-forge pytorch-cpu` in the me570 environment, or `python -m pip install torch` if using pip. Verify with `python -c "import torch; print(torch.__version__)"`.

## Run from the VS Code terminal

```bash
conda activate me570
python -m pytest -q
python train.py --epochs 5 --output checkpoints/full_data_smoke
python train.py --epochs 100 --seed 42 --output checkpoints/cfm_seed42
```

The default data directory is `data/expert_10000_seed99`. Use `--data-dir data/smoke100` to run with the bundled 100-demonstration dataset instead. The first run uses the full training/validation splits for only 5 epochs; the second starts from scratch for 100 epochs. Each output directory must be new. The held-out test split is not loaded by the training script. Use `python train.py --help` for all options.

## Model and loss

`model.py` defines `FlowMatchingModel` and `load_model`. The default 149 -> 256 -> 256 -> 256 -> 124 model has 201852 trainable parameters and SiLU activations. The public model expects Milestone 4 raw features and returns raw velocities. It internally normalizes positions relative to the lower workspace bounds and scales geometry and velocity by the maximum workspace span (10 by default). Time and mask remain unchanged; padded obstacle triples stay zero. The optimized loss is elementwise MSE divided by span squared; displayed and saved losses are raw workspace units squared. The paper's squared L2 sum differs by the constant number of output components. No safety correction is applied.

Each epoch traverses all training examples once in random order, generating new independent initial trajectories and flow times. Validation uses one fixed independently sampled pair per held-out validation example, making losses comparable across epochs. The independent 16-example overfit check repeats one fixed batch for 300 optimizer updates, requires final MSE below 10% of its initial MSE and does not reuse its weights for full training. CPU and seed 42 are defaults; exact numerical reproducibility across different machines/PyTorch versions is not guaranteed. No resume or early stopping is implemented; use the best validation checkpoint for the next milestone.

## Outputs

`best.pt` (lowest validation MSE), `last.pt` (last completed epoch), `history.csv`, `loss.png`, `training_config.json` (seeds and dataset hashes), `overfit_check.json`, `initial_validation.json`, `summary.json`. Training loss is averaged over batches evaluated before their optimizer updates; validation loss is evaluated after the epoch. `--skip-overfit` disables the preliminary check when explicitly desired. `--threads` sets CPU threads (default 2); `--device cuda` is optional and requires a compatible CUDA installation. Use `--seed` to select the independent training seed.

## Load for Milestone 6

```python
from model import load_model
from flow_matching import make_flow_batch
from dataset import ExpertDataset
import numpy as np

model = load_model('checkpoints/cfm_seed42/best.pt')
ds = ExpertDataset.load('data/expert_10000_seed99', 'val')
b = make_flow_batch(ds, [0], np.random.default_rng(42))
v = model.predict_velocity(b.tau_t[0], float(b.t[0,0]), b.condition[0])
assert v.shape == (64,2)
assert np.all(v[[0,-1]] == 0)
```

The network learns a vector field, not guaranteed safe paths. Inference, Euler integration and CBF safety correction will be implemented in later milestones. The user-generated seed-99 dataset was not accessible for local testing of this implementation.
