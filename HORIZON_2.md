# Training with terminal generative time T=2

The new optional `--horizon` argument defaults to 1 for compatibility. The expert dataset is unchanged. Train from scratch with the previous v2 architecture and settings:

```sh
python train.py --data-dir data/expert_10000_seed99 --output checkpoints/cfm_seed99_T2 --horizon 2 --epochs 500 --batch-size 128 --lr 0.001 --hidden-width 512 --hidden-layers 4 --seed 99 --threads 2 --device cpu
```

Run a paired comparison with the same random environment as the previous run:

```sh
python safe_inference.py --checkpoint checkpoints/cfm_seed99_T2/best.pt --scenario random --environment-seed 107 --obstacles 5 --seed 99 --steps 200 --alpha 5 --backend cvxpy --output results/paired_T2_env107 --no-show
python animate_rollout.py --run-dir results/paired_T2_env107
```

Use 200 steps to retain the previous Euler step size of 0.01. Alpha=5 preserves the normalized-time CBF constraint relative to alpha=10 at T=1; use alpha=10 instead to compare the same numerical alpha. The product alpha*dt should be <=1 for the existing Euler waypoint safety bound. This does not guarantee segment safety.

Inspect training pairs with `python inspect_flow.py --horizon 2 --time 1 --no-show --output figures/flow_T2.png`.

Time inputs are normalized by T inside the model; targets and predicted velocities are derivatives with respect to actual generative time. Checkpoints store T; old checkpoints without T load as T=1. Both inference scripts read T from the checkpoint. The T=2 change is a reparameterization, not an extension of physical robot time or a guarantee of better paths. Raw velocity MSE scales with 1/T^2 for equivalent predictions; compare T^2*MSE across horizons.

Run tests with `python -m pytest -q`. No full T=2 checkpoint is included.
