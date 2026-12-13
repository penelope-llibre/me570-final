# Milestones 7–8: CBF solver and corrected CFM

Extract the update into the existing ME570_Project folder. No prior source files,
training data or checkpoints are overwritten. Use the existing seed-99 dataset
and trained `checkpoints/cfm_seed99/best.pt` (or pass `--checkpoint`).

## Install and run in VS Code

```sh
conda activate me570
conda install -c conda-forge cvxpy osqp -y
python cbf.py
python -m pytest -q
python safe_inference.py --seed 99
```

Alternatively install with `python -m pip install -r requirements_cbf.txt`.
CVXPY/OSQP is the default backend. The optional NumPy `active_set` backend solves
the same 2D convex QP by enumerating the possible active constraints; it is not
an approximation by sequential single-obstacle projections. Specify it explicitly:

```sh
python cbf.py --backend active_set
python safe_inference.py --seed 99 --backend active_set
```

CVXPY/OSQP was unavailable in the implementation environment (installation was
blocked by network access); its comparison test was skipped. The active-set
backend passed independent checks against SciPy SLSQP on 50 seeded QPs and a
full paired rollout using the bundled smoke checkpoint. Use `python -m pytest -q`
locally after installing CVXPY to exercise its comparison test.

## Example options

```sh
python safe_inference.py --seed 99 --index 100 --alpha 5 --steps 100
python safe_inference.py --seed 99 --alpha 1 --steps 200
python safe_inference.py --seed 99 --scenario random --environment-seed 25 --obstacles 5
python safe_inference.py --seed 99 --backend active_set --no-show
python safe_inference.py --help
```

Outputs default to `results/paired_seed99_val_0_steps100_alpha5_cvxpy/`.
Use `--output results/another_run` if the directory exists. Each run compares the
same model, same environment and exact same initial waypoint array. Validation
split is the default; reserve test for final evaluation. Expert reference is
plotted only, not used by either planner. Random layouts match Milestone 6's
random stream. Seed controls inference independent of the checkpoint's training seed.

Output files: `cfm/` and `cbf_cfm/` each contain `rollout.npz`, `diagnostics.csv`,
`summary.json`. `comparison.json` includes both results, checkpoint fingerprint,
QP calls/failures, minimum residual and correction counts. `corrections.csv`
records each attempted step, solver statuses for failures, intervention norms,
residuals and QP time. `comparison.png` displays final (or partial) trajectories
and minimum waypoint barriers over time; `corrections.png` plots intervention.

## API and limitations

`cbf.CBFController(env, alpha=5, backend='cvxpy').solve(point, nominal)` returns
`CBFResult` with velocity, residual, correction norm and solver status. It
returns the nominal velocity exactly when feasible and never silently falls
back if a QP fails. Otherwise constraints are solved simultaneously. Residual
acceptance tolerance is 1e-7 by default, so small numerical violations are possible.

`safe_inference.plan_safe_cfm(env, model, seed=99, steps=100, alpha=5,
backend='cvxpy', initial_trajectory=None)` returns `SafeCFMResult`, which shares
Milestone 6's CFMResult fields and adds correction diagnostics. Explicit solver
failure aborts the integration step and returns no final path, with partial
history available. Completed but unsafe paths are retained, not repaired.

The paper's obstacle-only CBF does not constrain workspace walls or connecting
segments. For exact arithmetic, h(p+dt*u) = h(p)+dt*grad(h)@u+dt^2*||u||^2;
if h>=0 and alpha*dt<=1 and constraints hold exactly, this is nonnegative.
The code warns if alpha*dt>1 and records actual geometry after each step.
Safety is checked using strict Milestone 1 geometry, not assumed from QP status.

Timing includes planner preparation, integration, solver calls, and final checks;
shared initial sampling, model loading, plotting, saving, per-state geometry
and separate experimental analysis are excluded in the paired CLI. Safe planner
integration includes collecting solver diagnostics. Do not compare active-set
and OSQP runtime as if they are the same backend. No final evaluation statistics
are claimed from one smoke-test environment.
