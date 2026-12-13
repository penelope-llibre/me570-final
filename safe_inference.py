"""Milestone 8: paired unmodified and obstacle-CBF-corrected CFM rollouts."""
import argparse
import csv
import hashlib
import json
from dataclasses import dataclass, replace, asdict
from pathlib import Path
from time import perf_counter
import numpy as np
from cbf import CBFController
from dataset import ExpertDataset
from environment import Environment
from flow_matching import sample_initial_trajectory
from inference import (CFMResult, check_compatible, environment_condition,
                       diagnose_path, plan_cfm, save_result)


@dataclass(frozen=True)
class StepCorrection:
    step: int
    t: float
    completed: bool
    evaluated_waypoints: int
    corrected_waypoints: int
    solver_calls: int
    inaccurate_solves: int
    solver_failures: int
    correction_l2: float
    max_correction: float
    min_residual: float | None
    qp_time: float
    failed_waypoint: int | None
    failure_status: str | None
    solver_status: str | None


@dataclass(frozen=True)
class SafeCFMResult(CFMResult):
    corrections: tuple[StepCorrection, ...]
    alpha: float
    backend: str
    tolerance: float

    @property
    def solver_failures(self):
        return sum(s.solver_failures for s in self.corrections)

    @property
    def solver_calls(self):
        return sum(s.solver_calls for s in self.corrections)


def plan_safe_cfm(env, model, *, seed=99, steps=100, alpha=5., backend='cvxpy',
                  tolerance=1e-7, initial_trajectory=None, velocity_scale=1.5):
    """Eq. 19, with no clipping, segment repair, or endpoint motion.

    A failed QP aborts the whole integration step; finite partial history is
    retained, but path=None. Completed unsafe polylines are returned unchanged.
    """
    if not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError('steps must be a positive integer.')
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError('seed must be a nonnegative integer.')
    if not np.isfinite(velocity_scale) or velocity_scale <= 0:
        raise ValueError("velocity_scale must be finite and positive.")
    started = perf_counter()
    check_compatible(model, env)
    condition = environment_condition(env)
    n = env.config.num_waypoints
    p = (sample_initial_trajectory(env, np.random.default_rng(seed)) if initial_trajectory is None
         else np.array(initial_trajectory, dtype=np.float64, copy=True))
    if p.shape != (n,2) or not np.isfinite(p).all():
        raise ValueError('Invalid initial trajectory shape or values.')
    if not np.array_equal(p[[0,-1]], np.stack([env.start, env.goal])):
        raise ValueError('Initial endpoints must match environment.')
    if not all(env.is_point_safe(q) for q in p):
        raise ValueError('All initial waypoints must be safe.')
    initial = p.copy()
    controller = CBFController(env, alpha, backend, tolerance)
    history, times, corrections = [p.copy()], [0.], []
    status = 'success'
    horizon = getattr(model, "horizon", 1.0)
    dt = horizon / steps
    integration_started = perf_counter()
    for k in range(steps):
        v = np.asarray(model.predict_velocity(p, horizon*k/steps, condition), dtype=float) * velocity_scale
        if v.shape != p.shape:
            raise ValueError('Model returned an invalid velocity shape.')
        if not np.isfinite(v).all():
            status = 'nonfinite_velocity'
            break
        u = np.zeros_like(v)
        norms, residuals = [], []
        called = inaccurate = failures = evaluated = 0
        failed_index = failure = solver_status = None
        qp_started = perf_counter()
        for i in range(1,n-1):
            r = controller.solve(p[i], v[i])
            evaluated += 1
            called += int(r.solver_called)
            inaccurate += int(r.solver_status == 'optimal_inaccurate')
            if r.min_residual is not None:
                residuals.append(r.min_residual)
            if not r.success:
                failures += 1
                failed_index, failure, solver_status = i, r.status, r.solver_status
                status = 'cbf_solver_failure'
                break
            u[i] = r.velocity
            norms.append(r.correction_norm)
        qp_time = perf_counter()-qp_started
        if not failures:
            candidate = p.copy()
            with np.errstate(over='ignore', invalid='ignore'):
                candidate[1:-1] += dt*u[1:-1]
            if not np.isfinite(candidate).all():
                status = 'nonfinite_state'
        completed = status == 'success'
        corrections.append(StepCorrection(k, horizon*k/steps, completed, evaluated,
                           sum(x>0 for x in norms), called, inaccurate, failures,
                           float(np.linalg.norm(norms)), max(norms, default=0.),
                           min(residuals, default=None), qp_time, failed_index, failure, solver_status))
        if not completed:
            break
        p = candidate
        history.append(p.copy())
        times.append(horizon*(k+1)/steps)
    integration_time = perf_counter()-integration_started
    diagnostics = length = path = None
    if status == 'success':
        path = p.copy()
        diagnostics = diagnose_path(env,path)
        with np.errstate(over='ignore', invalid='ignore'):
            length = float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum())
        if not np.isfinite(length):
            length = None
        if not diagnostics.path_safe:
            status = 'unsafe_path'
    return SafeCFMResult(status, path, initial, np.array(times), np.stack(history), condition,
                         perf_counter()-started, integration_time, diagnostics, length,
                         tuple(corrections), float(alpha), backend, float(tolerance))


def save_comparison(output, env, baseline, safe, metadata, expert=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    a = save_result(output/'cfm', env, baseline, dict(metadata,method='cfm'), expert)
    b = save_result(output/'cbf_cfm', env, safe, dict(metadata,method='cbf_cfm',alpha=safe.alpha,
                    backend=safe.backend,tolerance=safe.tolerance), expert)
    rows = [asdict(s) for s in safe.corrections]
    with (output/'corrections.csv').open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=list(StepCorrection.__dataclass_fields__))
        writer.writeheader(); writer.writerows(rows)
    summary = dict(metadata, alpha=safe.alpha, backend=safe.backend, tolerance=safe.tolerance,
                   identical_initial=np.array_equal(baseline.initial_trajectory,safe.initial_trajectory),
                   alpha_dt=safe.alpha*metadata.get('dt', metadata.get('horizon', 1.0)/metadata['steps']), solver_calls=safe.solver_calls,
                   solver_failures=safe.solver_failures,
                   inaccurate_solves=sum(s.inaccurate_solves for s in safe.corrections),
                   corrected_waypoint_updates=sum(s.corrected_waypoints for s in safe.corrections if s.completed),
                   qp_time=sum(s.qp_time for s in safe.corrections),
                   min_constraint_residual=min((s.min_residual for s in safe.corrections if s.min_residual is not None),default=None),
                   cfm=a, cbf_cfm=b)
    (output/'comparison.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return summary


def plot_comparison(output,env,baseline,safe,expert=None,show=True):
    import matplotlib.pyplot as plt
    from visualization import plot_environment
    fig,axes=plt.subplots(1,3,figsize=(15,5),layout='constrained')
    from matplotlib.patches import Rectangle
    both=np.concatenate([baseline.history[-1],safe.history[-1]])
    c=env.config
    xlim=(min(c.x_min,both[:,0].min()),max(c.x_max,both[:,0].max()))
    ylim=(min(c.y_min,both[:,1].min()),max(c.y_max,both[:,1].max()))
    for ax,result,label in zip(axes[:2],(baseline,safe),('Unmodified CFM','CBF-corrected CFM')):
        p=result.history[-1]; d=diagnose_path(env,p)
        plot_environment(env,ax=ax)
        if expert is not None:
            ax.plot(*expert.T,'--',color='#23835c',lw=1.4,label='Expert reference')
        for a,b in zip(p[:-1],p[1:]):
            ax.plot([a[0],b[0]],[a[1],b[1]],color='#356ca6' if env.is_segment_safe(a,b) else '#c43c3c',lw=1.25,alpha=.85)
        ax.scatter(*p[1:-1].T,s=9,color='#356ca6')
        ax.set_title(f'{label} | t={result.times[-1]:.2f}\n{result.status}; {d.unsafe_segments} unsafe segments',fontsize=10)
        ax.set_xlim(*xlim); ax.set_ylim(*ylim)
        ax.add_patch(Rectangle((c.x_min,c.y_min),c.x_max-c.x_min,c.y_max-c.y_min,fill=False,ec='black',lw=1))
    ax=axes[2]
    for r,label in [(baseline,'CFM'),(safe,'CBF-CFM')]:
        vals=[min((h for p in state for h in env.barrier_values(p)),default=np.nan) for state in r.history]
        ax.plot(r.times,vals,label=label)
    ax.axhline(0,color='black',lw=1,ls='--'); ax.set(xlabel='Generative time',ylabel='Minimum waypoint barrier',title='Obstacle safety over flow time')
    ax.legend(); ax.grid(alpha=.25)
    if not env.obstacles: ax.text(.5,.5,'No obstacles',ha='center',transform=ax.transAxes)
    fig.suptitle('Paired inference | identical initial waypoints | red: unsafe segment',fontweight='bold')
    fig.savefig(Path(output)/'comparison.png',dpi=150,bbox_inches='tight')
    # Correction time series is separate from post-rollout geometry diagnostics.
    fig2,ax2=plt.subplots(figsize=(8,4),layout='constrained')
    ax2.plot([s.t for s in safe.corrections],[s.correction_l2 for s in safe.corrections])
    ax2.set(xlabel='Generative time (before update)',ylabel='L2 norm of waypoint velocity corrections',title='CBF intervention over flow time')
    ax2.grid(alpha=.25); fig2.savefig(Path(output)/'corrections.png',dpi=150)
    if show: plt.show()
    plt.close(fig); plt.close(fig2)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=Path('checkpoints/cfm_seed99/best.pt'))
    parser.add_argument('--data-dir',type=Path,default=Path('data/expert_10000_seed99'))
    parser.add_argument('--split',choices=['train','val','test'],default='val')
    parser.add_argument('--index',type=int,default=0)
    parser.add_argument('--seed',type=int,default=99)
    parser.add_argument('--steps',type=int,default=100)
    parser.add_argument('--velocity-scale', type=float, default=1.0, help='Scale the nominal vector field before CBF correction; baseline unchanged.')
    parser.add_argument('--alpha',type=float,default=5.)
    parser.add_argument('--backend',choices=['cvxpy','active_set'],default='cvxpy')
    parser.add_argument('--tolerance',type=float,default=1e-7)
    parser.add_argument('--scenario',choices=['dataset','random'],default='dataset')
    parser.add_argument('--environment-seed',type=int)
    parser.add_argument('--obstacles',type=int)
    parser.add_argument('--min-obstacle-gap', type=float, default=None, help='Override checkpoint gap for random layouts only.')
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--no-show',action='store_true')
    args=parser.parse_args()
    if not np.isfinite(args.velocity_scale) or args.velocity_scale <= 0: parser.error("velocity-scale must be finite and positive.")
    if min(args.seed,args.index)<0 or min(args.steps,args.threads)<1 or (args.environment_seed is not None and args.environment_seed<0): parser.error('Invalid seed/index/steps/threads.')
    if not np.isfinite(args.alpha) or args.alpha<=0 or not np.isfinite(args.tolerance) or args.tolerance<=0: parser.error('alpha and tolerance must be finite and positive.')
    if args.scenario=='dataset' and (args.obstacles is not None or args.environment_seed is not None or args.min_obstacle_gap is not None): parser.error('Environment options require --scenario random.')
    if not args.checkpoint.is_file(): parser.error(f'Checkpoint not found: {args.checkpoint}')
    import torch
    from model import load_model
    torch.set_num_threads(args.threads)
    model=load_model(args.checkpoint,device=args.device)
    expert=None
    meta=dict(checkpoint=str(args.checkpoint),checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),seed=args.seed,steps=args.steps,dt=model.horizon/args.steps,horizon=model.horizon,scenario=args.scenario,device=args.device)
    if args.scenario=='dataset':
        ds=ExpertDataset.load(args.data_dir,args.split)
        if args.index>=len(ds): parser.error('Index outside selected split.')
        env=ds.environment(args.index); expert=ds[args.index]['trajectory']
        meta.update(data_dir=str(args.data_dir),split=args.split,index=args.index)
        tag=f'{args.split}_{args.index}'
    else:
        es=args.seed if args.environment_seed is None else args.environment_seed
        config = model.config if args.min_obstacle_gap is None else replace(model.config, min_obstacle_gap=args.min_obstacle_gap)
        env=Environment.random(config,rng=np.random.default_rng(np.random.SeedSequence([es,1])),n_obstacles=args.obstacles)
        meta.update(environment_seed=es,requested_obstacles=args.obstacles)
        tag=f'random_env{es}_obs{len(env.obstacles)}'
    output=args.output or Path('results')/f'paired_seed{args.seed}_{tag}_steps{args.steps}_alpha{args.alpha:g}_{args.backend}_gain{args.velocity_scale:g}'
    if output.exists(): parser.error(f'Output exists: {output}. Choose a new --output.')
    if args.alpha*model.horizon/args.steps>1: print('WARNING: alpha*dt > 1; Euler waypoint safety bound does not apply.')
    # Same seed and sampling function as milestone 6. Copy identical source to each planner.
    initial=sample_initial_trajectory(env,np.random.default_rng(args.seed))
    baseline=plan_cfm(env,model,seed=args.seed,steps=args.steps,initial_trajectory=initial)
    try:
        safe=plan_safe_cfm(env,model,seed=args.seed,steps=args.steps,alpha=args.alpha,backend=args.backend,tolerance=args.tolerance,initial_trajectory=initial,velocity_scale=args.velocity_scale)
    except (ImportError,RuntimeError) as e:
        parser.error(str(e))
    meta.update(cbf_velocity_scale=args.velocity_scale, baseline_velocity_scale=1.0)
    summary=save_comparison(output,env,baseline,safe,meta,expert)
    for name,r in [('CFM',baseline),('CBF-CFM',safe)]:
        print(f'{name}: {r.status} | steps {r.completed_steps}/{args.steps} | time {r.planning_time:.6f} s | length {r.path_length}')
        if r.diagnostics: print('  ',asdict(r.diagnostics))
    print('Identical initial:',summary['identical_initial'],'| QP calls:',safe.solver_calls,'| failures:',safe.solver_failures,'| minimum residual:',summary['min_constraint_residual'])
    plot_comparison(output,env,baseline,safe,expert,show=not args.no_show)
    print('Saved:',output)


if __name__=='__main__': main()
