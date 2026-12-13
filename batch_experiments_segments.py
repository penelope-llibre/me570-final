"""Reproducible paired A*/CFM/CBF-CFM experiments; resume and regenerate plots."""
import argparse
import csv
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np
from environment import Environment
from astar import plan_astar
from inference import plan_cfm, diagnose_path
from safe_inference import plan_safe_cfm
from flow_matching import sample_initial_trajectory

class ScaledModel:
    def __init__(self, model, gain):
        self.model, self.gain = model, gain
    def __getattr__(self, key):
        return getattr(self.model, key)
    def predict_velocity(self, *args):
        return self.gain * self.model.predict_velocity(*args)

def write_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)

def row_for(result, env, base, method, gain=None, alpha=None):
    path = result.path
    d = (result.diagnostics if hasattr(result, 'diagnostics') else
         diagnose_path(env, path) if path is not None and len(path) >= 2 else None)
    row = dict(base, method=method, gain=gain, alpha=alpha, status=result.status,
               success=bool(result.success), planning_time_s=float(result.planning_time),
               path_length=result.path_length, collision=None if d is None else not d.path_safe,
               unsafe_segments=None if d is None else d.unsafe_segments,
               unsafe_waypoints=None if d is None else d.unsafe_waypoints,
               out_of_bounds_waypoints=None if d is None else d.out_of_bounds_waypoints,
               final_min_barrier=None if d is None else d.min_barrier,
               rollout_min_barrier=None, rollout_barrier_violation=None,
               completed_steps=None, solver_calls=None, solver_failures=None,
               correction_l2_sum=None, qp_time_s=None)
    if hasattr(result, 'history'):
        row['completed_steps'] = result.completed_steps
        centers = np.array([o.center for o in env.obstacles])
        if len(centers):
            radii = np.array([o.inflated_radius(env.config.safety_margin) for o in env.obstacles])
            h = ((result.history[:,:,None,:] - centers)**2).sum(axis=-1) - radii**2
            row['rollout_min_barrier'] = float(h.min())
            row['rollout_barrier_violation'] = bool(h.min() < -1e-7)
    if hasattr(result, 'corrections'):
        row.update(solver_calls=result.solver_calls, solver_failures=result.solver_failures,
                   correction_l2_sum=sum(s.correction_l2 for s in result.corrections),
                   qp_time_s=sum(s.qp_time for s in result.corrections))
    return row

def label(r):
    return r['method']

def csv_write(path, rows):
    if not rows: return
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def summarize(rows):
    out = []
    for count in [None] + sorted({r['obstacles'] for r in rows}):
        for name in dict.fromkeys(map(label, rows)):
            rr = [r for r in rows if label(r)==name and (count is None or r['obstacles']==count)]
            if not rr: continue
            valid = [r for r in rr if r['collision'] is not None]
            success = [r for r in rr if r['success']]
            def mean(key, subset):
                v = [r[key] for r in subset if r[key] is not None]
                return float(np.mean(v)) if v else None
            out.append(dict(configuration=name, obstacles='all' if count is None else count,
                trials=len(rr), successes=len(success), success_rate=len(success)/len(rr),
                final_paths=len(valid), collision_rate_among_returned=mean('collision',valid),
                no_path_count=len(rr)-len(valid), rollout_violation_rate=mean('rollout_barrier_violation',rr),
                mean_planning_time_s=mean('planning_time_s',rr),
                median_planning_time_s=float(np.median([r['planning_time_s'] for r in rr])),
                mean_success_path_length=mean('path_length',success),
                mean_rollout_min_barrier=mean('rollout_min_barrier',rr)))
    return out

def report(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = [r for p in sorted((output/'cases').glob('*.json')) for r in json.loads(p.read_text())['rows']]
    if not rows: raise RuntimeError('No completed cases to report.')
    csv_write(output/'trials.csv', rows)
    summary = summarize(rows); csv_write(output/'summary.csv',summary)
    if any((r['method']=='CFM' and r['gain']!=1) or (r['method']=='CBF-CFM' and (r['gain']!=1 or r['alpha']!=5)) for r in rows):
        raise ValueError('Use a single-configuration, no-retry output directory.')
    configs = list(dict.fromkeys(map(label,rows)))
    groups = {n:[r for r in rows if label(r)==n] for n in configs}
    plots = output/'graphs'; plots.mkdir(exist_ok=True)
    def save(fig, name):
        fig.tight_layout(); fig.savefig(plots/(name+'.png'),dpi=300,bbox_inches='tight'); fig.savefig(plots/(name+'.pdf'),bbox_inches='tight'); plt.close(fig)
    overall = [r for r in summary if r['obstacles']=='all']
    for key, title in [('success_rate','Final collision-free success rate'),('collision_rate_among_returned','Collision rate among returned paths'),('rollout_violation_rate','Waypoint barrier violation rate during rollout')]:
        data = [r for r in overall if r[key] is not None]
        if not data: continue
        fig, ax = plt.subplots(figsize=(9,max(3, .42*len(data)+1.5)))
        y = np.arange(len(data)); vals = [100*r[key] for r in data]
        ax.barh(y,vals); ax.set_yticks(y,[r['configuration'] for r in data]); ax.invert_yaxis(); ax.set(xlim=(0,105),xlabel='Percent (%)',title=title)
        for i,v in enumerate(vals): ax.text(v+1,i,f'{v:.1f}%',va='center',fontsize=8)
        save(fig,key)
    counts = sorted({r['obstacles'] for r in rows})
    fig,ax=plt.subplots(figsize=(9,5))
    for name in configs:
        s=[r for r in summary if r['configuration']==name and r['obstacles']!='all']; ax.plot([r['obstacles'] for r in s],[100*r['success_rate'] for r in s],marker='o',label=name)
    ax.set(xticks=counts,ylim=(-2,102),xlabel='Number of obstacles',ylabel='Success rate (%)'); ax.legend(fontsize=7,bbox_to_anchor=(1.02,1),loc='upper left'); ax.grid(alpha=.25); save(fig,'success_vs_obstacles')
    for key,title,successful in [('planning_time_s','Planning time (s)',False),('path_length','Path length (successful paths only)',True),('rollout_min_barrier','Minimum rollout waypoint barrier',False),('unsafe_segments','Final unsafe segment count',False)]:
        vals={n:[r[key] for r in rr if r[key] is not None and (not successful or r['success'])] for n,rr in groups.items()}; vals={n:v for n,v in vals.items() if v}
        if not vals: continue
        fig,ax=plt.subplots(figsize=(9,max(3,.42*len(vals)+1.5))); ax.boxplot(list(vals.values()), orientation='horizontal', tick_labels=list(vals), showfliers=True); ax.set_xlabel(title); ax.grid(axis='x',alpha=.25); save(fig,key+'_boxplot')
        # Separate histogram panels share bin edges, including constant-valued cases.
        allv=np.concatenate([np.asarray(v) for v in vals.values()]); bins=np.histogram_bin_edges(allv,bins=25)
        fig,axes=plt.subplots(len(vals),1,figsize=(8,max(3,1.6*len(vals))),sharex=True,squeeze=False)
        for ax,(name,v) in zip(axes[:,0],vals.items()):
            ax.hist(v,bins=bins); ax.set_ylabel('Count'); ax.set_title(f'{name} (n={len(v)})',fontsize=9,loc='left')
        axes[-1,0].set_xlabel(title); save(fig,key+'_histograms')
    # Matched differences isolate CBF effect at the same gain, with both paths successful for length.
    paired=[]
    for p in sorted((output/'cases').glob('*.json')):
        rr=json.loads(p.read_text())['rows']; baselines={r['gain']:r for r in rr if r['method']=='CFM'}
        for r in rr:
            if r['method']!='CBF-CFM' or r['gain'] not in baselines: continue
            b=baselines[r['gain']]; paired.append(dict(case_id=r['case_id'],configuration=label(r),obstacles=r['obstacles'],gain=r['gain'],alpha=r['alpha'],baseline_success=b['success'],cbf_success=r['success'],success_delta=int(r['success'])-int(b['success']),time_delta_s=r['planning_time_s']-b['planning_time_s'],path_length_delta=r['path_length']-b['path_length'] if r['success'] and b['success'] else None))
    csv_write(output/'paired_differences.csv',paired)
    reductions=[]
    for p in sorted((output/'cases').glob('*.json')):
        rr={r['method']:r for r in json.loads(p.read_text())['rows']}
        b,c=rr['CFM'],rr['CBF-CFM']
        x,y=b['unsafe_segments'],c['unsafe_segments']
        reductions.append(dict(case_id=b['case_id'],obstacles=b['obstacles'],
            cfm_success=b['success'],cbf_success=c['success'],cfm_unsafe_segments=x,
            cbf_unsafe_segments=y,segment_reduction=x-y if x is not None and y is not None else None))
    csv_write(output/'segment_reductions.csv',reductions)
    valid=[r for r in reductions if r['segment_reduction'] is not None]
    stats=[]
    for count in [None]+counts:
        subset=[r for r in reductions if count is None or r['obstacles']==count]
        v=[r for r in subset if r['segment_reduction'] is not None]
        d=[r['segment_reduction'] for r in v]
        stats.append(dict(obstacles='all' if count is None else count,total_pairs=len(subset),
            comparable_pairs=len(v),missing_pairs=len(subset)-len(v),improved=sum(x>0 for x in d),
            unchanged=sum(x==0 for x in d),worsened=sum(x<0 for x in d),
            mean_reduction=float(np.mean(d)) if d else None,
            net_reduction=sum(d) if d else None))
    csv_write(output/'segment_reduction_summary.csv',stats)
    if valid:
        d=np.array([r['segment_reduction'] for r in valid])
        fig,ax=plt.subplots(figsize=(9,5))
        bins=np.arange(min(0,d.min())-.5,max(0,d.max())+1.5,1)
        ax.hist(d,bins=bins,edgecolor='white'); ax.axvline(0,color='black',ls='--')
        ax.set(xlabel='Unsafe segments removed (CFM minus CBF-CFM)',ylabel='Environment count',
               title=f'Paired segment reduction ({len(valid)}/{len(reductions)} comparable environments)')
        save(fig,'segment_collision_reduction_histogram')
        fig,ax=plt.subplots(figsize=(9,5)); xx=np.arange(len(counts)); width=.36
        means=[[np.mean([r[k] for r in valid if r['obstacles']==n]) if any(r['obstacles']==n for r in valid) else np.nan for n in counts] for k in ['cfm_unsafe_segments','cbf_unsafe_segments']]
        ax.bar(xx-width/2,means[0],width,label='CFM'); ax.bar(xx+width/2,means[1],width,label='CBF-CFM')
        ax.set(xticks=xx,xticklabels=[f"{n} (n={sum(r['obstacles']==n for r in valid)})" for n in counts],xlabel='Obstacle count (comparable pairs)',ylabel='Mean unsafe segments'); ax.legend()
        save(fig,'segment_collisions_vs_obstacles')
        fig,ax=plt.subplots(figsize=(7,4)); ax.bar(['Improved','Unchanged','Worsened'],[sum(d>0),sum(d==0),sum(d<0)])
        ax.set(ylabel='Environment count',title=f'CBF segment collision outcomes (n={len(valid)})'); save(fig,'segment_collision_outcomes')

    for key,xlabel in [('time_delta_s','CBF minus gain-matched CFM planning time (s)'),('path_length_delta','CBF minus gain-matched CFM path length (both successful)')]:
        data={n:[r[key] for r in paired if r['configuration']==n and r[key] is not None] for n in dict.fromkeys(r['configuration'] for r in paired)}; data={n:v for n,v in data.items() if v}
        if data:
            fig,ax=plt.subplots(figsize=(9,max(3,.42*len(data)+1.5))); ax.boxplot(list(data.values()), orientation='horizontal', tick_labels=list(data)); ax.axvline(0,ls='--',color='black'); ax.set_xlabel(xlabel); save(fig,key+'_paired')
    print(f'Report: {len(rows)} planner runs; {len(list((output/"cases").glob("*.json")))} cases; {plots}',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,default=Path('checkpoints/cfm_seed99_T10_N50_gap1/best.pt'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--trials-per-count',type=int,default=20)
    p.add_argument('--obstacle-counts',type=int,nargs='+',default=[1,2,3,4,5])
    p.add_argument('--environment-seed',type=int,default=100000)
    p.add_argument('--source-seed',type=int,default=99)
    p.add_argument('--steps',type=int,default=100)
    p.add_argument('--alphas',type=float,nargs='+',default=[5])
    p.add_argument('--gains',type=float,nargs='+',default=[1])
    p.add_argument('--min-obstacle-gap',type=float,default=1.)
    p.add_argument('--backend',choices=['active_set','cvxpy'],default='active_set')
    p.add_argument('--threads',type=int,default=2); p.add_argument('--device',default='cpu')
    p.add_argument('--plots-only',action='store_true')
    a=p.parse_args()
    if a.plots_only: report(a.output); return
    if a.alphas != [5.] or a.gains != [1.]: p.error('This comparison requires --alphas 5 --gains 1.')
    if min(a.trials_per_count,a.steps,a.threads)<1 or min(a.environment_seed,a.source_seed)<0 or any(not np.isfinite(v) or v<=0 for v in a.alphas+a.gains) or not np.isfinite(a.min_obstacle_gap) or a.min_obstacle_gap<0: p.error('Invalid experiment parameters.')
    import torch
    from model import load_model
    torch.set_num_threads(a.threads)
    model=load_model(a.checkpoint,device=a.device)
    if any(n<1 or n>model.config.max_obstacles for n in a.obstacle_counts): p.error('Obstacle count outside model capacity.')
    gains=list(dict.fromkeys([1.]+a.gains)); alphas=list(dict.fromkeys(a.alphas)); counts=list(dict.fromkeys(a.obstacle_counts))
    config=replace(model.config,min_obstacle_gap=a.min_obstacle_gap)
    manifest=dict(checkpoint=str(a.checkpoint),checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),horizon=model.horizon,config=asdict(config),steps=a.steps,alphas=alphas,gains=gains,counts=counts,trials_per_count=a.trials_per_count,environment_seed=a.environment_seed,source_seed=a.source_seed,backend=a.backend,device=a.device,threads=a.threads)
    a.output.mkdir(parents=True,exist_ok=True); cases=a.output/'cases'; cases.mkdir(exist_ok=True); mp=a.output/'manifest.json'
    if mp.exists() and json.loads(mp.read_text())!=manifest: p.error('Output manifest differs; use a new output directory.')
    write_json(mp,manifest)
    if max(alphas)*model.horizon/a.steps>1: print('WARNING: alpha*dt > 1 for at least one configuration.',flush=True)
    total=len(counts)*a.trials_per_count
    for j,n in enumerate(counts):
        for i in range(a.trials_per_count):
            es=a.environment_seed+j*a.trials_per_count+i; cid=f'n{n}_env{es}'; dest=cases/(cid+'.json')
            if dest.exists(): continue
            env=Environment.random(config,rng=np.random.default_rng(np.random.SeedSequence([es,1])),n_obstacles=n)
            initial=sample_initial_trajectory(env,np.random.default_rng(a.source_seed))
            base=dict(case_id=cid,environment_seed=es,source_seed=a.source_seed,obstacles=n,horizon=model.horizon,waypoints=config.num_waypoints,steps=a.steps,min_obstacle_gap=a.min_obstacle_gap,backend=a.backend)
            astar=plan_astar(env)
            rows=[row_for(astar,env,base,'A*')]
            paths={'A*':None if astar.path is None else np.asarray(astar.path).tolist()}
            for g in gains:
                r=plan_cfm(env,ScaledModel(model,g),seed=a.source_seed,steps=a.steps,initial_trajectory=initial)
                rows.append(row_for(r,env,base,'CFM',g))
                paths['CFM']=None if r.path is None else np.asarray(r.path).tolist()
            for g in gains:
                for alpha in alphas:
                    r=plan_safe_cfm(env,model,seed=a.source_seed,steps=a.steps,alpha=alpha,backend=a.backend,initial_trajectory=initial,velocity_scale=g)
                    rows.append(row_for(r,env,base,'CBF-CFM',g,alpha))
                    paths['CBF-CFM']=None if r.path is None else np.asarray(r.path).tolist()
            write_json(dest,dict(rows=rows,paths=paths,start=env.start.tolist(),goal=env.goal.tolist(),obstacles=[dict(center=o.center.tolist(),radius=o.radius) for o in env.obstacles],initial=initial.tolist()))
            print(f'[{j*a.trials_per_count+i+1}/{total}] {cid}: {sum(r["success"] for r in rows)}/{len(rows)} successful',flush=True)
    report(a.output)

if __name__=='__main__': main()
