"""Replay saved Milestone 6 or 8 rollouts. Run from ME570_Project."""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter
from matplotlib.collections import LineCollection
from matplotlib.widgets import Slider, Button
from matplotlib.patches import Rectangle

from config import Config
from environment import Environment, Obstacle
from visualization import plot_environment


def load_run(folder):
    with np.load(folder / 'rollout.npz', allow_pickle=False) as data:
        run = {key: data[key] for key in data.files}
    summary = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
    config = Config(**summary['config'])
    env = Environment([Obstacle(*row) for row in run['obstacles'][run['obstacle_mask'].astype(bool)]],
                      start=run['start'], goal=run['goal'], config=config)
    horizon = float(summary.get("horizon", 1.0))
    if not np.isfinite(horizon) or horizon <= 0:
        raise ValueError("Invalid rollout horizon.")
    run["horizon"] = horizon
    times, history = run['times'], run['history']
    if (times.ndim != 1 or len(times) == 0 or history.ndim != 3 or
            history.shape != (len(times), config.num_waypoints, 2) or
            not np.isfinite(history).all() or not np.isfinite(times).all() or
            times[0] != 0 or times[-1] > horizon or np.any(np.diff(times) <= 0)):
        raise ValueError(f'Invalid rollout history: {folder}')
    run['env'] = env
    run['status'] = summary['status']
    run['barriers'] = np.array([min((h for p in state for h in env.barrier_values(p)), default=np.nan)
                                for state in history])
    run['safe_edges'] = np.array([[env.is_segment_safe(a, b) for a, b in zip(state[:-1], state[1:])]
                                  for state in history])
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, help='Paired results directory or individual rollout directory. Default: latest paired run.')
    parser.add_argument('--fps', type=int, default=15, help='Playback frames per second')
    parser.add_argument('--save', type=Path, help='Optional GIF or MP4 output file')
    parser.add_argument('--no-show', action='store_true', help='Save without opening interactive window')
    args = parser.parse_args()
    if args.fps <= 0 or (args.no_show and not args.save):
        parser.error('FPS must be positive; --no-show requires --save.')
    folder = args.run_dir
    if folder is None:
        candidates = [p for p in Path('results').glob('*') if (p/'cfm'/'rollout.npz').is_file() and (p/'cbf_cfm'/'rollout.npz').is_file()]
        if not candidates:
            parser.error('No paired results found. Run safe_inference.py first or specify --run-dir.')
        folder = max(candidates, key=lambda p: (p/'comparison.json').stat().st_mtime if (p/'comparison.json').exists() else p.stat().st_mtime)
    if (folder/'rollout.npz').is_file():
        runs = [load_run(folder)]
        labels = ['CBF-corrected CFM' if folder.name == 'cbf_cfm' else 'Saved rollout']
    else:
        runs = [load_run(folder/'cfm'), load_run(folder/'cbf_cfm')]
        labels = ['Unmodified CFM', 'CBF-corrected CFM']
        a,b = runs
        if a['env'].config != b['env'].config or any(not np.array_equal(a[k], b[k]) for k in ('start','goal','obstacles','obstacle_mask')) or not np.array_equal(a['history'][0], b['history'][0]):
            raise ValueError('Paired rollouts do not share environment and initial waypoints.')
    print(f'Replaying {folder}')
    times = np.unique(np.concatenate([r['times'] for r in runs]))
    fig, axes = plt.subplots(1, len(runs)+1, figsize=(5* (len(runs)+1), 6))
    fig.subplots_adjust(left=.06, right=.97, bottom=.23, top=.85, wspace=.33)
    fig.suptitle('Generative trajectory evolution | red = unsafe segment', fontsize=14)
    all_points = np.concatenate([r['history'].reshape(-1,2) for r in runs])
    c = runs[0]['env'].config
    xlim = (min(c.x_min, all_points[:,0].min())-.1, max(c.x_max, all_points[:,0].max())+.1)
    ylim = (min(c.y_min, all_points[:,1].min())-.1, max(c.y_max, all_points[:,1].max())+.1)
    artists = []
    graph = axes[-1]
    for ax, run, label in zip(axes, runs, labels):
        plot_environment(run['env'], ax=ax)
        ax.set(xlim=xlim, ylim=ylim)
        ax.add_patch(Rectangle((c.x_min,c.y_min),c.x_max-c.x_min,c.y_max-c.y_min,fill=False,ec='black',lw=1))
        if 'expert_trajectory' in run:
            ax.plot(*run['expert_trajectory'].T, '--', color='#23835c', lw=1.3, alpha=.7)
        lines = LineCollection([], linewidths=1.4, zorder=3)
        ax.add_collection(lines)
        dots = ax.scatter([], [], s=12, color='#356ca6', zorder=4)
        curve, = graph.plot([], [], label=label)
        artists.append((ax,lines,dots,curve))
    graph.axhline(0, color='black', linestyle='--', lw=1)
    graph.set(xlim=(0,max(r["horizon"] for r in runs)), xlabel='Generative time', ylabel='Minimum waypoint barrier', title='Obstacle safety over flow time')
    values = np.concatenate([r['barriers'] for r in runs]); values=values[np.isfinite(values)]
    if len(values):
        low,high=min(0,values.min()),max(0,values.max()); pad=max(.01,(high-low)*.08)
        graph.set_ylim(low-pad,high+pad)
    else:
        graph.text(.5,.5,'No obstacles',transform=graph.transAxes,ha='center')
    graph.legend(fontsize=8); graph.grid(alpha=.25)
    cursor=graph.axvline(0,color='gray',alpha=.6)
    slider=Slider(fig.add_axes([.23,.075,.65,.035]),'Frame',0,max(1,len(times)-1),valinit=0,valstep=1)
    button=Button(fig.add_axes([.07,.065,.10,.055]),'Pause')
    state={'index':0,'playing':True,'saving':False,'sync':False}
    def draw(index):
        index=min(int(index),len(times)-1); t=times[index]
        for run,label,(ax,lines,dots,curve) in zip(runs,labels,artists):
            k=max(0,np.searchsorted(run['times'],t,side='right')-1)
            p=run['history'][k]; safe=run['safe_edges'][k]
            lines.set_segments(np.stack([p[:-1],p[1:]],axis=1))
            lines.set_color(np.where(safe,'#356ca6','#c43c3c'))
            dots.set_offsets(p[1:-1]); curve.set_data(run['times'][:k+1],run['barriers'][:k+1])
            suffix=f' | {run["status"]}' if k==len(run['times'])-1 else ''
            ax.set_title(f'{label} | t={run["times"][k]:.2f}\n{np.count_nonzero(~safe)} unsafe segments{suffix}',fontsize=10)
        cursor.set_xdata([t,t]); state['index']=index
        if not state['saving']:
            state['sync']=True; slider.set_val(index); state['sync']=False
        return []
    def tick(_):
        if state['playing']:
            draw((state['index']+1)%len(times))
        return []
    def scrub(value):
        if not state['sync']:
            state['playing']=False; button.label.set_text('Play'); draw(value); fig.canvas.draw_idle()
    def toggle(_):
        state['playing']=not state['playing']; button.label.set_text('Pause' if state['playing'] else 'Play')
    slider.on_changed(scrub); button.on_clicked(toggle)
    draw(0)
    if args.save:
        args.save.parent.mkdir(parents=True,exist_ok=True)
        suffix=args.save.suffix.lower()
        if suffix not in ('.gif','.mp4'): parser.error('--save must end in .gif or .mp4')
        writer=PillowWriter(fps=args.fps) if suffix=='.gif' else FFMpegWriter(fps=args.fps)
        state['saving']=True; slider.ax.set_visible(False); button.ax.set_visible(False)
        with writer.saving(fig,str(args.save),dpi=90):
            for i in range(len(times)):
                draw(i); writer.grab_frame()
        state['saving']=False; slider.ax.set_visible(True); button.ax.set_visible(True); draw(0)
        print(f'Saved {args.save}')
    if not args.no_show:
        animation=FuncAnimation(fig,tick,interval=1000/args.fps,cache_frame_data=False)
        plt.show()
    plt.close(fig)


if __name__=='__main__':
    main()
