"""Milestone 5: train a conditional vector field using dynamic CFM pairs."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from dataset import ExpertDataset
from flow_matching import make_flow_batch
from model import FlowMatchingModel


def tensors(batch, device):
    return (torch.as_tensor(batch.inputs, dtype=torch.float32, device=device),
            torch.as_tensor(batch.targets, dtype=torch.float32, device=device))


def batch_indices(indices, size):
    for i in range(0, len(indices), size):
        yield indices[i:i+size]


def fixed_pairs(dataset, seed, batch_size, device='cpu', *, horizon=1.0):
    rng = np.random.default_rng(seed)
    return [tensors(make_flow_batch(dataset, idx, rng, horizon=horizon), device)
            for idx in batch_indices(np.arange(len(dataset)), batch_size)]


def run_epoch(model, pairs, optimizer=None):
    """Return elementwise MSE in raw workspace units; weight by target count."""
    model.train(optimizer is not None)
    sse, count = 0., 0
    with torch.set_grad_enabled(optimizer is not None):
        for x, y in pairs:
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            prediction = model(x)
            loss = (prediction-y).square().mean()
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training or validation loss.')
            if optimizer is not None:
                # Scalar normalization does not change the MSE minimizer.
                (loss/model.scale.square()).backward()
                optimizer.step()
            sse += float(loss.detach()) * y.numel()
            count += y.numel()
    if not count:
        raise ValueError('No training or validation pairs.')
    return sse/count


def overfit_check(config, pairs, *, device='cpu', steps=300, lr=.001, width=256, layers=3, horizon=1.0):
    """Independent model, trained repeatedly on the same tiny fixed batch."""
    model = FlowMatchingModel(config, width, layers, horizon=horizon).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    initial = run_epoch(model, pairs)
    for _ in range(steps):
        run_epoch(model, pairs, optimizer)
    final = run_epoch(model, pairs)
    ratio = final / max(initial, 1e-30)
    return {'initial_mse': initial, 'final_mse': final, 'ratio': ratio,
            'steps': steps, 'passed': ratio < .1}


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def save_checkpoint(path, model, optimizer, epoch, best, history, settings):
    tmp = path.with_suffix('.tmp')
    torch.save({'schema_version': 1, 'model_spec': model.specification(),
                'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch, 'best_val_mse': best, 'history': history,
                'training_settings': settings}, tmp)
    tmp.replace(path)


def plot_history(history, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5), layout='constrained')
    epochs = [r['epoch'] for r in history]
    ax.plot(epochs, [r['train_mse'] for r in history], label='Training (fresh pairs)')
    ax.plot(epochs, [r['val_mse'] for r in history], label='Validation (fixed pairs)')
    best = min(history, key=lambda r: r['val_mse'])
    ax.scatter(best['epoch'], best['val_mse'], marker='o', label=f"Best epoch {best['epoch']}")
    ax.set(xlabel='Epoch', ylabel='MSE (workspace units²)', title='Conditional flow matching training')
    ax.grid(alpha=.25)
    ax.legend()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def train(args):
    horizon = getattr(args, "horizon", 1.0)
    if not math.isfinite(horizon) or horizon <= 0:
        raise ValueError("horizon must be finite and positive.")
    if min(args.epochs, args.batch_size, args.hidden_width, args.hidden_layers, args.threads) < 1 or not math.isfinite(args.lr) or args.lr <= 0 or args.seed < 0 or args.overfit_steps < 1:
        raise ValueError('Positive training parameters and nonnegative seed required.')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available. Use --device cpu.')
    if args.device == 'cuda':
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    data_dir = Path(args.data_dir)
    train_ds = ExpertDataset.load(data_dir, 'train')
    val_ds = ExpertDataset.load(data_dir, 'val')
    if not len(train_ds) or not len(val_ds):
        raise ValueError('Training and validation splits must be nonempty.')
    if train_ds.config != val_ds.config or set(train_ds.arrays['environment_id']) & set(val_ds.arrays['environment_id']):
        raise ValueError('Incompatible or overlapping training and validation splits.')
    seeds = np.random.SeedSequence(args.seed).spawn(3)
    rng = np.random.default_rng(seeds[0])
    val_seed = int(seeds[1].generate_state(1)[0])
    tiny_seed = int(seeds[2].generate_state(1)[0])
    out = Path(args.output) if args.output else Path('checkpoints') / f'cfm_seed{args.seed}' if horizon == 1 else Path('checkpoints') / f'cfm_seed{args.seed}_T{horizon:g}'
    out.mkdir(parents=True, exist_ok=False)
    settings = vars(args).copy()
    settings["horizon"] = horizon
    settings.update({'output': str(out), 'train_count': len(train_ds), 'val_count': len(val_ds),
                     'validation_pair_seed': val_seed, 'tiny_pair_seed': tiny_seed,
                     'torch_version': str(torch.__version__), 'numpy_version': np.__version__,
                     'dataset_sha256': {name: file_sha256(data_dir/name) for name in ('manifest.json','train.npz','val.npz')}})
    (out/'training_config.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
    model = FlowMatchingModel(train_ds.config, args.hidden_width, args.hidden_layers, horizon=horizon).to(args.device)
    print(f'Train: {len(train_ds)} | Validation: {len(val_ds)} | Test: not loaded', flush=True)
    print(f'Model: {model.input_dim} -> {args.hidden_width} x {args.hidden_layers} -> {model.output_dim} | Parameters: {sum(p.numel() for p in model.parameters()):,}', flush=True)
    if not args.skip_overfit:
        tiny = [tensors(make_flow_batch(train_ds, np.arange(min(16,len(train_ds))), np.random.default_rng(tiny_seed), horizon=horizon), args.device)]
        # Preserve initialization and RNG of the actual training run.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if args.device=='cuda' else []):
            check = overfit_check(train_ds.config, tiny, device=args.device, steps=args.overfit_steps,
                                  lr=args.lr, width=args.hidden_width, layers=args.hidden_layers, horizon=horizon)
        (out/'overfit_check.json').write_text(json.dumps(check, indent=2), encoding='utf-8')
        print(f"Tiny-batch overfit: {check['initial_mse']:.6f} -> {check['final_mse']:.6f} | {'PASS' if check['passed'] else 'FAIL'}", flush=True)
        if not check['passed']:
            raise RuntimeError('Tiny-batch overfit failed; inspect overfit_check.json before full training.')
    val_pairs = fixed_pairs(val_ds, val_seed, args.batch_size, args.device, horizon=horizon)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    history = []
    best = float('inf')
    initial = run_epoch(model, val_pairs)
    print(f'Untrained validation MSE: {initial:.6f}', flush=True)
    (out/'initial_validation.json').write_text(json.dumps({'val_mse': initial}), encoding='utf-8')
    start = time.perf_counter()
    with (out/'history.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['epoch','train_mse','val_mse','elapsed_seconds'])
        writer.writeheader()
        for epoch in range(1, args.epochs+1):
            ids = rng.permutation(len(train_ds))
            pairs = (tensors(make_flow_batch(train_ds, idx, rng, horizon=horizon), args.device)
                     for idx in batch_indices(ids, args.batch_size))
            tr = run_epoch(model, pairs, optimizer)
            va = run_epoch(model, val_pairs)
            row = {'epoch': epoch, 'train_mse': tr, 'val_mse': va, 'elapsed_seconds': time.perf_counter()-start}
            history.append(row)
            writer.writerow(row)
            f.flush()
            improved = va < best
            if improved:
                best = va
                save_checkpoint(out/'best.pt', model, optimizer, epoch, best, history, settings)
            save_checkpoint(out/'last.pt', model, optimizer, epoch, best, history, settings)
            print(f'Epoch {epoch:03d}/{args.epochs} | train MSE {tr:.6f} | val MSE {va:.6f}' + (' | best' if improved else ''), flush=True)
    plot_history(history, out/'loss.png')
    summary = {'initial_val_mse': initial, 'best_val_mse': best,
               'best_epoch': min(history, key=lambda r:r['val_mse'])['epoch'],
               'final_val_mse': history[-1]['val_mse'], 'training_seconds': time.perf_counter()-start}
    (out/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'Best validation MSE: {best:.6f} | Saved to {out}', flush=True)
    return summary


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', default='data/expert_10000_seed99')
    p.add_argument('--output', help='New run directory (existing directories are not overwritten).')
    p.add_argument('--horizon', type=float, default=1.0, help='Terminal generative time (use 2 for the new model).')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--lr', type=float, default=.001)
    p.add_argument('--hidden-width', type=int, default=256)
    p.add_argument('--hidden-layers', type=int, default=3)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    p.add_argument('--overfit-steps', type=int, default=300)
    p.add_argument('--skip-overfit', action='store_true')
    return p


if __name__ == '__main__':
    train(parser().parse_args())
