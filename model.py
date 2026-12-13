"""Conditional vector field (paper Eq. 5). Public inputs/outputs use workspace units."""
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from torch import nn
from config import Config


class FlowMatchingModel(nn.Module):
    def __init__(self, config: Config, hidden_width=256, hidden_layers=3, *, horizon=1.0):
        super().__init__()
        if config.num_waypoints < 3 or config.max_obstacles < 0 or hidden_width < 1 or hidden_layers < 1:
            raise ValueError('Invalid model dimensions.')
        if not np.isfinite(horizon) or horizon <= 0:
            raise ValueError("horizon must be finite and positive.")
        self.horizon = float(horizon)
        self.config = config
        self.hidden_width, self.hidden_layers = hidden_width, hidden_layers
        self.output_dim = 2 * (config.num_waypoints - 2)
        self.input_dim = self.output_dim + 1 + 4 + 4 * config.max_obstacles
        spans = [config.x_max-config.x_min, config.y_max-config.y_min]
        if not np.isfinite(spans).all() or min(spans) <= 0:
            raise ValueError('Invalid workspace bounds.')
        self.register_buffer('origin', torch.tensor([config.x_min, config.y_min], dtype=torch.float32))
        self.register_buffer('scale', torch.tensor(max(spans), dtype=torch.float32))
        layers = []
        dim = self.input_dim
        for _ in range(hidden_layers):
            layers.extend([nn.Linear(dim, hidden_width), nn.SiLU()])
            dim = hidden_width
        layers.append(nn.Linear(dim, self.output_dim))
        self.net = nn.Sequential(*layers)

    def normalize_inputs(self, x):
        if x.shape[-1] != self.input_dim:
            raise ValueError(f'Expected {self.input_dim} input features.')
        d, m = self.output_dim, self.config.max_obstacles
        p = x[..., :d].reshape(*x.shape[:-1], -1, 2)
        p = ((p-self.origin)/self.scale).flatten(-2)
        t = x[..., d:d+1] / self.horizon
        ends = x[..., d+1:d+5].reshape(*x.shape[:-1], 2, 2)
        ends = ((ends-self.origin)/self.scale).flatten(-2)
        obs = x[..., d+5:d+5+3*m].reshape(*x.shape[:-1], m, 3)
        mask = x[..., d+5+3*m:]
        centers = (obs[..., :2]-self.origin)/self.scale
        radii = obs[..., 2:3]/self.scale
        obs = (torch.cat([centers, radii], dim=-1)*mask.unsqueeze(-1)).flatten(-2)
        return torch.cat([p, t, ends, obs, mask], dim=-1)

    def forward(self, x):
        """Predict intermediate velocities in raw workspace units."""
        return self.net(self.normalize_inputs(x)) * self.scale

    @torch.no_grad()
    def predict_velocity(self, trajectory, t, condition):
        """Inference helper returning (N,2) raw velocities, endpoints exactly zero."""
        p = np.asarray(trajectory, dtype=np.float64)
        c = np.asarray(condition, dtype=np.float64)
        if p.shape != (self.config.num_waypoints, 2) or c.shape != (4+4*self.config.max_obstacles,):
            raise ValueError('Invalid trajectory or condition shape.')
        if not np.isfinite(p).all() or not np.isfinite(c).all() or not 0 <= t <= self.horizon:
            raise ValueError('Invalid trajectory, condition or time.')
        x = np.concatenate([p[1:-1].ravel(), [t], c])
        x = torch.as_tensor(x, dtype=self.origin.dtype, device=self.origin.device)
        v = self(x).cpu().numpy().astype(np.float64).reshape(-1, 2)
        result = np.zeros_like(p)
        result[1:-1] = v
        return result

    def specification(self):
        return {'config': asdict(self.config), 'horizon': self.horizon, 'hidden_width': self.hidden_width,
                'hidden_layers': self.hidden_layers, 'activation': 'silu',
                'normalization': 'workspace_max_span_v1'}


def load_model(path: str | Path, device='cpu'):
    """Load a Milestone 5 checkpoint for inference, without a training dataset."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get('schema_version') != 1:
        raise ValueError('Unsupported checkpoint schema.')
    spec = checkpoint['model_spec']
    if spec['activation'] != 'silu' or spec['normalization'] != 'workspace_max_span_v1':
        raise ValueError('Unsupported architecture or normalization.')
    model = FlowMatchingModel(Config(**spec['config']), spec['hidden_width'], spec['hidden_layers'], horizon=spec.get('horizon', 1.0)).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model.eval()
