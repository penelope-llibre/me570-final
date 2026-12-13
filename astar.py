"""Eight-connected A* with continuous collision checks and exact endpoints."""
from dataclasses import dataclass
import heapq
from itertools import count
import math
from time import perf_counter

import numpy as np

from environment import Environment


Node = tuple[int, int]  # (row, column) = (y index, x index)
DIRECTIONS = ((0, 1), (1, 0), (0, -1), (-1, 0),
              (1, 1), (1, -1), (-1, -1), (-1, 1))


@dataclass
class AStarResult:
    path: np.ndarray | None
    status: str
    expanded_nodes: int
    planning_time: float

    @property
    def success(self):
        return self.status == 'success'

    @property
    def path_length(self):
        if self.path is None:
            return None
        return float(np.linalg.norm(np.diff(self.path, axis=0), axis=1).sum())


class OccupancyGrid:
    """Sample the free space at grid nodes, then validate all grid edges.

    occupied[row, col] is True for a node inside an inflated circle.
    Grid spacing is at most resolution, including for non-divisible bounds.
    """

    def __init__(self, env: Environment, resolution=None):
        self.env = env
        c = env.config
        self.resolution = float(c.grid_resolution if resolution is None else resolution)
        if not math.isfinite(self.resolution) or self.resolution <= 0:
            raise ValueError('Grid resolution must be positive and finite.')
        nx = math.ceil((c.x_max - c.x_min) / self.resolution)
        ny = math.ceil((c.y_max - c.y_min) / self.resolution)
        self.x = np.linspace(c.x_min, c.x_max, nx + 1)
        self.y = np.linspace(c.y_min, c.y_max, ny + 1)
        xx, yy = np.meshgrid(self.x, self.y)
        self.positions = np.stack((xx, yy), axis=-1)
        self.occupied = np.zeros(xx.shape, dtype=bool)
        for obstacle in env.obstacles:
            delta = self.positions - obstacle.center
            h = np.sum(delta * delta, axis=-1) - obstacle.inflated_radius(c.safety_margin)**2
            self.occupied |= h < 0
            # Match the shared collision checker at numerically delicate boundaries.
            for row, col in np.argwhere(np.abs(h) <= 1e-12):
                self.occupied[row, col] = not env.is_point_safe(self.positions[row, col])
        self._edges = self._build_edges()

    def point(self, node: Node):
        return self.positions[node]

    def _build_edges(self):
        """Vectorized exact closest-point tests for all neighboring segments."""
        height, width = self.occupied.shape
        masks = {}
        for dr, dc in DIRECTIONS:
            r0, r1 = max(0, -dr), min(height, height-dr)
            c0, c1 = max(0, -dc), min(width, width-dc)
            src = (slice(r0, r1), slice(c0, c1))
            dst = (slice(r0+dr, r1+dr), slice(c0+dc, c1+dc))
            valid = ~self.occupied[src] & ~self.occupied[dst]
            if dr and dc:
                # No diagonal move between blocked orthogonal neighbors.
                valid &= ~self.occupied[slice(r0+dr, r1+dr), slice(c0, c1)]
                valid &= ~self.occupied[slice(r0, r1), slice(c0+dc, c1+dc)]
            a, b = self.positions[src], self.positions[dst]
            v = b - a
            length_sq = np.sum(v*v, axis=-1)
            near = np.zeros(valid.shape, dtype=bool)
            clear = np.ones(valid.shape, dtype=bool)
            for obstacle in self.env.obstacles:
                t = np.clip(np.sum((obstacle.center-a)*v, axis=-1)/length_sq, 0, 1)
                delta = a + t[..., None]*v - obstacle.center
                h = np.sum(delta*delta, axis=-1) - obstacle.inflated_radius(self.env.config.safety_margin)**2
                clear &= h >= 0
                near |= np.abs(h) <= 1e-12
            # Resolve roundoff near tangency using the same scalar check as final validation.
            for i, j in np.argwhere(near & valid):
                clear[i, j] = self.env.is_segment_safe(a[i, j], b[i, j])
            mask = np.zeros_like(self.occupied)
            mask[src] = valid & clear
            masks[(dr, dc)] = mask
        return masks

    def neighbors(self, node: Node):
        """Yield legal neighbors and Euclidean edge costs."""
        row, col = node
        for dr, dc in DIRECTIONS:
            if self._edges[(dr, dc)][node]:
                nxt = (row+dr, col+dc)
                cost = math.hypot(self.x[nxt[1]]-self.x[col], self.y[nxt[0]]-self.y[row])
                yield nxt, cost

    @staticmethod
    def _bracket(axis, value):
        # Use the corners of the enclosing cell; exactly on a grid line,
        # include the cells on both sides (where present).
        i = int(np.searchsorted(axis, value, side='left'))
        if i < len(axis) and axis[i] == value:
            return range(max(0, i-1), min(len(axis), i+2))
        return range(max(0, i-1), min(len(axis), i+1))

    def endpoint_connections(self, point):
        """Local connections from an exact continuous endpoint to free nodes."""
        # An endpoint already on a grid node needs no virtual diagonal edges.
        ix = int(np.searchsorted(self.x, point[0]))
        iy = int(np.searchsorted(self.y, point[1]))
        if ix < len(self.x) and iy < len(self.y) and self.x[ix] == point[0] and self.y[iy] == point[1]:
            return {} if self.occupied[iy, ix] else {(iy, ix): 0.0}
        links = {}
        for row in self._bracket(self.y, point[1]):
            for col in self._bracket(self.x, point[0]):
                node = (row, col)
                p = self.point(node)
                if not self.occupied[node] and self.env.is_segment_safe(point, p):
                    links[node] = math.hypot(*(p-point))
        return links


def plan_astar(env: Environment, resolution=None) -> AStarResult:
    """Search the grid plus virtual exact start/goal nodes.

    Returns a validated polyline on success, or path=None and a failure status.
    Runtime includes grid construction, search, reconstruction and validation.
    """
    started = perf_counter()
    expanded = 0

    def result(status, path=None):
        return AStarResult(path, status, expanded, perf_counter()-started)

    if env.start is None or env.goal is None:
        raise ValueError('Environment must define both start and goal.')
    start, goal = env.start, env.goal
    if not env.is_point_safe(start) or not env.is_point_safe(goal):
        return result('invalid_endpoint')
    if np.array_equal(start, goal):
        return result('success', start[None, :].copy())

    grid = OccupancyGrid(env, resolution)
    start_links = grid.endpoint_connections(start)
    goal_links = grid.endpoint_connections(goal)
    if not start_links or not goal_links:
        return result('no_endpoint_connection')

    # All reachable start connections are seeded as edges from a virtual start.
    # The virtual goal is queued with its actual edge cost, not merely the first
    # grid node near the goal. This preserves A* optimality on this graph.
    GOAL = (-1, -1)
    frontier = []
    tie = count()
    g_score = {}
    parent = {}

    def heuristic(node):
        if node == GOAL:
            return 0.0
        p = grid.point(node)
        return math.hypot(*(p-goal))

    def push(node, g, previous):
        if g < g_score.get(node, math.inf):
            g_score[node] = g
            parent[node] = previous
            heapq.heappush(frontier, (g+heuristic(node), next(tie), g, node))

    for node, cost in start_links.items():
        push(node, cost, None)

    while frontier:
        _, _, g, current = heapq.heappop(frontier)
        if g != g_score[current]:
            continue  # stale priority-queue entry
        if current == GOAL:
            reverse_path = [goal]
            node = parent[GOAL]
            while node is not None:
                reverse_path.append(grid.point(node))
                node = parent[node]
            reverse_path.append(start)
            path = np.asarray(reverse_path[::-1], dtype=float)
            # Remove duplicate consecutive points (e.g. an on-grid endpoint).
            keep = np.r_[True, np.any(np.diff(path, axis=0) != 0, axis=1)]
            path = path[keep]
            if not env.is_path_safe(path):
                return result('validation_failed')
            return result('success', path)
        expanded += 1
        if current in goal_links:
            push(GOAL, g+goal_links[current], current)
        for nxt, cost in grid.neighbors(current):
            push(nxt, g+cost, current)

    return result('no_path')
