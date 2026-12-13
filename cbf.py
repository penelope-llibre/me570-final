"""Milestone 7: obstacle-only CBF quadratic programs (paper Eqs. 9, 13, 18)."""
from dataclasses import dataclass
from itertools import combinations
import numpy as np


@dataclass(frozen=True)
class CBFResult:
    velocity: np.ndarray | None
    status: str
    min_residual: float | None
    correction_norm: float | None
    solver_called: bool
    solver_status: str

    @property
    def success(self):
        return self.velocity is not None


def barrier_terms(point, env):
    """Return h (M,) and gradient (M,2), in raw workspace units."""
    p = np.asarray(point, dtype=float)
    if p.shape != (2,) or not np.isfinite(p).all():
        raise ValueError('Expected finite point of shape (2,).')
    delta = p - np.array([o.center for o in env.obstacles]).reshape(-1, 2)
    radii = np.array([o.inflated_radius(env.config.safety_margin) for o in env.obstacles])
    return np.einsum('ij,ij->i', delta, delta) - radii**2, 2*delta


class CBFController:
    """Reusable QP for a fixed environment. No wall or segment constraints.

    cvxpy: parameterized OSQP problem; active_set: exact 2D projection by
    enumerating interior, single active line and two active line intersections.
    No automatic fallback on solver failure. Residuals checked independently.
    """
    def __init__(self, env, alpha=5., backend='cvxpy', tolerance=1e-7):
        if not np.isfinite(alpha) or alpha <= 0 or not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError('alpha and tolerance must be finite and positive.')
        if backend not in ('cvxpy', 'active_set'):
            raise ValueError('Unknown CBF backend.')
        self.env, self.alpha, self.backend, self.tolerance = env, float(alpha), backend, float(tolerance)
        self.m = len(env.obstacles)
        if backend == 'cvxpy' and self.m:
            try:
                import cvxpy as cp
            except ImportError as exc:
                raise ImportError('Install cvxpy and osqp, or explicitly use --backend active_set.') from exc
            if 'OSQP' not in cp.installed_solvers():
                raise RuntimeError('OSQP is not installed. Install it or use --backend active_set.')
            self.cp = cp
            self.u = cp.Variable(2)
            self.v = cp.Parameter(2)
            self.A = cp.Parameter((self.m, 2))
            self.b = cp.Parameter(self.m)
            self.problem = cp.Problem(cp.Minimize(.5*cp.sum_squares(self.u-self.v)),
                                      [self.A @ self.u + self.b >= 0])

    def solve(self, point, nominal):
        v = np.asarray(nominal, dtype=float)
        if v.shape != (2,) or not np.isfinite(v).all():
            raise ValueError('Expected finite nominal velocity of shape (2,).')
        h, A = barrier_terms(point, self.env)
        b = self.alpha*h
        if not np.isfinite(A).all() or not np.isfinite(b).all():
            return CBFResult(None, 'nonfinite_constraint', None, None, False, 'not_called')
        def result(u, status, called, solver_status):
            if u is None:
                return CBFResult(None, status, None, None, called, solver_status)
            if not np.isfinite(u).all():
                return CBFResult(None, 'nonfinite_solution', None, None, called, solver_status)
            residual = float(np.min(A@u+b)) if self.m else None
            if residual is not None and (not np.isfinite(residual) or residual < -self.tolerance):
                return CBFResult(None, 'residual_violation', residual if np.isfinite(residual) else None, None, called, solver_status)
            return CBFResult(u.copy(), status, residual, float(np.linalg.norm(u-v)), called, solver_status)
        # Exact feasible fast path: no solver call needed.
        if np.all(A@v+b >= 0):
            return result(v, 'unchanged', False, 'not_called')
        if self.backend == 'active_set':
            u = self._project(v, A, b)
            return result(u, 'corrected' if u is not None else 'no_feasible_candidate', True,
                          'optimal' if u is not None else 'no_feasible_candidate')
        self.A.value, self.b.value, self.v.value = A, b, v
        try:
            self.problem.solve(solver=self.cp.OSQP, warm_start=True, eps_abs=1e-9,
                               eps_rel=1e-9, max_iter=10000)
        except self.cp.error.SolverError:
            return result(None, 'solver_error', True, 'solver_error')
        status = self.problem.status
        if status not in (self.cp.OPTIMAL, self.cp.OPTIMAL_INACCURATE) or self.u.value is None:
            return result(None, 'solver_failure', True, str(status))
        return result(np.asarray(self.u.value), 'corrected', True, str(status))

    def _project(self, v, A, b):
        # A nonempty polyhedron in 2D has its closest point either on one
        # supporting line or at the intersection of two independent lines.
        # Normalize rows to make near-zero and near-parallel cases explicit.
        candidates = []
        for i, a in enumerate(A):
            norm = np.linalg.norm(a)
            if norm == 0:
                if b[i] < 0:
                    return None
                continue
            n = a/norm
            candidates.append(v - (n@v+b[i]/norm)*n)
        for i, j in combinations(range(len(A)), 2):
            matrix = A[[i,j]]
            norms = np.linalg.norm(matrix, axis=1)
            if np.any(norms == 0):
                continue
            try:
                u = np.linalg.solve(matrix/norms[:,None], -b[[i,j]]/norms)
            except np.linalg.LinAlgError:
                continue
            candidates.append(u)
        valid = [u for u in candidates if np.isfinite(u).all() and np.all(A@u+b >= -self.tolerance)]
        return min(valid, key=lambda u: np.linalg.norm(u-v)) if valid else None


def correct_velocity(point, nominal, env, alpha=5., backend='cvxpy', tolerance=1e-7):
    """Convenience wrapper for a single waypoint. Reuse controller for rollouts."""
    return CBFController(env, alpha, backend, tolerance).solve(point, nominal)


def main():
    """Standalone Milestone 7 demonstration; no network/checkpoint needed."""
    import argparse
    from environment import Environment, Obstacle
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--alpha',type=float,default=5.)
    parser.add_argument('--backend',choices=['cvxpy','active_set'],default='cvxpy')
    args = parser.parse_args()
    env = Environment([Obstacle(5,5,.8)])
    try:
        ctl = CBFController(env,args.alpha,args.backend)
    except (ImportError,RuntimeError,ValueError) as e:
        parser.error(str(e))
    cases = [('outward',[6,5],[1,2]),('tangential',[6,5],[0,2]),
             ('inward on boundary',[6,5],[-3,2]),('inward at distance',[7,5],[-10,2])]
    print(f'Backend: {args.backend} | alpha: {args.alpha:g}')
    for name,p,v in cases:
        r=ctl.solve(p,v)
        print(f'{name}: nominal={v} corrected={r.velocity} status={r.status} residual={r.min_residual}')
        if not r.success: raise SystemExit(1)


if __name__=='__main__': main()
