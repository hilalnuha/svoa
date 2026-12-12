"""
Street Vendor Optimization Algorithm (SVOA)
===========================================

A human-behavior-based metaheuristic inspired by the location selection
behavior of Indonesian street vendors (pedagang kaki lima).

Each candidate solution is a "vendor".  In every iteration a vendor is

* attracted toward the crowded, profitable spot (the global best solution),
* repelled from the spot that is over-saturated with competitors (the
  population mean), and
* occasionally relocated by a Gaussian jump whose radius shrinks over the
  iterations and whose strength is larger for low-quality vendors.

Movement rule (Eq. 7-10 of the paper)::

    x_i(t+1) = Proj( x_i(t) + A_i(t) - C_i(t) + E_i(t) )
    A_i(t)   = lambda1 * r1 * (x_best(t)  - x_i(t))
    C_i(t)   = lambda2 * r2 * (x_crowd(t) - x_i(t))
    E_i(t)   = lambda3 * (1 - q_i) * z * R_t * scale

where r1, r2 ~ U(0,1)^D, z ~ N(0,I), q_i is the normalised quality rank of
vendor i (1 = best, 0 = worst), R_t is the relocation radius that decays
linearly from ``r0`` to ``r_end``, and ``Proj`` maps a candidate back onto the
feasible set.

Reference
---------
I. L. Althoriq, A. S. D. Kurniasari, S. D. Ristianto, H. H. Nuha, S. Sutiyo,
and F. Dawani, "Street Vendor Optimization Algorithm (SVOA) for Weighted Sum
Rate Maximization in Multi-Carrier NOMA Systems," in Proc. 2026 IEEE Int. Conf.
Communication, Networks and Satellite (COMNETSAT), 2026.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np

__all__ = ["SVOAResult", "svoa", "clip_projection", "simplex_projection"]


# ----------------------------------------------------------------------------
# Projections
# ----------------------------------------------------------------------------
def clip_projection(lb: np.ndarray, ub: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """Box constraint lb <= x <= ub (element-wise clipping)."""
    lb = np.asarray(lb, dtype=float)
    ub = np.asarray(ub, dtype=float)

    def _proj(x: np.ndarray) -> np.ndarray:
        return np.clip(x, lb, ub)

    return _proj


def simplex_projection(budget: float) -> Callable[[np.ndarray], np.ndarray]:
    """Projection onto {x : x >= 0, sum(x) <= budget}.

    This is the feasible set of the NOMA power allocation problem,
    sum_l p_l <= P_max, p_l >= 0.  If the non-negative part of ``x`` already
    satisfies the budget it is returned unchanged; otherwise ``x`` is projected
    onto the simplex ``sum(x) = budget`` with the sort-based algorithm of
    Duchi et al. (2008).
    """

    def _proj(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        y = np.maximum(x, 0.0)
        if y.sum() <= budget:
            return y
        u = np.sort(x)[::-1]
        css = np.cumsum(u)
        k = np.arange(1, x.size + 1)
        cond = u - (css - budget) / k > 0
        rho = k[cond][-1]
        theta = (css[rho - 1] - budget) / rho
        return np.maximum(x - theta, 0.0)

    return _proj


# ----------------------------------------------------------------------------
# Result container
# ----------------------------------------------------------------------------
@dataclass
class SVOAResult:
    best_x: np.ndarray
    best_f: float
    history: list = field(default_factory=list)   # best objective per iteration
    n_evals: int = 0
    population: Optional[np.ndarray] = None
    fitness: Optional[np.ndarray] = None

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (f"SVOAResult(best_f={self.best_f:.6g}, n_evals={self.n_evals}, "
                f"iters={len(self.history)})")


# ----------------------------------------------------------------------------
# Core algorithm
# ----------------------------------------------------------------------------
def svoa(
    objective: Callable[[np.ndarray], float],
    dim: int,
    *,
    lb: Sequence[float] | float = 0.0,
    ub: Sequence[float] | float = 1.0,
    projection: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    pop_size: int = 20,
    n_iter: int = 25,
    maximize: bool = True,
    lambda1: float = 1.2,
    lambda2: float = 0.2,
    lambda3: float = 0.3,
    r0: float = 0.3,
    r_end: float = 0.01,
    init: Optional[np.ndarray] = None,
    seed: Optional[int] = None,
    verbose: bool = False,
) -> SVOAResult:
    """Run the Street Vendor Optimization Algorithm.

    Parameters
    ----------
    objective : callable
        Function ``f(x) -> float`` to be maximised (default) or minimised.
    dim : int
        Number of decision variables.
    lb, ub : float or array-like
        Lower / upper bounds used for initialisation and, when ``projection``
        is None, for box clipping.
    projection : callable, optional
        Maps an arbitrary vector onto the feasible set.  Use
        :func:`simplex_projection` for a total-budget constraint.
    pop_size : int
        Number of vendors (candidate solutions).
    n_iter : int
        Number of iterations.
    maximize : bool
        ``True`` for maximisation (e.g. WSR), ``False`` for minimisation.
    lambda1, lambda2, lambda3 : float
        Attraction, crowd-avoidance and relocation rates.
    r0, r_end : float
        Initial and final relocation radius (relative to the search range).
    init : ndarray, optional
        Optional initial population of shape ``(pop_size, dim)``.
    seed : int, optional
        Seed for the random generator.
    verbose : bool
        Print the best objective every iteration.

    Returns
    -------
    SVOAResult
    """
    rng = np.random.default_rng(seed)
    lb_arr = np.broadcast_to(np.asarray(lb, dtype=float), (dim,)).copy()
    ub_arr = np.broadcast_to(np.asarray(ub, dtype=float), (dim,)).copy()
    span = ub_arr - lb_arr
    proj = projection if projection is not None else clip_projection(lb_arr, ub_arr)
    sign = 1.0 if maximize else -1.0

    # --- initialise vendors ---------------------------------------------------
    if init is not None:
        X = np.array(init, dtype=float)
        assert X.shape == (pop_size, dim), "init must be (pop_size, dim)"
    else:
        X = lb_arr + rng.random((pop_size, dim)) * span
    X = np.array([proj(x) for x in X])
    F = np.array([sign * objective(x) for x in X])   # internal: always maximise
    n_evals = pop_size

    best_idx = int(np.argmax(F))
    best_x, best_f = X[best_idx].copy(), F[best_idx]
    history = [sign * best_f]

    for t in range(n_iter):
        # relocation radius, linear decay
        R_t = r0 + (r_end - r0) * t / max(n_iter - 1, 1)

        # quality rank in [0,1]: 1 = best vendor, 0 = worst
        order = np.argsort(F)                       # ascending
        q = np.empty(pop_size)
        q[order] = np.linspace(0.0, 1.0, pop_size)

        x_crowd = X.mean(axis=0)

        for i in range(pop_size):
            r1 = rng.random(dim)
            r2 = rng.random(dim)
            z = rng.standard_normal(dim)
            A = lambda1 * r1 * (best_x - X[i])           # attraction to the crowd
            C = lambda2 * r2 * (x_crowd - X[i])          # avoid saturated spot
            E = lambda3 * (1.0 - q[i]) * z * R_t * span  # occasional relocation
            x_new = proj(X[i] + A - C + E)
            f_new = sign * objective(x_new)
            n_evals += 1
            # greedy acceptance keeps the population from degrading
            if f_new >= F[i]:
                X[i], F[i] = x_new, f_new
                if f_new > best_f:
                    best_x, best_f = x_new.copy(), f_new

        history.append(sign * best_f)
        if verbose:
            print(f"iter {t + 1:3d}/{n_iter}  best = {sign * best_f:.6g}  R_t = {R_t:.4f}")

    return SVOAResult(best_x=best_x, best_f=sign * best_f, history=history,
                      n_evals=n_evals, population=X, fitness=sign * F)
