"""
Example 1: SVOA on classic continuous benchmark functions (minimisation).

Run:  python examples/benchmark_functions.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from svoa import svoa  # noqa: E402


def sphere(x):
    return float(np.sum(x ** 2))


def rastrigin(x):
    return float(10 * x.size + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x)))


def rosenbrock(x):
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))


def ackley(x):
    d = x.size
    return float(-20 * np.exp(-0.2 * np.sqrt(np.sum(x ** 2) / d))
                 - np.exp(np.sum(np.cos(2 * np.pi * x)) / d) + 20 + np.e)


BENCHMARKS = {
    "Sphere":     (sphere,     -5.12, 5.12),
    "Rastrigin":  (rastrigin,  -5.12, 5.12),
    "Rosenbrock": (rosenbrock, -2.048, 2.048),
    "Ackley":     (ackley,     -32.768, 32.768),
}

if __name__ == "__main__":
    dim = 10
    print(f"SVOA on {dim}-D benchmarks, pop=30, iters=200, 5 seeds (lower is better)\n")
    print(f"{'Function':<12}{'mean':>14}{'std':>12}{'best':>14}")
    for name, (fn, lo, hi) in BENCHMARKS.items():
        vals = []
        for seed in range(5):
            res = svoa(fn, dim, lb=lo, ub=hi, pop_size=30, n_iter=200,
                       maximize=False, seed=seed)
            vals.append(res.best_f)
        vals = np.array(vals)
        print(f"{name:<12}{vals.mean():>14.4e}{vals.std():>12.2e}{vals.min():>14.4e}")
