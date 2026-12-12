"""
Example 2: Weighted sum rate (WSR) maximisation in downlink multi-carrier NOMA.

This reproduces the experiment of the paper in a self-contained way:
K users, L subcarriers, at most 2 users multiplexed per subcarrier, and the
decision variable is the per-subcarrier power vector p (length L) subject to
sum(p) <= P_max, p >= 0.  SVOA is compared with a projected-gradient solver
(Grad-JSPA style), PSO and GA that all search over the same vector p.

Run:  python examples/noma_wsr.py            # table + figures in ./results
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from svoa import simplex_projection, svoa  # noqa: E402

# ----------------------------------------------------------------------------
# System model
# ----------------------------------------------------------------------------
class NomaSystem:
    """Downlink MC-NOMA with 2-user superposition per subcarrier."""

    def __init__(self, K=5, L=10, bandwidth=5e6, cell_radius=1000.0,
                 min_dist=35.0, noise_psd_dbm_hz=-174.0, alpha=0.3, seed=0):
        rng = np.random.default_rng(seed)
        self.K, self.L = K, L
        self.B = bandwidth / L                       # per-subcarrier bandwidth
        self.alpha = alpha                           # power share of the strong user
        d = rng.uniform(min_dist, cell_radius, K)    # user distances (m)
        path_loss_db = 128.1 + 37.6 * np.log10(d / 1000.0)
        fading = rng.exponential(1.0, (K, L))        # Rayleigh power gains
        g = 10 ** (-path_loss_db[:, None] / 10) * fading
        noise = 10 ** ((noise_psd_dbm_hz - 30) / 10) * self.B
        self.gamma = g / noise                       # normalised channel gain
        self.w = rng.uniform(0.5, 1.5, K)            # user weights
        self.w /= self.w.mean()

    def wsr(self, p):
        """WSR in bit/s for per-subcarrier power vector p (length L)."""
        p = np.maximum(np.asarray(p, dtype=float), 0.0)
        rates = np.zeros(self.K)
        for l in range(self.L):
            if p[l] <= 0:
                continue
            score = self.w * self.gamma[:, l]
            s, wk = np.argsort(score)[-2:][::-1]     # strong, weak user by weighted gain
            if self.gamma[s, l] < self.gamma[wk, l]:  # SIC order needs gamma_s >= gamma_w
                s, wk = wk, s
            ps, pw = self.alpha * p[l], (1 - self.alpha) * p[l]
            rates[s] += self.B * np.log2(1 + ps * self.gamma[s, l])
            rates[wk] += self.B * np.log2(1 + pw * self.gamma[wk, l] / (ps * self.gamma[wk, l] + 1))
        return float(np.dot(self.w, rates))


# ----------------------------------------------------------------------------
# Baselines (all operate on the same vector p and the same projection)
# ----------------------------------------------------------------------------
def grad_jspa(f, L, p_max, n_iter=100, step=None, seed=0):
    """Projected gradient ascent with a numerical gradient (Grad-JSPA style)."""
    proj = simplex_projection(p_max)
    p = np.full(L, p_max / L)
    f0 = f(p)
    step = step or p_max / 20.0
    hist = [f0]
    for _ in range(n_iter):
        grad = np.zeros(L)
        eps = 1e-4 * p_max
        for l in range(L):
            e = np.zeros(L); e[l] = eps
            grad[l] = (f(proj(p + e)) - f0) / eps
        grad /= (np.linalg.norm(grad) + 1e-12)
        p_new = proj(p + step * grad)
        f_new = f(p_new)
        if f_new > f0:
            p, f0 = p_new, f_new
        else:
            step *= 0.5
        hist.append(f0)
    return p, f0, hist


def pso(f, L, p_max, pop=20, n_iter=25, w=0.7, c1=1.5, c2=1.5, seed=0):
    rng = np.random.default_rng(seed)
    proj = simplex_projection(p_max)
    X = np.array([proj(x) for x in rng.random((pop, L)) * p_max])
    V = np.zeros((pop, L))
    F = np.array([f(x) for x in X])
    P, PF = X.copy(), F.copy()
    g = int(np.argmax(F)); gx, gf = X[g].copy(), F[g]
    hist = [gf]
    for _ in range(n_iter):
        for i in range(pop):
            V[i] = w * V[i] + c1 * rng.random(L) * (P[i] - X[i]) + c2 * rng.random(L) * (gx - X[i])
            X[i] = proj(X[i] + V[i])
            F[i] = f(X[i])
            if F[i] > PF[i]:
                P[i], PF[i] = X[i].copy(), F[i]
                if F[i] > gf:
                    gx, gf = X[i].copy(), F[i]
        hist.append(gf)
    return gx, gf, hist


def ga(f, L, p_max, pop=20, n_iter=25, pc=0.9, pm=0.1, seed=0):
    rng = np.random.default_rng(seed)
    proj = simplex_projection(p_max)
    X = np.array([proj(x) for x in rng.random((pop, L)) * p_max])
    F = np.array([f(x) for x in X])
    hist = [F.max()]
    for _ in range(n_iter):
        # tournament selection
        idx = rng.integers(0, pop, (pop, 2))
        parents = X[np.where(F[idx[:, 0]] >= F[idx[:, 1]], idx[:, 0], idx[:, 1])]
        children = parents.copy()
        for i in range(0, pop - 1, 2):
            if rng.random() < pc:
                a = rng.random(L)
                children[i] = a * parents[i] + (1 - a) * parents[i + 1]
                children[i + 1] = a * parents[i + 1] + (1 - a) * parents[i]
        mask = rng.random((pop, L)) < pm
        children += mask * rng.normal(0, 0.1 * p_max, (pop, L))
        children = np.array([proj(c) for c in children])
        CF = np.array([f(c) for c in children])
        # elitism: keep best of parents + children
        allX, allF = np.vstack([X, children]), np.concatenate([F, CF])
        keep = np.argsort(allF)[-pop:]
        X, F = allX[keep], allF[keep]
        hist.append(F.max())
    b = int(np.argmax(F))
    return X[b], F[b], hist


# ----------------------------------------------------------------------------
# Experiment
# ----------------------------------------------------------------------------
def run_svoa(f, L, p_max, seed):
    res = svoa(f, L, lb=0.0, ub=p_max, projection=simplex_projection(p_max),
               pop_size=20, n_iter=25, maximize=True, seed=seed)
    return res.best_x, res.best_f, res.history


METHODS = {
    "Grad-JSPA": lambda f, L, pm, s: grad_jspa(f, L, pm, seed=s),
    "PSO":       lambda f, L, pm, s: pso(f, L, pm, seed=s),
    "GA":        lambda f, L, pm, s: ga(f, L, pm, seed=s),
    "SVOA":      run_svoa,
}

if __name__ == "__main__":
    out = os.path.join(os.path.dirname(__file__), "..", "results")
    os.makedirs(out, exist_ok=True)
    sysm = NomaSystem(K=5, L=10, seed=0)
    seeds = [11, 22, 33, 44, 55]
    p_max_ref = 1.0

    # --- 1. WSR and execution time at P_max = 1 W over 5 seeds ---------------
    print(f"K={sysm.K}, L={sysm.L}, P_max={p_max_ref} W, seeds={seeds}\n")
    print(f"{'Method':<10}{'WSR avg (Mbps)':>16}{'time avg (s)':>14}{'max':>9}{'min':>9}")
    hist_all = {}
    for name, fn in METHODS.items():
        wsr, tt = [], []
        for s in seeds:
            t0 = time.perf_counter()
            _, bf, h = fn(sysm.wsr, sysm.L, p_max_ref, s)
            tt.append(time.perf_counter() - t0)
            wsr.append(bf)
            hist_all.setdefault(name, []).append(h)
        print(f"{name:<10}{np.mean(wsr) / 1e6:>16.3f}{np.mean(tt):>14.4f}{np.max(tt):>9.4f}{np.min(tt):>9.4f}")

    # --- 2. WSR vs P_max -------------------------------------------------------
    p_grid = [0.2, 0.4, 0.6, 0.8, 1.0]
    curves = {m: [] for m in METHODS}
    for pm in p_grid:
        for name, fn in METHODS.items():
            curves[name].append(np.mean([fn(sysm.wsr, sysm.L, pm, s)[1] for s in seeds]) / 1e6)
    print("\nWSR (Mbps) vs P_max (W):")
    print(f"{'P_max':<8}" + "".join(f"{m:>12}" for m in METHODS))
    for i, pm in enumerate(p_grid):
        print(f"{pm:<8.1f}" + "".join(f"{curves[m][i]:>12.3f}" for m in METHODS))

    # --- 3. Figures ------------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        for m in ["PSO", "GA", "SVOA"]:
            H = np.array([h[:26] for h in hist_all[m]]) / 1e6
            best = max(H[:, -1].max() for mm in ["PSO", "GA", "SVOA"]
                       for H in [np.array([h[:26] for h in hist_all[mm]]) / 1e6])
            ax.plot(range(H.shape[1]), best - H.mean(axis=0), marker="o", ms=3, label=m)
        ax.set_xlabel("Iteration"); ax.set_ylabel("Loss gap to best WSR (Mbps)")
        ax.set_title("Training loss history"); ax.grid(alpha=0.3); ax.legend()
        fig.tight_layout(); fig.savefig(os.path.join(out, "history.png"), dpi=200)

        fig, ax = plt.subplots(figsize=(6, 4))
        for m in METHODS:
            ax.plot(p_grid, curves[m], marker="o", label=m)
        ax.set_xlabel("$P_{max}$ (W)"); ax.set_ylabel("WSR (Mbps)")
        ax.set_title("WSR against $P_{max}$"); ax.grid(alpha=0.3); ax.legend()
        fig.tight_layout(); fig.savefig(os.path.join(out, "WSR.png"), dpi=200)
        print(f"\nFigures written to {os.path.abspath(out)}")
    except ImportError:
        print("\nmatplotlib not installed; skipping figures.")
