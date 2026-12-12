# SVOA — Street Vendor Optimization Algorithm

A human-behavior-based metaheuristic inspired by how Indonesian street vendors
(*pedagang kaki lima*) choose where to set up their stalls. Each candidate
solution is a vendor that is

* **attracted** toward the crowded, profitable spot (the global best solution),
* **repelled** from spots that are over-saturated with competitors (the population mean), and
* **occasionally relocated** by a Gaussian jump whose radius shrinks over the iterations
  and whose strength is larger for low-quality vendors.

This repository contains the reference implementation and the experiments of the paper:

> I. L. Althoriq, A. S. D. Kurniasari, S. D. Ristianto, H. H. Nuha, S. Sutiyo, and F. Dawani,
> "Street Vendor Optimization Algorithm (SVOA) for Weighted Sum Rate Maximization in
> Multi-Carrier NOMA Systems," in *Proc. 2026 IEEE International Conference on Communication,
> Networks and Satellite (COMNETSAT)*, 2026.

## Movement rule

```
x_i(t+1) = Proj( x_i(t) + A_i(t) − C_i(t) + E_i(t) )

A_i(t) = λ1 · r1 ⊙ ( x_best(t)  − x_i(t) )      attraction to the crowd
C_i(t) = λ2 · r2 ⊙ ( x_crowd(t) − x_i(t) )      avoid the saturated spot
E_i(t) = λ3 · (1 − q_i) · z · R_t · scale        occasional relocation
```

`r1, r2 ~ U(0,1)`, `z ~ N(0, I)`, `q_i` is the normalised quality rank of vendor *i*
(1 = best, 0 = worst), `R_t` decays linearly from `r0` to `r_end`, and `Proj` maps a
candidate back onto the feasible set (box clipping or a total-budget simplex).

## Repository layout

```
svoa.py                        core algorithm + projections (no dependencies beyond NumPy)
examples/benchmark_functions.py  Sphere / Rastrigin / Rosenbrock / Ackley minimisation
examples/noma_wsr.py             NOMA weighted-sum-rate experiment from the paper
                                 (SVOA vs Grad-JSPA-style projected gradient, PSO, GA)
results/                         figures produced by examples/noma_wsr.py
CITATION.cff, references.bib     how to cite
```

## Installation

```bash
git clone https://github.com/hilalnuha/svoa.git
cd svoa
pip install -r requirements.txt      # numpy, matplotlib (matplotlib only for the figures)
```

## Quick start

```python
import numpy as np
from svoa import svoa

# minimise the 10-D sphere function in [-5.12, 5.12]^10
res = svoa(lambda x: float(np.sum(x**2)), dim=10, lb=-5.12, ub=5.12,
           pop_size=30, n_iter=200, maximize=False, seed=0)
print(res.best_f, res.best_x)
```

With a total-budget constraint (the NOMA power allocation case, `sum(p) <= P_max`, `p >= 0`):

```python
from svoa import svoa, simplex_projection

P_max = 1.0
res = svoa(my_wsr_function, dim=L, lb=0.0, ub=P_max,
           projection=simplex_projection(P_max),
           pop_size=20, n_iter=25, maximize=True, seed=11)
```

### `svoa(...)` arguments

| argument | default | meaning |
|---|---|---|
| `objective` | — | callable `f(x) -> float` |
| `dim` | — | number of decision variables |
| `lb`, `ub` | 0, 1 | bounds for initialisation (and clipping when no `projection` is given) |
| `projection` | `None` | callable mapping a vector onto the feasible set |
| `pop_size`, `n_iter` | 20, 25 | vendors and iterations |
| `maximize` | `True` | maximise (`True`) or minimise (`False`) |
| `lambda1`, `lambda2`, `lambda3` | 1.2, 0.2, 0.3 | attraction, avoidance, relocation rates |
| `r0`, `r_end` | 0.3, 0.01 | initial / final relocation radius (fraction of the range) |
| `seed` | `None` | random seed |

Returns an `SVOAResult` with `best_x`, `best_f`, `history` (best objective per
iteration), `n_evals`, `population`, `fitness`.

## Reproducing the NOMA experiment

```bash
python examples/noma_wsr.py
```

Configuration follows the paper: `K = 5` users, `L = 10` subcarriers, at most 2 users
per subcarrier, 5 MHz bandwidth, 1000 m cell radius, population 20, 25 iterations,
seeds 11, 22, 33, 44, 55. The script prints the average WSR and execution time of every
method, the WSR-vs-`P_max` table, and writes `results/history.png` and `results/WSR.png`.
The channel model in this script is a simplified, self-contained version (3GPP path loss
plus Rayleigh fading, fixed NOMA power split), so absolute WSR values differ from the
paper while the ranking of the methods is reproduced.

## Citation

If you use this code, please cite the paper:

```bibtex
@inproceedings{althoriq2026svoa,
  title     = {Street Vendor Optimization Algorithm ({SVOA}) for Weighted Sum Rate
               Maximization in Multi-Carrier {NOMA} Systems},
  author    = {Althoriq, Ihsan Luthfi and Kurniasari, Andi Shafira Dyah and
               Ristianto, Suma Danu and Nuha, Hilal Hudan and Sutiyo, Sutiyo and
               Dawani, Febri},
  booktitle = {Proc. 2026 IEEE International Conference on Communication, Networks
               and Satellite (COMNETSAT)},
  year      = {2026},
  publisher = {IEEE},
  note      = {Code: \url{https://github.com/hilalnuha/svoa}}
}
```

Related work by the authors on metaheuristics for communication and signal-processing
problems is listed in [`references.bib`](references.bib).

## License

MIT — see [LICENSE](LICENSE).
