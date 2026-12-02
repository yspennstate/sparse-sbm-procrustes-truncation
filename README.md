# A geometric truncation barrier for sparse stochastic-block-model eigenspace error

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem)

## Summary
This repository contains the LaTeX manuscript, vector figures, and standalone Python verification script (`verify.py`) quantifying the geometric gap between eigenvalue-weighted orthogonal-Procrustes error $T$ and weighted sine-of-angle error $S$ in sparse fixed-rank stochastic block models:
1. **General-$B$ positive correction & sharp universal minimum:** Under $d = n\rho_n \ge c\log n$ and $\rho_n \to 0$, $T - S \to C_n = \frac{1}{4}\tr(M^{-2}\diag((B\pi)^2)) \ge K/4$ in probability, with complete classification of equality cases.
2. **Fixed-order and growing-depth truncation thresholds:** $d^{r-1}(T - T_r) \to \gamma_{r,n} > 0$, giving the sharp fixed-order boundary $d^r \asymp \sqrt{n}$ and relative depth threshold $\log n / (2\log d)$ against the quadratic fluctuation scale $s = d/\sqrt{n}$.
3. **Exact finite moments & CLT for the quadratic surrogate:** Closed-form mean, variance, and moment-method CLT for $\mathcal{Q} = \|E F\|_{\fro}^2$.

## Contents
- `main.tex` / `main.pdf` — self-contained manuscript.
- `figures/barrier.pdf`, `figures/quadratic_qq.pdf` — vector figures.
- `verify.py` — standalone reproducible verification script (`python verify.py`, seed `2120411`, `rc=0`).
