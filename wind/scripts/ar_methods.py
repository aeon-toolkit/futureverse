"""Window methods derived for linear regression, with an AR(p) model fitted by OLS.

Base model: AR(p) with intercept, fitted by OLS to the (M4-style) deseasonalised series, with
the order p fixed per series (AIC at the first test origin), as the econometric methods assume
a fixed linear specification. Equivalent to aeon's ``ARForecaster(p=p, method="ols")`` (PR
#3971); computed here with running sums of x x' and x y, so that the OLS fit to any window
costs O(p^3).

Methods, per test origin T (history y[:T]):

- ``whole``: the whole history.
- ``wind``, ``wind_mean``: median / mean over the WIND grid windows (shorter than T) and the whole.
- ``avew``: AveW (Pesaran and Pick 2011), w_min = 0.1, m = WIND's window count, mean.
- ``pt_cv30``, ``pt_w30``: Pesaran-Timmermann (2007) cross-validation (eq. 21) and inverse-MSFE
  weights (eq. 23) over the AveW windows, with squared errors at the preceding 30 origins
  (as for the automatic forecasters).
- ``pt_cv``, ``pt_w``: the same with their settings: fixed start dates, omega = 10% and
  omega~ = 25% of the history at the first test origin (start dates thinned as in
  ``pt_window.py``; recursive pseudo out-of-sample errors over the last omega~ observations).
- ``ijr``: Inoue, Jin and Rossi (2017, J. Econometrics 196(1), 55-67), Section 2 procedure:
  (1) test for parameter constancy with a sup-F test (Bai and Perron 1998, Section 4.1; one
  break, trimming 0.15, 5% level; asymptotic critical values simulated); (2) no rejection: the
  whole sample; otherwise the pilot window R0 = the Pesaran-Timmermann cross-validated window
  (``pt_cv``), the local linear estimate beta~(1) on the last R0 observations (eq. 12), and the
  window R in [max(1.5 T^(2/3), 20), min(4 T^(2/3), T - 1)] ("OptR1") minimising
  (beta_R - beta~)' x_T x_T' (beta_R - beta~) (eq. 13).

- ``cm_opt``, ``cm_shrink``: Clark and McCracken (2009, Int. Econ. Rev. 50(2); working paper KC Fed
  RWP 04-10, eqs. 5-6): if the single-break sup test (as above; their Andrews sup-Wald at 5%, with
  15% trimming for their minimum segment of 20 observations) finds a break at T_B, (opt) combine
  the recursive and post-break forecasts with weight alpha = 1 / (1 + t (db' B^-1 db) / tr(BV)
  delta (1 - delta)) on the recursive one, tr(BV) = k sigma^2; (shrink) shrink the post-break
  estimates towards the recursive ones (eq. 6). No break: the recursive (whole) forecast.

- ``gkp_ewma``, ``gkp_rolling``: Giraitis, Kapetanios and Price (2013, J. Econometrics 177(2);
  CAMA WP 14/2012, Sections 2.1-2.2 and 3.2): the location model; the forecast is a weighted
  average of past values with exponential (rho = exp(-1/H)) or rolling-window weights, H chosen to
  minimise the in-sample one-step squared error over the whole sample (eq. 2.8), on a log grid
  of 120 values over their I_T = [alpha, T^(1-delta)], alpha = 0.05, delta = 0.01. A location model, not the AR(p): exponential weights chosen this way are
  close to simple exponential smoothing.

Deseasonalisation: at each test origin the seasonal indices are estimated once from y[:T]
(``m_comp_experiments`` M4 test and indices), and every AR fit at that origin uses the same
deseasonalised series; the window runs of the automatic forecasters deseasonalise each window
separately. Everything uses only y[:T] at origin T.

    python scripts/ar_methods.py --benchmark lssh99 \\
        --out /local/ajb2u23/Results/Forecasting/lssh99-alternatives-8585c7bf/ar
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from avew import WIND_GRID, avew_windows, wind_window_count  # noqa: E402
from series_source import load, period_of, problems  # noqa: E402

N_ORIGINS, N_TEST, ROLL = 60, 30, 30
OMEGA, OMEGA_T = 0.10, 0.25
TRIM, ALPHA = 0.15, 0.05


# --- deseasonalisation (same M4 test and indices as the window runs) --------------------------
def deseasonalise(y: np.ndarray, m: int):
    """(series, restore(forecast_value) function)."""
    import m_comp_experiments as mc

    if m <= 1 or not mc._m4_seasonality_test(y, m):
        return y, (lambda v: v)
    additive = bool(np.min(y) <= 0)
    s_in, s_out = mc._m4_seasonal_indices(y, m, 1, additive)
    if additive:
        return y - s_in, (lambda v: v + s_out[0])
    return y / s_in, (lambda v: v * s_out[0])


# --- AR design and running sums ------------------------------------------------------------------
def design(z: np.ndarray, p: int):
    """Rows t = p..n-1: x_t = (1, z_{t-1}, ..., z_{t-p}), target z_t. Row i predicts z[p + i]."""
    n = z.size
    X = np.ones((n - p, p + 1))
    for j in range(1, p + 1):
        X[:, j] = z[p - j:n - j]
    return X, z[p:]


class Sums:
    """Prefix sums of x x' and x y over the design rows, for O(p^3) OLS on any row range."""

    def __init__(self, X, y):
        self.X, self.y = X, y
        k = X.shape[1]
        self.XX = np.concatenate([np.zeros((1, k, k)), np.cumsum(X[:, :, None] * X[:, None, :], axis=0)])
        self.Xy = np.concatenate([np.zeros((1, k)), np.cumsum(X * y[:, None], axis=0)])

    def beta(self, a: int, b: int) -> np.ndarray:
        """OLS on design rows a..b-1 (ridge 1e-10 for numerical safety)."""
        A = self.XX[b] - self.XX[a]
        return np.linalg.solve(A + 1e-10 * np.eye(A.shape[0]) * np.trace(A), self.Xy[b] - self.Xy[a])


def x_next(z: np.ndarray, t: int, p: int) -> np.ndarray:
    """Regressor vector predicting z[t] from z[:t]."""
    return np.concatenate([[1.0], z[t - 1::-1][:p]]) if p else np.array([1.0])


def aic_order(z: np.ndarray, max_p: int) -> int:
    """AR order by AIC, all orders scored on the same observations (after max_p)."""
    best, bp = np.inf, 0
    X, yy = design(z, max_p)
    for p in range(max_p + 1):
        Xp = X[:, :p + 1]
        b, *_ = np.linalg.lstsq(Xp, yy, rcond=None)
        s2 = np.mean((yy - Xp @ b) ** 2)
        a = yy.size * np.log(s2) + 2 * (p + 1)
        if a < best:
            best, bp = a, p
    return bp


# --- sup-F (one break) ----------------------------------------------------------------------------
_CV: dict[int, float] = {}


def supf_critical(q: int, trim: float = TRIM, alpha: float = ALPHA, reps: int = 4000, n: int = 1000) -> float:
    """Asymptotic critical value of sup_{pi in [trim, 1-trim]} F(pi) for q regressors (Andrews 1993):
    sup ||B(pi) - pi B(1)||^2 / (pi (1 - pi) q) for a q-dimensional Brownian motion."""
    if q not in _CV:
        rng = np.random.default_rng(12345 + q)
        pis = np.arange(1, n + 1) / n
        sel = (pis >= trim) & (pis <= 1 - trim)
        stats = np.empty(reps)
        for r in range(reps):
            B = np.cumsum(rng.normal(size=(n, q)), axis=0) / np.sqrt(n)
            bb = B - pis[:, None] * B[-1]
            stats[r] = np.max((bb[sel] ** 2).sum(axis=1) / (pis[sel] * (1 - pis[sel]))) / q
        _CV[q] = float(np.quantile(stats, 1 - alpha))
    return _CV[q]


def supf(S: Sums, n: int) -> tuple[float, int]:
    """sup over break rows k in [trim n, (1-trim) n] of the Chow F statistic on design rows 0..n-1."""
    q = S.X.shape[1]

    def ssr(a, b):
        A = S.XX[b] - S.XX[a]
        v = S.Xy[b] - S.Xy[a]
        yy = np.sum(S.y[a:b] ** 2)
        return yy - v @ np.linalg.solve(A + 1e-10 * np.eye(q) * np.trace(A), v)

    s0 = ssr(0, n)
    best, kbest = 0.0, n // 2
    step = max(1, n // 400)  # break dates on a grid of about 400 points
    for k in range(int(TRIM * n), int((1 - TRIM) * n) + 1, step):
        s12 = ssr(0, k) + ssr(k, n)
        f = ((s0 - s12) / q) / (s12 / (n - 2 * q))
        if f > best:
            best, kbest = f, k
    return best, kbest


# --- Giraitis, Kapetanios and Price (2013): location model, data-selected downweighting ---------
H_GRID_N = 120


GKP_ALPHA, GKP_DELTA = 0.05, 0.01  # their I_T = [alpha, T^(1 - delta)], alpha > 0, delta > 0 small


def _h_grid(T: int) -> np.ndarray:
    return np.geomspace(GKP_ALPHA, T ** (1 - GKP_DELTA), H_GRID_N)


def gkp_forecasts(z: np.ndarray) -> tuple[float, float, float, float]:
    """(EWMA forecast, H, rolling forecast, H) for z[T] from z[:T]: the tuning parameter H minimises
    Q_T(H) = mean_t (yhat_{t|t-1}(H) - z_t)^2 over t = 2..T (their eq. 2.8), on a log grid of H.
    EWMA: weights rho^(t-j) / sum_k rho^k, rho = exp(-1/H); rolling: the mean of the last H values
    (all values if H >= t)."""
    from scipy.signal import lfilter

    T = z.size
    best_e, best_r = (np.inf, None, None), (np.inf, None, None)
    c = np.concatenate([[0.0], np.cumsum(z)])
    t = np.arange(1, T)  # forecast z[t] from z[:t]
    for H in _h_grid(T):
        rho = np.exp(-1.0 / H)
        Hr = int(np.ceil(H))  # rolling window length (at least one observation)
        num = lfilter([0.0, rho], [1.0, -rho], z)  # num[t] = sum_{j<t} rho^(t-j) z_j
        den = rho * (1 - rho ** np.arange(T + 1)) / (1 - rho)  # sum_{k=1}^{t} rho^k
        f_in = num[1:] / den[1:T]
        q = np.mean((f_in - z[1:]) ** 2)
        if q < best_e[0]:
            nT = rho * (num[-1] + z[-1])  # sum_{j<=T-1} rho^(T-j) z_j
            best_e = (q, nT / den[T], H)
        lo = np.maximum(0, t - Hr)
        f_r = (c[t] - c[lo]) / (t - lo)
        q = np.mean((f_r - z[1:]) ** 2)
        if q < best_r[0]:
            best_r = (q, (c[T] - c[max(0, T - Hr)]) / min(Hr, T), Hr)
    return best_e[1], best_e[2], best_r[1], best_r[2]


# --- per series -------------------------------------------------------------------------------
def pt_starts(T0: int) -> tuple[list[int], int, int]:
    om, omt = int(round(OMEGA * T0)), int(round(OMEGA_T * T0))
    lengths = np.unique(np.round(np.linspace(om + omt, T0, wind_window_count(T0))).astype(int))
    return sorted(int(T0 - L) for L in lengths), om, omt


def run_series(problem: str) -> list[dict]:
    y = load(problem)
    m = period_of(problem)
    n = y.size
    T0 = n - N_TEST
    z0, _ = deseasonalise(y[:T0], m)
    p = aic_order(z0, max(1, min(int(10 * np.log10(T0)), 50)))
    starts, om, omt = pt_starts(T0)
    rows, hist = [], {}
    for o in range(N_ORIGINS):
        T = n - N_ORIGINS + o
        z, restore = deseasonalise(y[:T], m)
        X, zz = design(z, p)
        S = Sums(X, zz)
        nrow = zz.size  # rows predict z[p..T-1]
        xT = x_next(z, T, p)

        def fc_window(W):  # forecast of y[T] from the last W observations (W >= p + 2)
            a = max(0, nrow - (W - p))
            return float(restore(xT @ S.beta(a, nrow)))

        rec = dict(problem=problem, origin=o, T=T, p=p, actual=float(y[T]), naive=float(y[T - 1]))
        rec["whole"] = fc_window(T)
        grid = [w for w in WIND_GRID if w < T] + [T]
        gf = np.array([fc_window(w) for w in grid])
        rec["wind"], rec["wind_mean"] = float(np.median(gf)), float(gf.mean())
        aw = avew_windows(T, wind_window_count(T))
        af = np.array([fc_window(w) for w in aw])
        rec["avew"] = float(af.mean())
        hist[o] = af
        if o >= N_ORIGINS - N_TEST:
            # P-T over the AveW windows, errors at the preceding 30 origins
            mm = af.size
            err = []
            for k in range(o - ROLL, o):
                v = hist[k]
                idx = np.round(np.arange(mm) * (v.size - 1) / max(mm - 1, 1)).astype(int)
                err.append((v[idx] - y[n - N_ORIGINS + k]) ** 2)
            msfe = np.mean(err, axis=0)
            rec["pt_cv30"] = float(af[mm - 1 - int(np.argmin(msfe[::-1]))])
            iw = 1 / np.maximum(msfe, 1e-300)
            rec["pt_w30"] = float(np.sum(iw * af) / np.sum(iw))
            # P-T with their settings: fixed start dates, recursive errors over the last omega~
            # observations before T (on the deseasonalised scale of this origin)
            ms = []
            for s in starts:
                e = 0.0
                for t in range(T - omt, T):
                    a = s  # rows whose target and lags lie in [s, t)
                    b = t - p  # rows predicting z[s+p..t-1]
                    e += (z[t] - x_next(z, t, p) @ S.beta(a, b)) ** 2
                ms.append(e / omt)
            ms = np.array(ms)
            sf = np.array([float(restore(xT @ S.beta(s, nrow))) for s in starts])
            best = int(np.argmin(ms))
            rec["pt_cv"] = float(sf[best])
            rec["pt_w"] = float(np.sum(sf / ms) / np.sum(1 / ms))
            R0 = T - starts[best]
            # Inoue, Jin and Rossi (2017)
            F, kb = supf(S, nrow)
            crit = supf_critical(p + 1)
            rec["ijr_supf"], rec["ijr_crit"] = F, crit
            if F <= crit:
                rec["ijr"], rec["ijr_R"] = rec["whole"], T
            else:
                a0 = max(0, nrow - (R0 - p))
                Xr, yr = X[a0:], zz[a0:]
                tau = ((np.arange(a0, nrow) + p - 1) - T) / T  # (t - T) / T, t = regressor time
                Z = np.hstack([Xr, Xr * tau[:, None]])
                bt = np.linalg.lstsq(Z, yr, rcond=None)[0][: p + 1]  # beta~(1), eq. (12)
                lo, hi = int(max(1.5 * T ** (2 / 3), 20)), int(min(4 * T ** (2 / 3), T - 1))
                best_R, best_v = T, np.inf
                for R in range(max(lo, p + 2), hi + 1):
                    d = S.beta(max(0, nrow - (R - p)), nrow) - bt
                    v = float((xT @ d) ** 2)
                    if v < best_v:
                        best_v, best_R = v, R
                rec["ijr"], rec["ijr_R"] = fc_window(best_R), best_R
            ge, He, gr, Hr = gkp_forecasts(z)
            rec["gkp_ewma"], rec["gkp_ewma_H"] = float(restore(ge)), He
            rec["gkp_rolling"], rec["gkp_rolling_H"] = float(restore(gr)), Hr
            # Clark and McCracken (2009; KC Fed RWP 04-10, eqs. 5 and 6), break from the same
            # single-break sup test (5%); no break: the recursive (whole-sample) forecast
            if F <= crit:
                rec["cm_opt"] = rec["cm_shrink"] = rec["whole"]
                rec["cm_alpha"] = 1.0
            else:
                b_rec = S.beta(0, nrow)
                b_pre, b_post = S.beta(0, kb), S.beta(kb, nrow)
                XXall = S.XX[nrow]
                Binv = XXall / nrow  # B^-1 = t^-1 sum x x'
                resid = zz - X @ b_rec
                trBV = (p + 1) * float(resid @ resid) / (nrow - p - 1)  # k sigma^2 (their Monte Carlo)
                db = b_post - b_pre
                delta = kb / nrow
                alpha = 1.0 / (1.0 + nrow * float(db @ Binv @ db) / trBV * delta * (1 - delta))
                f_rec, f_post = float(restore(xT @ b_rec)), float(restore(xT @ b_post))
                rec["cm_opt"], rec["cm_alpha"] = alpha * f_rec + (1 - alpha) * f_post, alpha
                XXpost, Xypost = S.XX[nrow] - S.XX[kb], S.Xy[nrow] - S.Xy[kb]
                bw = np.linalg.solve(XXall + XXpost, XXall @ b_rec + Xypost)  # eq. (6)
                rec["cm_shrink"] = float(restore(xT @ bw))
        rows.append(rec)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--benchmark", choices=["lssh99", "m4long", "sim"], default="lssh99")
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--problems", nargs="*")
    args = ap.parse_args()
    os.environ["WINDOW_BENCHMARK"] = args.benchmark
    args.out.mkdir(parents=True, exist_ok=True)
    probs = args.problems or problems()
    t0 = time.time()
    with ProcessPoolExecutor(args.n_jobs, mp_context=mp.get_context("spawn")) as pool:
        res = list(pool.map(run_series, probs))
    d = pd.DataFrame([r for rs in res for r in rs])
    d.to_csv(args.out / "AR.csv", index=False)
    print(f"done {len(probs)} series, {len(d)} rows, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
