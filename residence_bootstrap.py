"""
Revision R1 (round b) — calibrated residence-time tests.

Separate, self-contained supplement to reanalysis.py (which is not
modified). Addresses two calibration issues in the plain KS-vs-exponential
test of inter-turn intervals:

  1. The exponential rate is estimated from the same data, so the standard
     KS p-value is not calibrated (Lilliefors problem).
  2. Intervals are refractory-filtered (> 15 s) and observed only inside
     finite experiments, so the relevant memoryless null is a LEFT-TRUNCATED
     (shifted) exponential, 15 s + Exp(lambda), subject to the same
     experiment-boundary censoring as the data.

Tests (parametric bootstrap, B replicates, parameters re-estimated in every
replicate):
  (a) plain exponential, rate = MLE                 -> calibrated p_exp
  (b) shifted exponential, loc = 15 s, rate = MLE,
      simulated per experiment with the observed durations, refractory
      filtering and the same interval selection    -> calibrated p_shift

Input : results/revision_r1/cache_kin/*_kin.npz  (written by reanalysis.py)
        Dryad 20.zip (N=20 timing-only data)
Output: results/revision_r1/tables/revision_r1b_residence_bootstrap.csv
"""
from __future__ import annotations
import zipfile
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
DATA_DIR = PROJECT_ROOT / "doi_10_5061_dryad_9m6d2__v20180328"
REVISION_DIR = PROJECT_ROOT / "results" / "revision_r1"
CACHE_DIR = REVISION_DIR / "cache_kin"
OUT_FILE = REVISION_DIR / "tables" / "revision_r1b_residence_bootstrap.csv"

FPS = 50
DEAD_S = 15.0
B = 2000
SEED = 4242
rng = np.random.default_rng(SEED)


def select_intervals(times, dur):
    iv = np.diff(np.sort(times))
    return iv[(iv > DEAD_S) & (iv < dur)]


def load_groups():
    groups = {}
    for f in sorted(CACHE_DIR.glob("*_kin.npz")):
        z = np.load(f, allow_pickle=True)
        groups.setdefault(int(z["N"]), []).append(
            (np.asarray(z["turns"], dtype=float) / FPS, float(z["duration_s"])))
    with zipfile.ZipFile(DATA_DIR / "20.zip") as zf, \
            zf.open("20/durations_coll_turns.csv") as fh:
        df = pd.read_csv(fh)
    df["Start"] = pd.to_numeric(df["Start"], errors="coerce")
    df["End"] = pd.to_numeric(df["End"], errors="coerce")
    for exp_id in df["ExpID"].unique():
        sub = df[df["ExpID"] == exp_id]
        last = sub["End"].max()
        dur = max(float(last) / FPS, 3600.0) if np.isfinite(last) else 3600.0
        groups.setdefault(20, []).append(
            (sub["Start"].dropna().to_numpy() / FPS, dur))
    return groups


def pooled_intervals(exps):
    out = [select_intervals(t, d) for t, d in exps if len(t) >= 2]
    return np.concatenate(out) if out else np.array([])


def ks_plain(x):
    return stats.kstest(x, "expon", args=(0.0, x.mean())).statistic


def ks_shift(x):
    return stats.kstest(x, "expon", args=(DEAD_S, x.mean() - DEAD_S)).statistic


def simulate_refractory_poisson(durations, lam):
    """Memoryless escape at rate lam with a DEAD_S refractory period, observed
    inside experiments of the given durations; same interval selection."""
    out = []
    for dur in durations:
        t = rng.exponential(1.0 / lam)
        times = []
        while t < dur:
            times.append(t)
            t += DEAD_S + rng.exponential(1.0 / lam)
        if len(times) >= 2:
            out.append(select_intervals(np.array(times), dur))
    return np.concatenate(out) if out else np.array([])


rows = []
groups = load_groups()
for n in sorted(groups):
    exps = groups[n]
    x = pooled_intervals(exps)
    if len(x) < 5:
        continue
    durations = [d for _, d in exps]
    d_plain, d_shift = ks_plain(x), ks_shift(x)
    lam_shift = 1.0 / (x.mean() - DEAD_S)

    boot_plain = np.empty(B)
    for b in range(B):
        y = rng.exponential(x.mean(), len(x))
        boot_plain[b] = ks_plain(y)

    boot_shift = []
    while len(boot_shift) < B:
        y = simulate_refractory_poisson(durations, lam_shift)
        if len(y) >= 5:
            boot_shift.append(ks_shift(y))
    boot_shift = np.asarray(boot_shift)

    p_plain = (1 + np.sum(boot_plain >= d_plain)) / (B + 1)
    p_shift = (1 + np.sum(boot_shift >= d_shift)) / (B + 1)
    rows.append(dict(group_size=n, n_intervals=len(x),
                     mean_interval_s=x.mean(),
                     D_exp=d_plain, p_exp_bootstrap=p_plain,
                     D_shifted_exp=d_shift, p_shifted_bootstrap=p_shift,
                     p_shifted_asymptotic=stats.kstest(
                         x, "expon", args=(DEAD_S, x.mean() - DEAD_S)).pvalue,
                     B=B, p_floor=1.0 / (B + 1)))
    print(f"N={n:2d}: n={len(x):4d}  D_exp={d_plain:.3f} p_boot={p_plain:.4f} | "
          f"D_shift={d_shift:.3f} p_boot={p_shift:.4f}")

pd.DataFrame(rows).to_csv(OUT_FILE, index=False)
print(f"\nSaved {OUT_FILE}")
