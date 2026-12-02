"""
REVISION ANALYSIS (R1) — Reviewer-driven re-analysis, run from the RAW Dryad data.

This file is NEW for the revision and does not modify the original pipeline
(master_analysis.py / make_master_figures.py / common.py / config.py).

Motivation (Reviewer 1, Royal Society Open Science):
  (a) Use N=1 data to assess the barrier (single-fish, zero-interaction control).
  (b) Estimate P(omega) from ALL frames — the stationary distribution of a
      bistable process includes the transition paths (Ising-magnetization
      analogy); excluding +-10 s around turns biases the reconstruction.
      The turn-excluded estimate is retained as a sensitivity variant.
  (c) omega(t) time series (experiments + ABM) exported for figures.
  (d) ABM results ensemble-averaged across 20 seeds (error bars), replacing
      the single-seed results of the original submission.
  (e) N=20: barrier cannot be reconstructed from P(omega) (no trajectories,
      only eye-recorded turn timings), but we now report residence-time
      statistics and the Kramers-INVERTED (implied) barrier with CIs.

The original cached kinematics (pipeline/.../intermediate) are not available
in this workspace, so kinematics are rebuilt from the deposited Dryad zips
using the SAME conventions as the original pipeline:
  - FPS = 50, group heading = circular mean of individual headings
  - omega = d(unwrap(group_heading))/dt, smoothed with a 2 s boxcar
  - turn detection: opposite-sign plateaus (>= 1.5 s) within < 8 s,
    refractory 15 s
  - potential: histogram (120 bins on [-4,4] rad/s), Gaussian smoothing
    sigma = 2 bins, E_b = ln(P_peak / P(0))
Short (<= 2 s) all-fish tracking gaps in group_heading are interpolated
across; longer gaps are left as NaN and skipped.

Outputs go to results/revision_r1/ (tables/, figures/ via the separate
figure script, cache_kin/, revision_report.txt). RNG seed = 42.
"""
from __future__ import annotations
import sys, time, warnings, zipfile
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from scipy.ndimage import gaussian_filter1d
from scipy.stats import gaussian_kde, linregress

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
DATA_DIR = PROJECT_ROOT / "doi_10_5061_dryad_9m6d2__v20180328"
DEPOSITED_TABLES = PROJECT_ROOT / "results" / "tables"

REVISION_DIR = PROJECT_ROOT / "results" / "revision_r1"
TABLES_DIR = REVISION_DIR / "tables"
CACHE_DIR = REVISION_DIR / "cache_kin"
for d in (REVISION_DIR, TABLES_DIR, CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)

REPORT_FILE = REVISION_DIR / "revision_report.txt"
_fout = open(REPORT_FILE, "w", encoding="utf-8", errors="replace")

def log(*args, **kwargs):
    msg = " ".join(str(a) for a in args) + kwargs.get("end", "\n")
    try:
        _fout.write(msg); _fout.flush()
    except Exception:
        pass
    try:
        sys.__stdout__.write(msg); sys.__stdout__.flush()
    except Exception:
        pass

print = log

FPS = 50
DT = 1.0 / FPS
GROUP_SIZES = [2, 4, 5, 8, 10]          # group sizes with full trajectories
ALL_N = [1] + GROUP_SIZES               # N=1 added in the revision
OMEGA_MAX = 4.0
N_BINS = 120
SMOOTH_SIGMA = 2.0
GUARD_S = 10.0                          # original turn-exclusion window
SEED = 42
RNG = np.random.default_rng(SEED)

t_start_all = time.time()
print("=" * 78)
print("REVISION ANALYSIS (R1) — re-analysis from raw Dryad data")
print("=" * 78)

# ----------------------------------------------------------------------------
# Core functions (conventions copied verbatim from the original pipeline)
# ----------------------------------------------------------------------------
def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi

def circular_mean_rows(H):
    s = np.nanmean(np.sin(H), axis=1)
    c = np.nanmean(np.cos(H), axis=1)
    return np.arctan2(s, c)

def polarization_rows(H):
    s = np.nanmean(np.sin(H), axis=1)
    c = np.nanmean(np.cos(H), axis=1)
    return np.hypot(s, c)

def interpolate_short_gaps(x, max_gap):
    """Fill NaN gaps of length <= max_gap in an ANGLE array by interpolating
    (sin, cos) components, then atan2 — wrap-safe. Longer gaps stay NaN."""
    x = x.astype(float).copy()
    bad = ~np.isfinite(x)
    if not bad.any() or len(x) <= 2:
        return x
    n = len(x)
    good = ~bad
    idx = np.flatnonzero(bad)
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    s = np.where(bad, np.nan, np.sin(x))
    c = np.where(bad, np.nan, np.cos(x))
    for r in runs:
        a, b = r[0], r[-1]
        if (b - a + 1) <= max_gap and a > 0 and b < n - 1 and good[a - 1] and good[b + 1]:
            lo, hi = a - 1, b + 1
            w = np.linspace(0, 1, b - a + 3)[1:-1]
            s[a:b + 1] = s[lo] * (1 - w) + s[hi] * w
            c[a:b + 1] = c[lo] * (1 - w) + c[hi] * w
    filled = np.arctan2(s, c)
    return np.where(np.isfinite(filled), filled, x)

def compute_group_omega(gh, smooth_s=2.0):
    """Group angular velocity (rad/s) from group heading, original convention."""
    omega = np.full(len(gh), np.nan)
    good = np.isfinite(gh)
    gi = np.flatnonzero(good)
    if len(gi) > 10:
        runs = np.split(gi, np.flatnonzero(np.diff(gi) > 1) + 1)
        for r in runs:
            if len(r) > 10:
                seg = np.unwrap(gh[r])
                omega[r] = np.gradient(seg) * FPS
    w = max(1, int(smooth_s * FPS))
    if w > 1 and len(omega) > w:
        kernel = np.ones(w) / w
        omega = np.convolve(omega, kernel, mode="same")
    return omega

def detect_turns_simple(omega, dead_s=15.0, min_plateau_s=1.5, max_gap_s=8.0):
    """Detect direction reversals from sign changes of group angular velocity."""
    sign = np.sign(omega)
    events = []
    i = 0
    while i < len(sign):
        if np.isnan(sign[i]) or sign[i] == 0:
            i += 1
            continue
        s = sign[i]
        j = i
        while j < len(sign) and not np.isnan(sign[j]) and sign[j] == s:
            j += 1
        if (j - i) / FPS >= min_plateau_s:
            events.append((i, j, s))
        i = j
    rev = []
    for k, (a, b, sa) in enumerate(events):
        for c, d, sc in events[k + 1:]:
            if sc == -sa and (c - b) / FPS < max_gap_s:
                rev.append(int((b + c) / 2))
                break
    final = []
    dead = int(dead_s * FPS)
    for t in sorted(rev):
        if len(final) == 0 or t - final[-1] > dead:
            final.append(t)
    return final

def potential_from_counts(counts, omega_max=OMEGA_MAX, n_bins=N_BINS,
                           smooth_sigma=SMOOTH_SIGMA):
    """V(omega) = -ln P(omega) from (already summed) histogram counts."""
    edges = np.linspace(-omega_max, omega_max, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    pdf = counts.astype(float) / counts.sum() + 1e-12
    pdf_s = gaussian_filter1d(pdf, sigma=smooth_sigma)

    mid = n_bins // 2
    pos_idx = mid + int(np.argmax(pdf_s[mid:]))
    neg_idx = int(np.argmax(pdf_s[:mid]))
    pos_peak = pdf_s[pos_idx]
    neg_peak = pdf_s[neg_idx]
    peak_val = max(pos_peak, neg_peak)
    peak_center = centers[pos_idx] if pos_peak > neg_peak else centers[neg_idx]

    zero_idx = int(np.argmin(np.abs(centers)))
    valley = pdf_s[zero_idx]

    E_b = -np.log(valley) + np.log(peak_val)
    if valley > 0.5 * peak_val:
        E_b = 0.0

    V = -np.log(pdf_s)
    V = V - V.min()

    omega_well = abs(peak_center)
    Vpp_well = np.nan
    Vpp_barrier = np.nan
    bin_w = centers[1] - centers[0]

    d = centers - omega_well
    well_mask = (np.abs(d) <= bin_w * 15) & (centers > 0)
    if well_mask.sum() >= 8:
        x = d[well_mask]; y = V[well_mask]
        X = np.column_stack([np.ones_like(x), x**2, x**4])
        coeffs, *_ = np.linalg.lstsq(X, y, rcond=None)
        Vpp_well = 2.0 * coeffs[1]

    bar_mask = np.abs(centers) <= bin_w * 8
    if bar_mask.sum() >= 6:
        xb = centers[bar_mask]; yb = V[bar_mask]
        Xb = np.column_stack([np.ones_like(xb), xb, xb**2])
        cb, *_ = np.linalg.lstsq(Xb, yb, rcond=None)
        Vpp_barrier = 2.0 * cb[2]

    return dict(centers=centers, V=V, pdf=pdf_s, E_b=E_b,
                omega_well=omega_well, Vpp_well=Vpp_well,
                Vpp_barrier=Vpp_barrier, n_samples=int(counts.sum()))

def reconstruct_potential(omega, n_bins=N_BINS, omega_max=OMEGA_MAX,
                          smooth_sigma=SMOOTH_SIGMA):
    om = omega[np.abs(omega) < omega_max]
    om = om[np.isfinite(om)]
    if len(om) < 500:
        return None
    counts, _ = np.histogram(om, bins=n_bins, range=(-omega_max, omega_max))
    return potential_from_counts(counts, omega_max, n_bins, smooth_sigma)

def reconstruct_potential_kde(omega, omega_max=OMEGA_MAX, bw=0.15):
    om = omega[np.abs(omega) < omega_max]
    om = om[np.isfinite(om)]
    if len(om) < 500:
        return None
    kde = gaussian_kde(om, bw_method=bw)
    centers = np.linspace(-omega_max, omega_max, 200)
    pdf_s = kde(centers) + 1e-12
    mid = len(centers) // 2
    pos_idx = mid + int(np.argmax(pdf_s[mid:]))
    neg_idx = int(np.argmax(pdf_s[:mid]))
    peak_val = max(pdf_s[pos_idx], pdf_s[neg_idx])
    peak_center = centers[pos_idx] if pdf_s[pos_idx] > pdf_s[neg_idx] else centers[neg_idx]
    zero_idx = int(np.argmin(np.abs(centers)))
    valley = pdf_s[zero_idx]
    E_b = -np.log(valley) + np.log(peak_val)
    if valley > 0.5 * peak_val:
        E_b = 0.0
    return dict(E_b=E_b, centers=centers, pdf=pdf_s)

def kuramoto_K_from_P(P: float) -> float:
    from scipy.special import i0, i1
    P = max(0.001, min(0.999, P))
    K = 2.0 * P / (1.0 - P * P)
    for _ in range(20):
        A = i1(K) / i0(K)
        dA = (i0(K) - i1(K) / K) / i0(K) - (i1(K) / i0(K)) ** 2
        if abs(dA) < 1e-12:
            break
        K_new = K - (A - P) / dA
        if K_new < 0.1:
            K_new = 0.1
        if abs(K_new - K) < 1e-6:
            break
        K = K_new
    return K

def simulate_ring_kuramoto(N, K_eff, D_r, v_mm_s=150.0, R_tank=300.0,
                           R_c_mm=200.0, duration_s=300.0, dt=DT,
                           speed_dependent_noise=False, noise_reduction_factor=0.3,
                           beta_bistability=0.0, rng=None):
    """Minimal ring-world alignment model (Vicsek class), original dynamics,
    now seeded for ensemble averaging."""
    rng = rng or np.random.default_rng(SEED)
    n_steps = int(duration_s / dt)
    phi = rng.uniform(0, 2 * np.pi, N)
    theta = rng.choice([0.0, np.pi], N)
    omegas = np.empty(n_steps)
    pols = np.empty(n_steps)
    phi_mean_prev = np.angle(np.mean(np.exp(1j * phi)))
    for step in range(n_steps):
        dphi = np.angle(np.exp(1j * (phi[None, :] - phi[:, None])))
        arc_dist = np.abs(dphi) * R_tank
        neighbors = arc_dist < R_c_mm
        np.fill_diagonal(neighbors, False)
        n_neighbors = np.maximum(neighbors.sum(axis=1), 1)
        sin_diff = np.sin(theta[None, :] - theta[:, None])
        sin_diff[~neighbors] = 0.0
        torque_align = K_eff * sin_diff.sum(axis=1) / n_neighbors
        torque_bi = -beta_bistability * np.sin(2 * theta)
        torque = torque_align + torque_bi
        if speed_dependent_noise and step > 0:
            pol_cur = abs(np.mean(np.cos(theta)))
            D_eff = D_r * (1.0 - noise_reduction_factor * (1.0 - pol_cur))
            D_eff = max(D_eff, D_r * 0.01)
        else:
            D_eff = D_r
        eta = rng.normal(0, np.sqrt(2 * D_eff * dt), N)
        theta = theta + dt * torque + eta
        theta = wrap(theta)
        phi = phi + dt * v_mm_s / R_tank * np.cos(theta)
        phi = phi % (2 * np.pi)
        phi_mean = np.angle(np.mean(np.exp(1j * phi)))
        dphi_mean = np.angle(np.exp(1j * (phi_mean - phi_mean_prev)))
        omegas[step] = dphi_mean / dt
        pols[step] = abs(np.mean(np.cos(theta)))
        phi_mean_prev = phi_mean
    sim_turns = detect_turns_simple(omegas)
    res = reconstruct_potential(omegas)
    return dict(E_b=res["E_b"] if res else np.nan,
                P=float(np.mean(pols)),
                Gamma=len(sim_turns) / duration_s,
                n_turns=len(sim_turns),
                omegas=omegas, pols=pols)

# ----------------------------------------------------------------------------
# PART 1 — Load / rebuild kinematics from the raw Dryad zips
# ----------------------------------------------------------------------------
print("\n" + "=" * 78)
print("PART 1 — Kinematics from raw Dryad zips (cached)")
print("=" * 78)

def build_experiment_record(zip_path, csv_name):
    exp_id = Path(csv_name).stem
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(csv_name) as f:
            df = pd.read_csv(f)
    hcols = sorted([c for c in df.columns if c.startswith("H")],
                   key=lambda s: int(s[1:]))
    H = df[hcols].to_numpy(dtype=float)
    N = H.shape[1]
    gh = circular_mean_rows(H)
    gp = polarization_rows(H)
    na_frac = float(np.mean(~np.isfinite(gp)))
    gh_i = interpolate_short_gaps(gh, max_gap=int(2.0 * FPS))
    omega = compute_group_omega(gh_i)
    turns = detect_turns_simple(omega)
    rec = dict(exp_id=exp_id, N=N, T_frames=len(H), duration_s=len(H) / FPS,
               omega=omega.astype(np.float32), pol=gp.astype(np.float32),
               turns=turns, na_frac=na_frac)
    if N == 1:
        h0 = H[:, 0]
        good = np.isfinite(h0)
        gi = np.flatnonzero(good)
        dh_all = []
        if len(gi) > 10:
            runs = np.split(gi, np.flatnonzero(np.diff(gi) > 1) + 1)
            for r in runs:
                if len(r) > 10:
                    d = np.diff(np.unwrap(h0[r]))
                    dh_all.extend(d[np.isfinite(d)].tolist())
        rec["D_r"] = float(np.var(dh_all) / (2.0 / FPS)) if len(dh_all) > 10 else np.nan
    return rec

DATA = {n: [] for n in ALL_N}
for n in ALL_N:
    zip_path = DATA_DIR / f"{n}.zip"
    with zipfile.ZipFile(zip_path) as zf:
        csvs = sorted(x for x in zf.namelist()
                       if x.endswith(".csv") and not x.startswith("__MACOSX"))
    for name in csvs:
        cache_f = CACHE_DIR / (Path(name).stem + "_kin.npz")
        if cache_f.exists():
            z = np.load(cache_f, allow_pickle=True)
            rec = dict(exp_id=str(z["exp_id"]), N=int(z["N"]),
                       T_frames=int(z["T_frames"]), duration_s=float(z["duration_s"]),
                       omega=z["omega"], pol=z["pol"], turns=list(z["turns"]),
                       na_frac=float(z["na_frac"]))
            if "D_r" in z:
                rec["D_r"] = float(z["D_r"])
        else:
            rec = build_experiment_record(zip_path, name)
            np.savez_compressed(cache_f, exp_id=rec["exp_id"], N=rec["N"],
                                T_frames=rec["T_frames"], duration_s=rec["duration_s"],
                                omega=rec["omega"], pol=rec["pol"],
                                turns=np.array(rec["turns"], dtype=int),
                                na_frac=rec["na_frac"],
                                **({"D_r": rec["D_r"]} if "D_r" in rec else {}))
        DATA[n].append(rec)
    tot_t = sum(r["duration_s"] for r in DATA[n])
    tot_turns = sum(len(r["turns"]) for r in DATA[n])
    print(f"  N={n:2d}: {len(DATA[n]):2d} experiments, {tot_t/60:7.1f} min, "
          f"{tot_turns:4d} turns, rate={tot_turns/tot_t:.5f} /s")

# D_r from N=1
D_r_vals = [r["D_r"] for r in DATA[1] if np.isfinite(r.get("D_r", np.nan))]
D_r = float(np.median(D_r_vals)) if D_r_vals else np.nan
print(f"\n  D_r (N=1 rotational diffusion) = {D_r:.4f} rad^2/s "
      f"(median of {len(D_r_vals)} experiments; per-exp: "
      f"{[f'{x:.3f}' for x in D_r_vals]})")

# ----------------------------------------------------------------------------
# PART 2 — Validation against the deposited (original) tables
# ----------------------------------------------------------------------------
print("\n" + "=" * 78)
print("PART 2 — Validation: recomputed (guarded variant) vs deposited tables")
print("=" * 78)

_counts_cache = {}

def pooled_counts_bins(n, variant, n_bins):
    """Per-experiment histogram counts for a variant, applying the original
    'len(om) > 100' stable-pool inclusion rule (kept identical for both
    variants so experiment sets match)."""
    key = (n, variant, n_bins)
    if key in _counts_cache:
        return _counts_cache[key]
    out = []
    guard = int(GUARD_S * FPS)
    for r in DATA[n]:
        om = r["omega"]
        if variant == "guarded":
            mask = np.ones(len(om), dtype=bool)
            for on in r["turns"]:
                mask[max(0, on - guard):min(len(om), on + guard)] = False
            om = om[mask]
        om = om[np.isfinite(om) & (np.abs(om) < OMEGA_MAX)]
        if len(om) <= 100:
            continue
        counts, _ = np.histogram(om, bins=n_bins, range=(-OMEGA_MAX, OMEGA_MAX))
        out.append(counts.astype(np.int64))
    _counts_cache[key] = out
    return out

val_rows = []
depA = pd.read_csv(DEPOSITED_TABLES / "master_phaseA.csv") if (DEPOSITED_TABLES / "master_phaseA.csv").exists() else None
depB = pd.read_csv(DEPOSITED_TABLES / "master_phaseB.csv") if (DEPOSITED_TABLES / "master_phaseB.csv").exists() else None
for n in GROUP_SIZES:
    counts = pooled_counts_bins(n, "guarded", N_BINS)
    tot = np.sum(counts, axis=0) if counts else None
    res = potential_from_counts(tot) if tot is not None else None
    tot_turns = sum(len(r["turns"]) for r in DATA[n])
    tot_time = sum(r["duration_s"] for r in DATA[n])
    Gamma = tot_turns / tot_time
    row = dict(group_size=n, n_exp=len(DATA[n]), total_time_s=tot_time,
               n_turns=tot_turns, Gamma_meas=Gamma,
               E_b_guarded_recomp=res["E_b"] if res else np.nan,
               stable_frames=int(tot.sum()) if tot is not None else 0)
    if depA is not None:
        d = depA[depA.group_size == n]
        if len(d):
            row["E_b_deposited"] = float(d["E_b"].iloc[0])
    if depB is not None:
        d = depB[depB.group_size == n]
        if len(d):
            row["n_turns_deposited"] = int(d["n_turns"].iloc[0])
            row["total_time_deposited"] = float(d["total_time_s"].iloc[0])
    val_rows.append(row)
val_df = pd.DataFrame(val_rows)
val_df.to_csv(TABLES_DIR / "revision_validation_vs_deposited.csv", index=False)
print(val_df.to_string(index=False))
print("\nNOTE: the deposited tables were produced from cached kinematics that are")
print("      not part of this workspace; the Dryad deposit contains 4/10/10/10/9/14")
print("      experiments for N=1/2/4/5/8/10. All revision numbers below are")
print("      recomputed from the raw Dryad data with the original conventions.")

# ----------------------------------------------------------------------------
# PART 3 — R2: P(omega) from ALL frames (primary) vs turn-excluded (guarded)
# ----------------------------------------------------------------------------
print("\n" + "=" * 78)
print("PART 3 — R2: barrier from ALL frames vs turn-excluded (guarded)")
print("=" * 78)

N_BOOT = 1000
results_A = {}
potentials_npz = {}
for variant in ("allframes", "guarded"):
    rows = []
    for n in ALL_N:
        counts_list = pooled_counts_bins(n, variant, N_BINS)
        if not counts_list:
            continue
        tot = np.sum(counts_list, axis=0)
        res = potential_from_counts(tot)
        potentials_npz[(variant, n)] = (res["centers"], res["V"], res["pdf"])
        # bootstrap over experiments
        m = len(counts_list)
        boots = []
        for _ in range(N_BOOT):
            idx = RNG.integers(0, m, m)
            bt = np.sum([counts_list[i] for i in idx], axis=0)
            boots.append(potential_from_counts(bt)["E_b"])
        boots = np.asarray(boots, float)
        boots = boots[np.isfinite(boots)]
        ci = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) \
             if len(boots) > 100 else (np.nan, np.nan)
        rows.append(dict(variant=variant, group_size=n, E_b=res["E_b"],
                         E_b_ci_lo=ci[0], E_b_ci_hi=ci[1],
                         omega_well=res["omega_well"], Vpp_well=res["Vpp_well"],
                         Vpp_barrier=res["Vpp_barrier"],
                         n_samples=int(tot.sum()), n_exp=m))
        print(f"  [{variant:9s}] N={n:2d}: E_b={res['E_b']:.3f} [{ci[0]:.3f},{ci[1]:.3f}]  "
              f"n={int(tot.sum()):,} frames ({m} exps)")
    results_A[variant] = pd.DataFrame(rows)

df_A_all = results_A["allframes"]
df_A_gua = results_A["guarded"]
df_A_all.to_csv(TABLES_DIR / "revision_phaseA_allframes.csv", index=False)
df_A_gua.to_csv(TABLES_DIR / "revision_phaseA_guarded.csv", index=False)

npz_path = TABLES_DIR / "revision_potentials.npz"
save_dict = {}
for (variant, n), (c, V, p) in potentials_npz.items():
    tag = f"{variant}_{n}"
    save_dict[f"{tag}_centers"] = c
    save_dict[f"{tag}_V"] = V
    save_dict[f"{tag}_pdf"] = p
np.savez_compressed(npz_path, **save_dict)

# E_b vs ln N regressions
print("\n--- E_b(ln N) regressions ---")
reg_rows = []
for label, df_, ns in [
        ("allframes_2_10", df_A_all, GROUP_SIZES),
        ("allframes_1_10", df_A_all, ALL_N),
        ("guarded_2_10", df_A_gua, GROUP_SIZES)]:
    d = df_[df_.group_size.isin(ns)]
    lr = linregress(np.log(d["group_size"].values), d["E_b"].values)
    reg_rows.append(dict(fit=label, slope=lr.slope, intercept=lr.intercept,
                         r2=lr.rvalue**2, p_value=lr.pvalue, n_points=len(d)))
    print(f"  {label}: E_b = {lr.slope:.3f} ln N + {lr.intercept:.3f}  "
          f"(R2={lr.rvalue**2:.3f}, p={lr.pvalue:.4f})")
pd.DataFrame(reg_rows).to_csv(TABLES_DIR / "revision_phaseJ_Eb_regression.csv", index=False)

# ----------------------------------------------------------------------------
# PART 4 — Measured rates + R12: N=20 timing-only analysis
# ----------------------------------------------------------------------------
print("\n" + "=" * 78)
print("PART 4 — Measured rates; N=20 timing analysis (R12)")
print("=" * 78)

rate_rows = []
for n in ALL_N:
    tot_turns = sum(len(r["turns"]) for r in DATA[n])
    tot_time = sum(r["duration_s"] for r in DATA[n])
    rate_rows.append(dict(group_size=n, n_exp=len(DATA[n]),
                          n_turns=tot_turns, total_time_s=tot_time,
                          Gamma_meas=tot_turns / tot_time))
    print(f"  N={n:2d}: {tot_turns} turns / {tot_time/60:.1f} min = "
          f"{tot_turns/tot_time:.5f} /s")

# N=20 from timing data
with zipfile.ZipFile(DATA_DIR / "20.zip") as zf:
    with zf.open("20/durations_coll_turns.csv") as f:
        dur_df = pd.read_csv(f)
dur_df["Start"] = pd.to_numeric(dur_df["Start"], errors="coerce")
dur_df["End"] = pd.to_numeric(dur_df["End"], errors="coerce")
valid = dur_df.dropna(subset=["Start", "End"])
counts20 = valid.groupby("ExpID").size()
all_exp20 = dur_df["ExpID"].unique()
total_t20, total_n20 = 0.0, 0
n20_interv, n20_durations = [], []
for exp_id in all_exp20:
    sub = dur_df[dur_df["ExpID"] == exp_id].sort_values("Start")
    nv = sub.dropna(subset=["Start"])
    n = int(len(nv))
    last = sub["End"].max()
    dur_s = max(float(last) / FPS, 3600.0) if np.isfinite(last) else 3600.0
    total_t20 += dur_s
    total_n20 += n
    if n >= 2:
        starts = np.sort(nv["Start"].values) / FPS
        iv = np.diff(starts)
        iv = iv[(iv > 15.0) & (iv < dur_s)]
        n20_interv.extend(iv.tolist())
    n20_durations.extend(((sub["End"] - sub["Start"]).dropna() / FPS).tolist())
Gamma_20 = total_n20 / total_t20
pois_lo = max(0, total_n20 - 1.96 * np.sqrt(total_n20)) / total_t20
pois_hi = (total_n20 + 1.96 * np.sqrt(total_n20)) / total_t20
print(f"\n  N=20 (timing only): {total_n20} collective U-turns / {total_t20/60:.0f} min "
      f"= {Gamma_20:.5f} /s  (Poisson 95% CI [{pois_lo:.5f}, {pois_hi:.5f}])")
n20_interv = np.asarray(n20_interv)
if len(n20_interv) >= 5:
    lam20 = 1.0 / np.mean(n20_interv)
    ks20, kp20 = stats.kstest(n20_interv, "expon", args=(0, 1.0 / lam20))
    print(f"  N=20 residence times (n={len(n20_interv)}): mean={np.mean(n20_interv):.1f} s, "
          f"KS vs exponential: D={ks20:.3f}, p={kp20:.4f}")
else:
    lam20, ks20, kp20 = np.nan, np.nan, np.nan
print(f"  N=20 U-turn duration: mean={np.mean(n20_durations):.1f} s "
      f"(sd {np.std(n20_durations):.1f}, n={len(n20_durations)})")

# ----------------------------------------------------------------------------
# PART 5 — Kramers fits (simple + full) for both variants; implied barriers
# ----------------------------------------------------------------------------
print("\n" + "=" * 78)
print("PART 5 — Kramers fits (all-frames primary, guarded sensitivity)")
print("=" * 78)

# gamma(N) from well autocorrelation (per-variant omega pools)
_gamma_cache = {}

def estimate_gamma(n, variant, vpp_well):
    if (n, variant) in _gamma_cache:
        return _gamma_cache[(n, variant)]
    guard = int(GUARD_S * FPS)
    taus = []
    for r in DATA[n]:
        om = r["omega"].astype(float)
        if variant == "guarded":
            mask = np.ones(len(om), dtype=bool)
            for on in r["turns"]:
                mask[max(0, on - guard):min(len(om), on + guard)] = False
            om = om[mask]
        well = om[np.abs(om) > 0.3]
        well = well[np.isfinite(well)]
        if len(well) < 200:
            continue
        max_lag = min(int(2.0 * FPS), len(well) // 2)
        if max_lag < 10:
            continue
        w = well - well.mean()
        n_fft = 1
        while n_fft < 2 * len(w):
            n_fft *= 2
        fft = np.fft.rfft(w, n_fft)
        acf = np.fft.irfft(fft * np.conj(fft), n_fft)[:max_lag]
        if acf[0] == 0:
            continue
        c = acf / acf[0]
        t = np.arange(len(c)) / FPS
        pos = np.where(c > 0.05)[0]
        if len(pos) < 10:
            continue
        log_c = np.log(np.clip(c[pos], 1e-3, 1.0))
        slope = np.polyfit(t[pos], log_c, 1)[0]
        if slope < 0:
            tau = -1.0 / slope
            if 0 < tau < 5.0:
                taus.append(tau)
    if not taus or not np.isfinite(vpp_well) or vpp_well <= 0:
        _gamma_cache[(n, variant)] = (np.nan, np.nan)
        return np.nan, np.nan
    tau_med = float(np.median(taus))
    out = (D_r * vpp_well * tau_med, tau_med)
    _gamma_cache[(n, variant)] = out
    return out

kramers_rows = []
metrics_rows = []
G0_fits = {}
for variant, dfA_ in [("allframes", df_A_all), ("guarded", df_A_gua)]:
    d = dfA_[dfA_.group_size.isin(GROUP_SIZES)].copy()
    d = d.merge(pd.DataFrame(rate_rows), on="group_size")
    # simple Kramers fit on N=2..10
    log_G0 = np.mean(np.log(d["Gamma_meas"].values) + d["E_b"].values)
    G0 = float(np.exp(log_G0))
    G0_fits[variant] = G0
    d["Gamma_pred_simple"] = G0 * np.exp(-d["E_b"].values)
    # gamma + full Kramers
    gammas, taus = {}, {}
    for n in GROUP_SIZES:
        vpp_w = d[d.group_size == n]["Vpp_well"].values[0]
        gammas[n], taus[n] = estimate_gamma(n, variant, vpp_w)
    med_gamma = np.nanmedian(list(gammas.values()))
    d["gamma"] = d["group_size"].map(gammas).fillna(med_gamma)
    d["Gamma_0_theo"] = np.sqrt(np.abs(d["Vpp_well"]) * np.abs(d["Vpp_barrier"])) / \
                       (2.0 * np.pi * d["gamma"])
    d["Gamma_pred_full"] = d["Gamma_0_theo"] * np.exp(-d["E_b"].values)
    y, p = d["Gamma_meas"].values, d["Gamma_pred_simple"].values
    pf = d["Gamma_pred_full"].values
    resid = np.log(y) - np.log(p)
    resid_f = np.log(y) - np.log(pf)
    ss_tot = np.sum((np.log(y) - np.mean(np.log(y)))**2)
    n_pts = len(y)
    def _metrics(pred, k_params):
        r = np.log(y) - np.log(pred)
        ll = -0.5 * n_pts * np.log(2 * np.pi * np.var(r)) - \
             0.5 * np.sum(r**2) / np.var(r)
        return dict(RMSE=float(np.sqrt(np.mean((y - pred)**2))),
                    MAE=float(np.mean(np.abs(y - pred))),
                    MAPE=float(np.mean(np.abs((y - pred) / y)) * 100),
                    R2_log=float(1 - np.sum(r**2) / ss_tot),
                    AIC=float(2 * k_params - 2 * ll),
                    BIC=float(k_params * np.log(n_pts) - 2 * ll))
    ms, mf = _metrics(p, 1), _metrics(pf, 0)
    print(f"\n  [{variant}] fitted Gamma_0 = {G0:.4f} /s")
    print(f"    simple : RMSE={ms['RMSE']:.5f} MAE={ms['MAE']:.5f} "
          f"MAPE={ms['MAPE']:.1f}% R2log={ms['R2_log']:.3f}")
    print(f"    full   : RMSE={mf['RMSE']:.5f} MAE={mf['MAE']:.5f} "
          f"MAPE={mf['MAPE']:.1f}% R2log={mf['R2_log']:.3f}")
    metrics_rows.append(dict(variant=variant, model="simple", Gamma_0_fit=G0, **ms))
    metrics_rows.append(dict(variant=variant, model="full", **mf))
    for _, row in d.iterrows():
        kramers_rows.append(dict(variant=variant, group_size=int(row.group_size),
                                 E_b=row.E_b, Gamma_meas=row.Gamma_meas,
                                 n_turns=int(row.n_turns),
                                 total_time_s=row.total_time_s,
                                 gamma=row.gamma, tau_well=taus.get(int(row.group_size), np.nan),
                                 Gamma_0_theo=row.Gamma_0_theo,
                                 Gamma_pred_simple=row.Gamma_pred_simple,
                                 Gamma_pred_full=row.Gamma_pred_full,
                                 rel_err_simple=(row.Gamma_pred_simple - row.Gamma_meas) / row.Gamma_meas))
    # N=1 and N=20 rows (out-of-sample, simple model)
    rr1 = next(r for r in rate_rows if r["group_size"] == 1)
    e1 = dfA_[dfA_.group_size == 1]
    if len(e1):
        Eb1 = float(e1["E_b"].iloc[0])
        kramers_rows.append(dict(variant=variant, group_size=1,
                                  E_b=Eb1, Gamma_meas=rr1["Gamma_meas"],
                                  n_turns=rr1["n_turns"],
                                  total_time_s=rr1["total_time_s"],
                                  gamma=np.nan, tau_well=np.nan,
                                  Gamma_0_theo=np.nan,
                                  Gamma_pred_simple=G0 * np.exp(-Eb1),
                                  Gamma_pred_full=np.nan,
                                  rel_err_simple=(G0 * np.exp(-Eb1) - rr1["Gamma_meas"]) / rr1["Gamma_meas"]))
    if variant == "allframes":
        kramers_rows.append(dict(variant=variant, group_size=20, E_b=np.nan,
                                 Gamma_meas=Gamma_20, n_turns=total_n20,
                                 total_time_s=total_t20, gamma=np.nan, tau_well=np.nan,
                                 Gamma_0_theo=np.nan, Gamma_pred_simple=np.nan,
                                 Gamma_pred_full=np.nan, rel_err_simple=np.nan))

df_kramers = pd.DataFrame(kramers_rows)
df_kramers.to_csv(TABLES_DIR / "revision_phaseB_kramers.csv", index=False)
pd.DataFrame(metrics_rows).to_csv(TABLES_DIR / "revision_kramers_metrics.csv", index=False)

# Gamma_0(N) bootstrap (both variants)
print("\n--- Gamma_0(N) = Gamma_meas * exp(E_b), with bootstrap CIs ---")
g0n_rows = []
for variant, dfA_ in [("allframes", df_A_all), ("guarded", df_A_gua)]:
    for n in ALL_N:
        dE = dfA_[dfA_.group_size == n]
        if not len(dE):
            continue
        rr = next(r for r in rate_rows if r["group_size"] == n)
        E_b = float(dE["E_b"].iloc[0])
        Gamma = rr["Gamma_meas"]
        counts_list = pooled_counts_bins(n, variant, N_BINS)
        turn_counts = [len(r["turns"]) for r in DATA[n]]
        turn_times = [r["duration_s"] for r in DATA[n]]
        m = len(counts_list)
        boots = []
        for _ in range(N_BOOT):
            idx = RNG.integers(0, m, m)
            bt = np.sum([counts_list[i] for i in idx], axis=0)
            eb = potential_from_counts(bt)["E_b"]
            t_idx = RNG.integers(0, len(turn_counts), len(turn_counts))
            nb = sum(turn_counts[i] for i in t_idx)
            tb = sum(turn_times[i] for i in t_idx)
            if tb > 0:
                boots.append((nb / tb) * np.exp(eb))
        boots = np.asarray(boots, float)
        boots = boots[np.isfinite(boots)]
        ci = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) \
             if len(boots) > 100 else (np.nan, np.nan)
        g0n_rows.append(dict(variant=variant, group_size=n,
                             Gamma_0=Gamma * np.exp(E_b),
                             Gamma_0_ci_lo=ci[0], Gamma_0_ci_hi=ci[1],
                             E_b=E_b, Gamma_meas=Gamma))
        print(f"  [{variant:9s}] N={n:2d}: Gamma_0(N) = {Gamma*np.exp(E_b):.4f} "
              f"[{ci[0]:.4f}, {ci[1]:.4f}]")
pd.DataFrame(g0n_rows).to_csv(TABLES_DIR / "revision_phaseC_Gamma0N.csv", index=False)

# Implied barriers E_b_implied = ln(Gamma_0_fit / Gamma_meas)
print("\n--- Implied (Kramers-inverted) barriers vs measured barriers ---")
imp_rows = []
for variant in ("allframes", "guarded"):
    G0 = G0_fits[variant]
    dfA_ = results_A[variant]
    for r in rate_rows:
        n = r["group_size"]
        dE = dfA_[dfA_.group_size == n]
        E_meas = float(dE["E_b"].iloc[0]) if len(dE) else np.nan
        E_imp = np.log(G0 / r["Gamma_meas"])
        imp_rows.append(dict(variant=variant, group_size=n,
                             E_b_measured=E_meas, E_b_implied=E_imp,
                             mismatch=E_imp - E_meas if np.isfinite(E_meas) else np.nan))
    E_imp20 = np.log(G0 / Gamma_20)
    imp_rows.append(dict(variant=variant, group_size=20, E_b_measured=np.nan,
                         E_b_implied=E_imp20,
                         E_b_implied_ci_lo=np.log(G0 / pois_hi),
                         E_b_implied_ci_hi=np.log(G0 / pois_lo), mismatch=np.nan))
    print(f"  [{variant}] N=20 implied barrier = {E_imp20:.2f} "
          f"[{np.log(G0/pois_hi):.2f}, {np.log(G0/pois_lo):.2f}] "
          f"(Kramers inversion with fitted Gamma_0)")
df_imp = pd.DataFrame(imp_rows)
df_imp.to_csv(TABLES_DIR / "revision_implied_barriers.csv", index=False)
print(df_imp.to_string(index=False))

# N=20 extrapolation table
ext_rows = []
for variant in ("allframes", "guarded"):
    dfA_ = results_A[variant]
    d = dfA_[dfA_.group_size.isin(GROUP_SIZES)]
    lr = linregress(np.log(d["group_size"].values), d["E_b"].values)
    Eb20 = lr.slope * np.log(20) + lr.intercept
    G20_pred = G0_fits[variant] * np.exp(-Eb20)
    Ns = np.array(GROUP_SIZES, float)
    Gams = np.array([r["Gamma_meas"] for r in rate_rows if r["group_size"] in GROUP_SIZES])
    pl = np.polyfit(np.log(Ns), np.log(Gams), 1)
    G20_pl = np.exp(pl[1]) * 20 ** pl[0]
    ext_rows.append(dict(variant=variant, slope=lr.slope, intercept=lr.intercept,
                         E_b20_pred=Eb20, Gamma20_kramers=G20_pred,
                         Gamma20_powerlaw=G20_pl,
                         ratio_measured_over_kramers=Gamma_20 / G20_pred,
                         ratio_measured_over_powerlaw=Gamma_20 / G20_pl))
    print(f"  [{variant}] E_b(20) extrapolated = {Eb20:.2f}; Kramers pred "
          f"{G20_pred:.2e} vs measured {Gamma_20:.2e} (ratio {Gamma_20/G20_pred:.2f})")
pd.DataFrame(ext_rows).to_csv(TABLES_DIR / "revision_phaseF_n20_extrapolation.csv", index=False)

# ----------------------------------------------------------------------------
# PART 6 — K(N) coupling, bootstrap CIs, permutation test
# ----------------------------------------------------------------------------
print("\n" + "=" * 78)
print("PART 6 — K(N) from polarization (all-frames + guarded), bootstrap + permutation")
print("=" * 78)

def pol_stats(n, variant):
    guard = int(GUARD_S * FPS)
    sums, cnts = [], []
    for r in DATA[n]:
        p = r["pol"].astype(float)
        if variant == "guarded":
            mask = np.ones(len(p), dtype=bool)
            for on in r["turns"]:
                mask[max(0, on - guard):min(len(p), on + guard)] = False
            p = p[mask]
        p = p[np.isfinite(p)]
        sums.append(p.sum()); cnts.append(len(p))
    return np.array(sums), np.array(cnts)

k_rows = []
for variant in ("allframes", "guarded"):
    K_vals = {}
    for n in GROUP_SIZES:
        sums, cnts = pol_stats(n, variant)
        P_mean = float(sums.sum() / cnts.sum())
        K = kuramoto_K_from_P(P_mean)
        K_vals[n] = K
        boots = []
        m = len(sums)
        for _ in range(N_BOOT):
            idx = RNG.integers(0, m, m)
            boots.append(kuramoto_K_from_P(float(sums[idx].sum() / cnts[idx].sum())))
        boots = np.array(boots)
        k_rows.append(dict(variant=variant, group_size=n, P=P_mean, K=K,
                           K_ci_lo=float(np.percentile(boots, 2.5)),
                           K_ci_hi=float(np.percentile(boots, 97.5))))
    print(f"  [{variant}] K(N): " +
          ", ".join(f"N={n}:{K_vals[n]:.1f}" for n in GROUP_SIZES))

    # permutation test for non-monotonicity
    K_obs = np.array([K_vals[g] for g in GROUP_SIZES])
    peak_i = int(np.argmax(K_obs))
    drop = K_obs[peak_i] - (K_obs[peak_i + 1] if peak_i < len(K_obs) - 1 else 0)
    def isotonic(y):
        y = np.array(y, float); x = y.copy(); w = np.ones(len(y))
        while True:
            viol = False
            for i in range(len(y) - 1):
                if x[i] > x[i + 1]:
                    sw = w[i] + w[i + 1]
                    x[i] = (w[i] * x[i] + w[i + 1] * x[i + 1]) / sw
                    x[i + 1] = x[i]; w[i] = sw; w[i + 1] = sw; viol = True
            if not viol:
                break
        return x
    K_iso = isotonic(K_obs)
    residuals = K_obs - K_iso
    n_perm = 10000
    hits = 0
    for _ in range(n_perm):
        K_perm = K_iso + residuals[RNG.permutation(len(residuals))]
        pi_ = int(np.argmax(K_perm))
        if 0 < pi_ < len(K_perm) - 1:
            if K_perm[pi_] - K_perm[pi_ + 1] >= drop:
                hits += 1
    p_perm = hits / n_perm
    print(f"  [{variant}] K peak at N={GROUP_SIZES[peak_i]}, drop={drop:.2f}, "
          f"permutation p={p_perm:.4f}")
    pd.DataFrame([dict(variant=variant, peak_N=GROUP_SIZES[peak_i], drop=drop,
                       p_value=p_perm, n_permutations=n_perm)]).to_csv(
        TABLES_DIR / f"revision_phaseK_permutation_{variant}.csv", index=False)
pd.DataFrame(k_rows).to_csv(TABLES_DIR / "revision_phaseE_K_bootstrap.csv", index=False)

# ----------------------------------------------------------------------------
# PART 7 — R7: ABM ensembles (20 seeds), minimal + constructive
# ----------------------------------------------------------------------------
print("\n" + "=" * 78)
print("PART 7 — R7: ABM ensembles (20 seeds per setting)")
print("=" * 78)

N_SEEDS = 20
# K_eff from all-frames polarization
K_eff_all = {}
for n in GROUP_SIZES:
    s, c = pol_stats(n, "allframes")
    K_eff_all[n] = kuramoto_K_from_P(float(s.sum() / c.sum()))
print(f"  K_eff (all-frames): {K_eff_all}")

rep_series = {}
abm_rows = []
t_abm = time.time()
run_counter = 0

def run_setting(model, alpha, n, K_eff, D_r_base, beta, speed_dep):
    """Run the 20-seed ensemble for one parameter setting; fresh independent
    RNG stream per (setting, seed)."""
    global run_counter
    setting_id = run_counter
    run_counter += 1
    for seed_i in range(N_SEEDS):
        rng = np.random.default_rng(setting_id * 100000 + 7919 + seed_i)
        r = simulate_ring_kuramoto(
            n, K_eff, D_r_base, duration_s=300.0,
            speed_dependent_noise=speed_dep, noise_reduction_factor=alpha,
            beta_bistability=beta, rng=rng)
        abm_rows.append(dict(model=model, alpha=alpha, seed=seed_i,
                             group_size=n, E_b_sim=r["E_b"], P_sim=r["P"],
                             Gamma_sim=r["Gamma"], n_turns=r["n_turns"]))
        if seed_i == 0 and n in (2, 8):
            if model == "minimal":
                rep_series[f"abm_minimal_n{n}"] = r["omegas"]
            elif model == "constructive" and alpha in (0.0, 0.9):
                rep_series[f"abm_constructive_n{n}_a{int(alpha*10)}"] = r["omegas"]

# minimal model (alignment + noise only, data-inferred K and D_r)
for n in GROUP_SIZES:
    run_setting("minimal", np.nan, n, K_eff_all[n], D_r, 0.0, False)
    print(f"    minimal N={n} done ({time.time()-t_abm:.0f}s)")

# constructive model (bistability + speed-dependent noise), N=1 included as control
for alpha in [0.0, 0.3, 0.5, 0.7, 0.9]:
    for n in ALL_N:
        run_setting("constructive", alpha, n, K_eff_all.get(n, 0.0), 2.0, 3.0,
                    alpha > 0)
    print(f"    constructive alpha={alpha} done ({time.time()-t_abm:.0f}s)")

df_abm = pd.DataFrame(abm_rows)
df_abm.to_csv(TABLES_DIR / "revision_phaseG_abm_runs.csv", index=False)

summ_rows = []
for (model, alpha, n), g in df_abm.groupby(["model", "alpha", "group_size"],
                                           dropna=False):
    eb = g["E_b_sim"].values
    summ_rows.append(dict(model=model, alpha=alpha, group_size=n,
                          E_b_mean=float(np.mean(eb)),
                          E_b_sd=float(np.std(eb)),
                          E_b_ci_lo=float(np.percentile(eb, 2.5)),
                          E_b_ci_hi=float(np.percentile(eb, 97.5)),
                          P_mean=float(np.mean(g["P_sim"].values)),
                          Gamma_mean=float(np.mean(g["Gamma_sim"].values)),
                          turns_mean=float(np.mean(g["n_turns"].values)),
                          turns_sd=float(np.std(g["n_turns"].values)),
                          n_seeds=len(g)))
df_abm_summ = pd.DataFrame(summ_rows)
df_abm_summ.to_csv(TABLES_DIR / "revision_phaseG_abm_summary.csv", index=False)
print("\n  Minimal model (mean over seeds):")
print(df_abm_summ[df_abm_summ.model == "minimal"].to_string(index=False))
print("\n  Constructive model (mean over seeds):")
print(df_abm_summ[df_abm_summ.model == "constructive"].to_string(index=False))

# ----------------------------------------------------------------------------
# PART 8 — Residence-time distributions (incl. N=1 and N=20)
# ----------------------------------------------------------------------------
print("\n" + "=" * 78)
print("PART 8 — Residence-time KS tests (N=1..10 trajectories + N=20 timing)")
print("=" * 78)

res_rows = []
for n in ALL_N:
    intervals = []
    for r in DATA[n]:
        if len(r["turns"]) < 2:
            continue
        tt = np.array(r["turns"]) / FPS
        iv = np.diff(tt)
        iv = iv[(iv > 15.0) & (iv < r["duration_s"])]
        intervals.extend(iv.tolist())
    intervals = np.asarray(intervals)
    if len(intervals) < 5:
        print(f"  N={n:2d}: only {len(intervals)} intervals — insufficient")
        continue
    lam = 1.0 / np.mean(intervals)
    ks, kp = stats.kstest(intervals, "expon", args=(0, 1.0 / lam))
    shape, loc, scale = stats.lognorm.fit(intervals, floc=0)
    ks_ln, kp_ln = stats.kstest(intervals, "lognorm", args=(shape, loc, scale))
    tau_dead = float(np.min(intervals))
    lam_ren = 1.0 / (np.mean(intervals) - tau_dead)
    ks_ren, kp_ren = stats.kstest(intervals, "expon", args=(tau_dead, 1.0 / lam_ren))
    gsh, glo, gsc = stats.gamma.fit(intervals, floc=0)
    ks_g, kp_g = stats.kstest(intervals, "gamma", args=(gsh, glo, gsc))
    res_rows.append(dict(group_size=n, n_intervals=len(intervals),
                         mean_residence=float(np.mean(intervals)),
                         lambda_mle=lam, ks_stat=ks, ks_pvalue=kp,
                         ks_pvalue_lognorm=kp_ln,
                         ks_pvalue_renewal=kp_ren, gamma_shape=gsh,
                         gamma_ks_pvalue=kp_g,
                         exponential="EXPONENTIAL" if kp > 0.05 else "NOT exponential"))
    print(f"  N={n:2d}: n={len(intervals)}, mean={np.mean(intervals):.1f}s, "
          f"KS(exp) D={ks:.3f} p={kp:.2e}; KS(lognorm) p={kp_ln:.2e}; "
          f"KS(renewal) p={kp_ren:.2e}; KS(gamma) p={kp_g:.2e} shape={gsh:.2f}")
if len(n20_interv) >= 5:
    res_rows.append(dict(group_size=20, n_intervals=len(n20_interv),
                         mean_residence=float(np.mean(n20_interv)),
                         lambda_mle=lam20, ks_stat=ks20, ks_pvalue=kp20,
                         ks_pvalue_lognorm=np.nan, ks_pvalue_renewal=np.nan,
                         gamma_shape=np.nan, gamma_ks_pvalue=np.nan,
                         exponential="EXPONENTIAL" if kp20 > 0.05 else "NOT exponential"))
pd.DataFrame(res_rows).to_csv(TABLES_DIR / "revision_phaseH_residence.csv", index=False)

# ----------------------------------------------------------------------------
# PART 9 — Turn-detection threshold sensitivity (recomputed)
# ----------------------------------------------------------------------------
print("\n" + "=" * 78)
print("PART 9 — Turn-detection threshold sensitivity")
print("=" * 78)

thr_rows = []
for n in ALL_N:
    tot_turns = sum(len(r["turns"]) for r in DATA[n])
    tot_time = sum(r["duration_s"] for r in DATA[n])
    thr_rows.append(dict(sweep="baseline", param="baseline", value=0, group_size=n,
                        Gamma=tot_turns / tot_time, n_turns=tot_turns, rel_change=0.0))
for sweep, param, vals, kw in [
        ("dead_s", "dead_s", [10.0, 15.0, 20.0, 25.0], dict(dead_s=None)),
        ("plateau", "min_plateau_s", [1.0, 1.5, 2.0, 2.5], dict(min_plateau_s=None)),
        ("gap", "max_gap_s", [5.0, 8.0, 12.0, 16.0], dict(max_gap_s=None))]:
    for v in vals:
        for n in ALL_N:
            tt = 0
            for r in DATA[n]:
                kw2 = {k: v for k in kw}
                tt += len(detect_turns_simple(r["omega"], **kw2))
            base = [x for x in thr_rows if x["sweep"] == "baseline"
                    and x["group_size"] == n][0]["Gamma"]
            Gamma = tt / sum(r["duration_s"] for r in DATA[n])
            thr_rows.append(dict(sweep=sweep, param=param, value=v, group_size=n,
                                 Gamma=Gamma, n_turns=tt,
                                 rel_change=(Gamma - base) / base if base > 0 else np.nan))
    print(f"  sweep {sweep} done")
df_thr = pd.DataFrame(thr_rows)
df_thr.to_csv(TABLES_DIR / "revision_phaseI_threshold.csv", index=False)
for n in ALL_N:
    sub = df_thr[(df_thr.group_size == n) & (df_thr.sweep != "baseline")]
    cv = np.std(sub["Gamma"].values) / np.mean(sub["Gamma"].values)
    print(f"  N={n:2d}: CV(Gamma) across sweeps = {cv:.3f}")

# ----------------------------------------------------------------------------
# PART 10 — Prefactor uncertainty (D_r bootstrap) + alternative T_eff
# ----------------------------------------------------------------------------
print("\n" + "=" * 78)
print("PART 10 — D_r bootstrap -> prefactor uncertainty; alternative T_eff")
print("=" * 78)

D_r_arr = np.array(D_r_vals)
D_r_boots = np.array([np.median(D_r_arr[RNG.integers(0, len(D_r_arr), len(D_r_arr))])
                      for _ in range(1000)])
print(f"  D_r per experiment: {[f'{x:.4f}' for x in D_r_vals]}")
print(f"  D_r bootstrap 95% CI: [{np.percentile(D_r_boots, 2.5):.4f}, "
      f"{np.percentile(D_r_boots, 97.5):.4f}]")

pref_rows = []
for variant, dfA_ in [("allframes", df_A_all), ("guarded", df_A_gua)]:
    for n in GROUP_SIZES:
        dE = dfA_[dfA_.group_size == n]
        if not len(dE):
            continue
        vpp_w = float(dE["Vpp_well"].iloc[0])
        vpp_b = float(dE["Vpp_barrier"].iloc[0])
        gam, tau = estimate_gamma(n, variant, vpp_w)
        if not (np.isfinite(vpp_w) and np.isfinite(vpp_b) and np.isfinite(tau)):
            pref_rows.append(dict(variant=variant, group_size=n,
                                  G0_theo_point=np.nan, G0_theo_ci_lo=np.nan,
                                  G0_theo_ci_hi=np.nan))
            continue
        g0_boots = np.sqrt(abs(vpp_w) * abs(vpp_b)) / (2 * np.pi * D_r_boots * vpp_w * tau)
        pref_rows.append(dict(variant=variant, group_size=n,
                              G0_theo_point=float(np.median(g0_boots)),
                              G0_theo_ci_lo=float(np.percentile(g0_boots, 2.5)),
                              G0_theo_ci_hi=float(np.percentile(g0_boots, 97.5))))
        print(f"  [{variant}] N={n:2d}: G0_theo = {np.median(g0_boots):.4f} "
              f"[{np.percentile(g0_boots, 2.5):.4f}, {np.percentile(g0_boots, 97.5):.4f}]")
pd.DataFrame(pref_rows).to_csv(TABLES_DIR / "revision_phaseJ_prefactor_uncertainty.csv",
                               index=False)

teff_rows = []
for variant, dfA_ in [("allframes", df_A_all), ("guarded", df_A_gua)]:
    for n in GROUP_SIZES:
        dE = dfA_[dfA_.group_size == n]
        vpp_w = float(dE["Vpp_well"].iloc[0]) if len(dE) else np.nan
        gam, tau = estimate_gamma(n, variant, vpp_w)
        if not np.isfinite(gam):
            teff_rows.append(dict(variant=variant, group_size=n, T_eff_alt=np.nan,
                                  T_eff_Dr=D_r, ratio=np.nan))
            continue
        guard = int(GUARD_S * FPS)
        domega_sq = []
        for r in DATA[n]:
            om = r["omega"].astype(float)
            if variant == "guarded":
                mask = np.ones(len(om), dtype=bool)
                for on in r["turns"]:
                    mask[max(0, on - guard):min(len(om), on + guard)] = False
                om = om[mask]
            dom = np.diff(om)
            dom = dom[np.isfinite(dom)]
            domega_sq.extend((dom**2).tolist())
        msd = float(np.mean(domega_sq)) if domega_sq else np.nan
        T_alt = msd * gam / (2 * DT)
        teff_rows.append(dict(variant=variant, group_size=n, T_eff_alt=T_alt,
                              T_eff_Dr=D_r, ratio=T_alt / D_r))
        print(f"  [{variant}] N={n:2d}: T_eff(omega-diff)={T_alt:.3f}, "
              f"D_r={D_r:.3f}, ratio={T_alt/D_r:.2f}")
pd.DataFrame(teff_rows).to_csv(TABLES_DIR / "revision_phaseL_Teff.csv", index=False)

# ----------------------------------------------------------------------------
# PART 11 — Robustness of the all-frames barrier (bins, KDE bw, sigma, split, LOO)
# ----------------------------------------------------------------------------
print("\n" + "=" * 78)
print("PART 11 — Robustness (all-frames primary): bins / KDE / sigma / split / LOO")
print("=" * 78)

rob_rows = []
for n in ALL_N:
    for nb in [60, 80, 100, 120, 160, 200]:
        cl = pooled_counts_bins(n, "allframes", nb)
        res = potential_from_counts(np.sum(cl, axis=0), n_bins=nb)
        rob_rows.append(dict(test="bins", group_size=n, param=nb, E_b=res["E_b"]))
    for sig in [0.5, 1.0, 2.0, 3.0, 5.0]:
        cl = pooled_counts_bins(n, "allframes", N_BINS)
        res = potential_from_counts(np.sum(cl, axis=0), smooth_sigma=sig)
        rob_rows.append(dict(test="sigma", group_size=n, param=sig, E_b=res["E_b"]))
df_rob = pd.DataFrame(rob_rows)
df_rob.to_csv(TABLES_DIR / "revision_phaseD_bins_sigma.csv", index=False)
for test in ("bins", "sigma"):
    for n in ALL_N:
        sub = df_rob[(df_rob.test == test) & (df_rob.group_size == n)]
        if len(sub):
            e = sub["E_b"].values
            print(f"  [{test}] N={n:2d}: E_b range [{e.min():.3f}, {e.max():.3f}], "
                  f"CV={np.std(e)/np.mean(e):.3f}")

# KDE bandwidth sensitivity (pooled samples)
kde_rows = []
for n in ALL_N:
    om_pool = []
    for r in DATA[n]:
        om = r["omega"]
        om = om[np.isfinite(om) & (np.abs(om) < OMEGA_MAX)]
        if len(om) > 100:
            om_pool.append(om)
    if not om_pool:
        continue
    om_all = np.concatenate(om_pool).astype(float)
    for bw in [0.08, 0.10, 0.15, 0.20, 0.30]:
        res = reconstruct_potential_kde(om_all, bw=bw)
        if res:
            kde_rows.append(dict(group_size=n, bw=bw, E_b=res["E_b"]))
df_kde = pd.DataFrame(kde_rows)
df_kde.to_csv(TABLES_DIR / "revision_phaseD_kde.csv", index=False)
for n in ALL_N:
    sub = df_kde[df_kde.group_size == n]
    if len(sub):
        e = sub["E_b"].values
        print(f"  [kde] N={n:2d}: E_b range [{e.min():.3f}, {e.max():.3f}], "
              f"CV={np.std(e)/np.mean(e):.3f}")

# split-half + LOO (all-frames, histogram trick)
split_rows, loo_rows = [], []
for n in ALL_N:
    cl = pooled_counts_bins(n, "allframes", N_BINS)
    m = len(cl)
    if m < 4:
        continue
    diffs = []
    for _ in range(200):
        idx = RNG.permutation(m)
        h = m // 2
        e1 = potential_from_counts(np.sum([cl[i] for i in idx[:h]], axis=0))["E_b"]
        e2 = potential_from_counts(np.sum([cl[i] for i in idx[h:]], axis=0))["E_b"]
        diffs.append(abs(e1 - e2))
    split_rows.append(dict(group_size=n, diff_mean=float(np.mean(diffs)),
                           diff_sd=float(np.std(diffs)),
                           diff_max=float(np.max(diffs))))
    ebs = []
    for i in range(m):
        ebs.append(potential_from_counts(
            np.sum([cl[j] for j in range(m) if j != i], axis=0))["E_b"])
    loo_rows.append(dict(group_size=n, E_b_loo_mean=float(np.mean(ebs)),
                         E_b_loo_std=float(np.std(ebs)),
                         E_b_loo_min=float(np.min(ebs)),
                         E_b_loo_max=float(np.max(ebs))))
pd.DataFrame(split_rows).to_csv(TABLES_DIR / "revision_phaseD_split.csv", index=False)
pd.DataFrame(loo_rows).to_csv(TABLES_DIR / "revision_phaseD_loo.csv", index=False)
print(f"  split-half max |diff| = {max(r['diff_max'] for r in split_rows):.3f}; "
      f"LOO max std = {max(r['E_b_loo_std'] for r in loo_rows):.3f}")

# ----------------------------------------------------------------------------
# PART 12 — R3: time-series export for figures
# ----------------------------------------------------------------------------
print("\n" + "=" * 78)
print("PART 12 — R3: omega(t) time-series export (experiments + ABM)")
print("=" * 78)

ts_save = {}
for n in [1, 2, 5, 10]:
    exps = DATA[n]
    tcounts = [len(r["turns"]) for r in exps]
    med = np.median(tcounts)
    best = min(range(len(exps)), key=lambda i: abs(tcounts[i] - med))
    r = exps[best]
    key = f"exp_n{n}"
    ts_save[f"{key}_t"] = (np.arange(len(r["omega"])) / FPS).astype(np.float32)
    ts_save[f"{key}_omega"] = r["omega"]
    ts_save[f"{key}_turns"] = np.array(r["turns"], dtype=np.float32) / FPS
    print(f"  N={n:2d}: representative experiment {r['exp_id']} "
          f"({len(r['turns'])} turns, {r['duration_s']/60:.0f} min)")
for k, v in rep_series.items():
    ts_save[f"{k}_omega"] = v.astype(np.float32)
    ts_save[f"{k}_t"] = (np.arange(len(v)) / FPS).astype(np.float32)
np.savez_compressed(TABLES_DIR / "revision_timeseries.npz", **ts_save)

# ----------------------------------------------------------------------------
# Data summary + final report
# ----------------------------------------------------------------------------
print("\n" + "=" * 78)
print("SUMMARY")
print("=" * 78)

summary_rows = []
for r in rate_rows:
    n = r["group_size"]
    dA = df_A_all[df_A_all.group_size == n]
    summary_rows.append(dict(group_size=n, n_exp=r["n_exp"],
                             total_min=r["total_time_s"] / 60,
                             n_turns=r["n_turns"], Gamma_meas=r["Gamma_meas"],
                             E_b_allframes=float(dA["E_b"].iloc[0]) if len(dA) else np.nan,
                             E_b_allframes_ci_lo=float(dA["E_b_ci_lo"].iloc[0]) if len(dA) else np.nan,
                             E_b_allframes_ci_hi=float(dA["E_b_ci_hi"].iloc[0]) if len(dA) else np.nan))
summary_rows.append(dict(group_size=20, n_exp=len(all_exp20),
                         total_min=total_t20 / 60, n_turns=total_n20,
                         Gamma_meas=Gamma_20, E_b_allframes=np.nan,
                         E_b_allframes_ci_lo=np.nan, E_b_allframes_ci_hi=np.nan))
df_sum = pd.DataFrame(summary_rows)
df_sum.to_csv(TABLES_DIR / "revision_data_summary.csv", index=False)
print(df_sum.to_string(index=False))

elapsed = time.time() - t_start_all
print(f"\nTotal revision analysis time: {elapsed:.0f}s ({elapsed/60:.1f} min)")
print("=" * 78)
print("REVISION ANALYSIS COMPLETE — outputs in results/revision_r1/")
print("=" * 78)
