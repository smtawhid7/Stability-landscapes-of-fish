"""
Shared helpers: I/O, circular statistics, bootstrap CI.
"""
from __future__ import annotations
import numpy as np
from pathlib import Path
from config import INTERMEDIATE_DIR, META_FILE, FPS


def load_metadata():
    import pandas as pd
    return pd.read_csv(META_FILE)


def list_experiments(group_size: int):
    return sorted(INTERMEDIATE_DIR.glob(f"exp*{group_size}H*_kin.npz"))


def load_kinematics(exp_id: str):
    f = INTERMEDIATE_DIR / f"{exp_id}_kin.npz"
    return np.load(f) if f.exists() else None


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def circular_mean(angles, axis=-1):
    return np.arctan2(np.nanmean(np.sin(angles), axis=axis),
                      np.nanmean(np.cos(angles), axis=axis))


def polarization(angles, axis=-1):
    s = np.nanmean(np.sin(angles), axis=axis)
    c = np.nanmean(np.cos(angles), axis=axis)
    return np.sqrt(s**2 + c**2)


def angular_diff(a, b):
    return wrap(a - b)


def compute_group_omega(kin: dict, smooth_s: float = 2.0) -> np.ndarray:
    """Group angular velocity (rad/s) from unwrapped group heading."""
    gh = kin.get("group_heading")
    if gh is None:
        # compute from individual headings
        H = kin["heading"]
        gh = circular_mean(H, axis=1)
    gh_u = np.unwrap(gh)
    omega = np.gradient(gh_u, 1.0 / FPS)
    if smooth_s > 0:
        w = max(1, int(smooth_s * FPS))
        if w > 1 and len(omega) > w:
            kernel = np.ones(w) / w
            omega = np.convolve(omega, kernel, mode="same")
    return omega


def detect_turns_simple(gp, heading, omega=None, dead_s=15.0,
                        min_plateau_s=1.5, max_gap_s=8.0):
    """
    Detect direction reversals from sign changes of group angular velocity.
    Returns list of turn-center frame indices.

    Parameters
    ----------
    dead_s : float
        Refractory period in seconds (minimum gap between detected turns).
    min_plateau_s : float
        Minimum duration of a sign-persistent plateau to count as a stable epoch.
    max_gap_s : float
        Maximum gap (in seconds) between opposite-sign plateaus to count as a reversal.
    """
    if omega is None:
        omega = compute_group_omega(dict(heading=heading))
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
    # pair opposite signs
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


def bootstrap_ci(values, statistic=np.mean, n_boot=2000, alpha=0.05, rng=None):
    rng = rng or np.random.default_rng(42)
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return np.nan, np.nan
    boots = np.empty(n_boot)
    n = len(values)
    for b in range(n_boot):
        boots[b] = statistic(values[rng.integers(0, n, n)])
    lo = np.percentile(boots, 100 * alpha / 2)
    hi = np.percentile(boots, 100 * (1 - alpha / 2))
    return float(lo), float(hi)


def kuramoto_K_from_P(P: float) -> float:
    """
    Invert P = A_1(K) = I_1(K) / I_0(K) for the Kuramoto model.
    Uses a rational approximation accurate to ~1% for P in [0.3, 0.99].
    """
    from scipy.special import i0, i1
    P = max(0.001, min(0.999, P))
    # For large K, A_1(K) ≈ 1 - 1/(2K) - 3/(8K^2)
    # For small K, A_1(K) ≈ K/2
    # Use Newton-Raphson starting from approximate guess
    K = 2.0 * P / (1.0 - P * P)  # good initial guess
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
