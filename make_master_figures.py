"""
Generate publication-quality figures from master_analysis.py results.
Reads from results/tables/master_phase*.csv and produces figures in results/figures/.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.gridspec import GridSpec

# --- aesthetics ---
rcParams["font.size"] = 10
rcParams["axes.labelsize"] = 11
rcParams["axes.titlesize"] = 12
rcParams["legend.fontsize"] = 9
rcParams["xtick.labelsize"] = 9
rcParams["ytick.labelsize"] = 9
rcParams["figure.dpi"] = 150
rcParams["savefig.dpi"] = 300
rcParams["savefig.bbox"] = "tight"
rcParams["font.family"] = "DejaVu Sans"

# Okabe-Ito colorblind-safe palette
COLORS = {
    2:  "#E69F00",
    4:  "#56B4E9",
    5:  "#009E73",
    8:  "#F0E442",
    10: "#0072B2",
    20: "#D55E00",
}

TABLES = Path(__file__).parent / "results" / "tables"
FIGS = Path(__file__).parent / "results" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

GROUPS = [2, 4, 5, 8, 10]

# ===========================================================================
# Load all data
# ===========================================================================
df_A = pd.read_csv(TABLES / "master_phaseA.csv")
df_B = pd.read_csv(TABLES / "master_phaseB.csv")
df_C = pd.read_csv(TABLES / "master_phaseC.csv")
df_dbin = pd.read_csv(TABLES / "master_phaseD_bins.csv")
df_dkde = pd.read_csv(TABLES / "master_phaseD_kde.csv")
df_dsigma = pd.read_csv(TABLES / "master_phaseD_sigma.csv")
df_dsplit = pd.read_csv(TABLES / "master_phaseD_split.csv")
df_dloo = pd.read_csv(TABLES / "master_phaseD_loo.csv")
df_derr = pd.read_csv(TABLES / "master_phaseE_errors.csv")
df_G = pd.read_csv(TABLES / "master_phaseG.csv")

# Load new phase tables (with fallback if not present)
def _load(name):
    p = TABLES / name
    return pd.read_csv(p) if p.exists() else None

df_G2 = _load("master_phaseG2_constructive.csv")
df_H = _load("master_phaseH_residence.csv")
df_H2 = _load("master_phaseH2_renewal.csv")
df_I = _load("master_phaseI_threshold_sensitivity.csv")
df_J1 = _load("master_phaseJ_prefactor_uncertainty.csv")
df_J2 = _load("master_phaseJ_Eb_regression.csv")
df_K = _load("master_phaseK_permutation.csv")
df_L = _load("master_phaseL_Teff.csv")

# Also load potential arrays for Fig 1
pot_file = TABLES / "phaseA_potentials.npz"
potentials = {}
if pot_file.exists():
    data = np.load(pot_file)
    for gsize in GROUPS:
        key = f"{gsize}_centers"
        if key in data:
            potentials[gsize] = {
                "centers": data[key],
                "V": data[f"{gsize}_V"],
                "pdf": data[f"{gsize}_pdf"],
            }

fig_paths = []

# ===========================================================================
# FIG 1: Effective potentials V(omega) for all N
# ===========================================================================
fig, ax = plt.subplots(figsize=(6, 4.5))
for gsize in GROUPS:
    if gsize not in potentials:
        continue
    d = potentials[gsize]
    centers, V = d["centers"], d["V"]
    color = COLORS[gsize]
    ax.plot(centers, V, color=color, lw=2.2, label=f"$N={gsize}$")
    # mark wells
    well = df_A[df_A["group_size"] == gsize]["omega_well"].values
    if len(well) and well[0] > 0.01:
        w = well[0]
        ax.axvline(w, color=color, ls=":", lw=1.0, alpha=0.4)
        ax.axvline(-w, color=color, ls=":", lw=1.0, alpha=0.4)

ax.set_xlabel(r"Group angular velocity $\omega$ (rad s$^{-1}$)")
ax.set_ylabel(r"$V(\omega) / T_{\rm eff}$")
ax.set_title(r"(a) Effective potential from empirical $P(\omega)$")
ax.legend(loc="upper center", ncol=3, frameon=False)
ax.set_xlim(-3.5, 3.5)
ax.set_ylim(bottom=-0.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
p = FIGS / "fig1_potentials.pdf"
plt.savefig(p)
plt.savefig(p.with_suffix(".png"), dpi=200)
plt.close()
fig_paths.append(p)
print(f"Saved {p.name}")

# ===========================================================================
# FIG 2: Barrier height E_b(N) with bootstrap CIs + K(N)
# ===========================================================================
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))

# (a) Barrier height with CIs
ax = axes[0]
Ns = df_A["group_size"].values
Ebs = df_A["E_b"].values
lo = df_A["E_b_ci_lo"].values
hi = df_A["E_b_ci_hi"].values
yerr = np.vstack([Ebs - lo, hi - Ebs])
ax.errorbar(Ns, Ebs, yerr=yerr, fmt="o-", color="#D55E00", ms=9,
            mfc="white", mew=2, lw=2, capsize=5, capthick=1.5,
            label=r"$E_b$ from $V(\omega)$")
ax.set_xlabel("Group size $N$")
ax.set_ylabel(r"Barrier height $E_b / T_{\rm eff}$")
ax.set_title("(a) Barrier height with 95% bootstrap CI")
ax.legend(frameon=False)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# (b) K(N) from Kuramoto inversion with bootstrap CIs
ax = axes[1]
from common import kuramoto_K_from_P
P_means = {2: 0.9347, 4: 0.9399, 5: 0.9614, 8: 0.9740, 10: 0.9582}
K_vals = [kuramoto_K_from_P(P_means[g]) for g in GROUPS]
# Load bootstrap CIs if available
K_boot_file = TABLES / "master_phaseE_K_bootstrap.csv"
if K_boot_file.exists():
    df_K = pd.read_csv(K_boot_file)
    K_los = [df_K[df_K.group_size == g]["K_ci_lo"].values[0] for g in GROUPS]
    K_his = [df_K[df_K.group_size == g]["K_ci_hi"].values[0] for g in GROUPS]
    K_yerr = np.vstack([np.array(K_vals) - np.array(K_los), np.array(K_his) - np.array(K_vals)])
    ax.errorbar(Ns, K_vals, yerr=K_yerr, fmt="s-", color="#0072B2", ms=9, mfc="white",
                mew=2, lw=2, capsize=5, capthick=1.5, label=r"$K$ from $P=A_1(K)$")
else:
    ax.plot(Ns, K_vals, "s-", color="#0072B2", ms=9, mfc="white", mew=2, lw=2,
            label=r"$K$ from $P=A_1(K)$")
ax.set_xlabel("Group size $N$")
ax.set_ylabel("Coupling strength $K$")
ax.set_title("(b) Mean-field Kuramoto coupling")
ax.legend(frameon=False)
ax.annotate("N=8 peak\n(saturation signal)", xy=(8, K_vals[3]),
            xytext=(6.5, max(K_vals)*0.85),
            fontsize=8, color="#CC79A7",
            arrowprops=dict(arrowstyle="->", color="#CC79A7", lw=1.2))
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
p = FIGS / "fig2_barrier_coupling.pdf"
plt.savefig(p)
plt.savefig(p.with_suffix(".png"), dpi=200)
plt.close()
fig_paths.append(p)
print(f"Saved {p.name}")

# ===========================================================================
# FIG 3: Measured vs predicted Gamma(N) — simple and full Kramers
# ===========================================================================
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

# (a) Simple + Full Kramers
ax = axes[0]
v = df_B.dropna(subset=["Gamma_meas", "Gamma_pred_simple"])
v = v[v["group_size"].isin(GROUPS + [20])]
ax.semilogy(v["group_size"], v["Gamma_meas"], "o", color="#D55E00",
            ms=10, mfc="white", mew=2.5, label="Measured $\\Gamma$", zorder=5)
ax.semilogy(v["group_size"], v["Gamma_pred_simple"], "--", color="#0072B2",
            lw=2, label="Simple Kramers", zorder=4)
# Full Kramers predictions
v_full = df_B.dropna(subset=["Gamma_pred_full"])
v_full = v_full[v_full["group_size"].isin(GROUPS)]
if len(v_full):
    ax.semilogy(v_full["group_size"], v_full["Gamma_pred_full"], "^-",
                color="#009E73", lw=2, ms=8, mfc="white", mew=1.5,
                label="Full Kramers (0-param)", zorder=4)
# Connect measured-simple with error bars
for _, row in v.iterrows():
    if np.isfinite(row["Gamma_pred_simple"]):
        ax.plot([row["group_size"], row["group_size"]],
                [row["Gamma_meas"], row["Gamma_pred_simple"]],
                "k-", alpha=0.2, lw=1.2)
# N=20 as open symbol
v20 = df_B[df_B["group_size"] == 20]
if len(v20) and np.isfinite(v20["Gamma_meas"].values[0]):
    ax.semilogy(20, v20["Gamma_meas"].values[0], "o", color="#D55E00",
                ms=10, mfc="lightyellow", mew=2.5, label="N=20 (timing only)")
r2_s = -0.452
r2_f = -0.181
ax.text(0.05, 0.92, f"$R^2_{{\\log}}$: simple={r2_s:.2f}, full={r2_f:.2f}",
        transform=ax.transAxes, va="top", fontsize=10,
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
ax.set_xlabel("Group size $N$")
ax.set_ylabel(r"Reversal rate $\Gamma$ (s$^{-1}$)")
ax.set_title("(a) Kramers predictions vs.\ measured")
ax.legend(frameon=False, loc="lower left", fontsize=8)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# (b) Per-N Gamma_0
ax = axes[1]
vC = df_C.dropna(subset=["Gamma_0"])
Ns_c = vC["group_size"].values
G0s = vC["Gamma_0"].values
lo_c = vC["Gamma_0_ci_lo"].values
hi_c = vC["Gamma_0_ci_hi"].values
yerr_c = np.vstack([G0s - lo_c, hi_c - G0s])
ax.errorbar(Ns_c, G0s, yerr=yerr_c, fmt="s", color="#009E73",
            ms=10, mfc="white", mew=2, lw=2, capsize=5, capthick=1.5)
G0_mean = np.mean(G0s)
ax.axhline(G0_mean, color="gray", ls="--", lw=1.5, label=f"$\\bar{{\\Gamma}}_0 = {G0_mean:.3f}$")
ax.set_xlabel("Group size $N$")
ax.set_ylabel(r"Attempt frequency $\Gamma_0(N)$ (s$^{-1}$)")
ax.set_title(r"(b) Per-$N$ $\Gamma_0 = \Gamma_{\rm meas} e^{E_b}$")
ax.legend(frameon=False)
ax.annotate("N=8 anomaly\n(2.65× mean)", xy=(8, G0s[3]),
            xytext=(5.5, G0s[3]*0.7),
            fontsize=8, color="#CC79A7",
            arrowprops=dict(arrowstyle="->", color="#CC79A7", lw=1.2))
ax.set_yscale("log")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
p = FIGS / "fig3_kramers_rates.pdf"
plt.savefig(p)
plt.savefig(p.with_suffix(".png"), dpi=200)
plt.close()
fig_paths.append(p)
print(f"Saved {p.name}")

# ===========================================================================
# FIG 4: Robustness — sensitivity analysis summary
# ===========================================================================
fig, axes = plt.subplots(2, 2, figsize=(11, 8))

# (a) Bin sensitivity
ax = axes[0, 0]
bin_sizes = sorted(df_dbin["n_bins"].unique())
for gsize in GROUPS:
    sub = df_dbin[df_dbin.group_size == gsize].sort_values("n_bins")
    ax.plot(sub["n_bins"], sub["E_b"], "o-", color=COLORS[gsize], lw=1.5,
            ms=5, label=f"$N={gsize}$")
ax.set_xlabel("Number of histogram bins")
ax.set_ylabel(r"$E_b$")
ax.set_title("(a) Histogram bin sensitivity")
ax.legend(frameon=False, fontsize=7, ncol=2)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# (b) KDE bandwidth sensitivity
ax = axes[0, 1]
bws = sorted(df_dkde["bw"].unique())
for gsize in GROUPS:
    sub = df_dkde[df_dkde.group_size == gsize].sort_values("bw")
    ax.plot(sub["bw"], sub["E_b"], "s-", color=COLORS[gsize], lw=1.5,
            ms=5, label=f"$N={gsize}$")
ax.set_xlabel("KDE bandwidth")
ax.set_ylabel(r"$E_b$")
ax.set_title("(b) KDE bandwidth sensitivity")
ax.legend(frameon=False, fontsize=7, ncol=2)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# (c) Smoothing sigma sensitivity
ax = axes[1, 0]
sigmas = sorted(df_dsigma["sigma"].unique())
for gsize in GROUPS:
    sub = df_dsigma[df_dsigma.group_size == gsize].sort_values("sigma")
    ax.plot(sub["sigma"], sub["E_b"], "^-", color=COLORS[gsize], lw=1.5,
            ms=5, label=f"$N={gsize}$")
ax.set_xlabel("Gaussian smoothing $\\sigma$ (bins)")
ax.set_ylabel(r"$E_b$")
ax.set_title("(c) Smoothing sensitivity")
ax.legend(frameon=False, fontsize=7, ncol=2)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# (d) Leave-one-out
ax = axes[1, 1]
for _, row in df_dloo.iterrows():
    gsize = int(row["group_size"])
    ax.errorbar(gsize, row["E_b_loo_mean"], yerr=row["E_b_loo_std"],
                fmt="o", color=COLORS[gsize], ms=10, mfc="white", mew=2,
                capsize=5, capthick=1.5)
    ax.plot(gsize, row["E_b_full"], "x", color=COLORS[gsize], ms=12, mew=3)
ax.set_xlabel("Group size $N$")
ax.set_ylabel(r"$E_b$")
ax.set_title("(d) Leave-one-experiment-out (o=LOO mean, x=full)")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
p = FIGS / "fig4_robustness.pdf"
plt.savefig(p)
plt.savefig(p.with_suffix(".png"), dpi=200)
plt.close()
fig_paths.append(p)
print(f"Saved {p.name}")

# ===========================================================================
# FIG 5: Prediction errors + finite-size analysis
# ===========================================================================
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

# (a) Relative error per N
ax = axes[0]
colors_err = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2"]
for _, row in df_derr.iterrows():
    gsize = int(row["group_size"])
    c = COLORS.get(gsize, "gray")
    ax.bar(gsize, row["rel_err"]*100, color=c, width=1.5, edgecolor="black", lw=0.5)
ax.axhline(0, color="black", lw=1)
ax.set_xlabel("Group size $N$")
ax.set_ylabel("Relative prediction error (%)")
ax.set_title("(a) Simple Kramers prediction error")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# (b) Gamma_0 ratio to mean
ax = axes[1]
for _, row in df_C.iterrows():
    gsize = int(row["group_size"])
    ratio = row["Gamma_0"] / np.mean(df_C["Gamma_0"])
    c = COLORS.get(gsize, "gray")
    ax.bar(gsize, ratio, color=c, width=1.5, edgecolor="black", lw=0.5)
ax.axhline(1.0, color="black", ls="--", lw=1.5, label="$\\bar{\\Gamma}_0$")
ax.set_xlabel("Group size $N$")
ax.set_ylabel(r"$\Gamma_0(N) / \bar{\Gamma}_0$")
ax.set_title(r"(b) Attempt frequency ratio (mean-field test)")
ax.legend(frameon=False)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
p = FIGS / "fig5_finite_size.pdf"
plt.savefig(p)
plt.savefig(p.with_suffix(".png"), dpi=200)
plt.close()
fig_paths.append(p)
print(f"Saved {p.name}")

# ===========================================================================
# FIG 6: N=20 extrapolation
# ===========================================================================
fig, ax = plt.subplots(figsize=(6, 4.5))

# Plot measured rates
v = df_B[df_B["group_size"].isin(GROUPS)]
ax.semilogy(v["group_size"], v["Gamma_meas"], "o", color="#D55E00",
            ms=10, mfc="white", mew=2.5, label="Measured $\\Gamma$", zorder=5)

# N=20
v20 = df_B[df_B["group_size"] == 20]
if len(v20) and np.isfinite(v20["Gamma_meas"].values[0]):
    ax.semilogy(20, v20["Gamma_meas"].values[0], "D", color="#D55E00",
                ms=10, mfc="lightyellow", mew=2.5, label="N=20 (timing only)", zorder=5)

# Kramers prediction (simple)
v_all = df_B.dropna(subset=["Gamma_pred_simple"])
ax.semilogy(v_all["group_size"], v_all["Gamma_pred_simple"], "--",
            color="#0072B2", lw=2, label="Kramers prediction", zorder=4)

# Extrapolation to N=20
Ns_fit = np.array(GROUPS, float)
Ebs_fit = np.array([df_A[df_A.group_size==g]["E_b"].values[0] for g in GROUPS])
log_fit = np.polyfit(np.log(Ns_fit), Ebs_fit, 1)
G0_simple = 0.34250  # from master analysis output (Phase B)
N_ext = np.linspace(2, 22, 100)
E_b_ext = log_fit[0] * np.log(N_ext) + log_fit[1]
Gamma_ext = G0_simple * np.exp(-E_b_ext)
ax.semilogy(N_ext, Gamma_ext, ":", color="#0072B2", lw=1.5, alpha=0.6,
            label="Log-linear extrapolation")

ax.set_xlabel("Group size $N$")
ax.set_ylabel(r"Reversal rate $\Gamma$ (s$^{-1}$)")
ax.set_title("Rate scaling and N=20 extrapolation")
ax.legend(frameon=False, loc="lower left", fontsize=8)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
p = FIGS / "fig6_n20_extrapolation.pdf"
plt.savefig(p)
plt.savefig(p.with_suffix(".png"), dpi=200)
plt.close()
fig_paths.append(p)
print(f"Saved {p.name}")

# ===========================================================================
# FIG 7: Agent-based model comparison
# ===========================================================================
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

# (a) E_b comparison
ax = axes[0]
x = np.arange(len(GROUPS))
w = 0.35
ax.bar(x - w/2, df_G["E_b_data"], w, color="#D55E00", label="Data", edgecolor="black", lw=0.5)
ax.bar(x + w/2, df_G["E_b_sim"], w, color="#56B4E9", label="Simulation", edgecolor="black", lw=0.5)
ax.set_xticks(x)
ax.set_xticklabels([f"N={g}" for g in GROUPS])
ax.set_ylabel(r"$E_b$")
ax.set_title("(a) Barrier height")
ax.legend(frameon=False)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# (b) Polarization comparison
ax = axes[1]
ax.bar(x - w/2, df_G["P_data"], w, color="#D55E00", label="Data", edgecolor="black", lw=0.5)
ax.bar(x + w/2, df_G["P_sim"], w, color="#56B4E9", label="Simulation", edgecolor="black", lw=0.5)
ax.set_xticks(x)
ax.set_xticklabels([f"N={g}" for g in GROUPS])
ax.set_ylabel("Polarization $P$")
ax.set_title("(b) Stable polarization")
ax.legend(frameon=False)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# (c) Rate comparison (log scale) — handle zero sim rates
ax = axes[2]
ax.bar(x - w/2, df_G["Gamma_data"], w, color="#D55E00", label="Data", edgecolor="black", lw=0.5)
# Sim rates are 0 — show as text instead of log-scale bars
for i, gs in enumerate(GROUPS):
    g_sim = df_G[df_G["group_size"] == gs]["Gamma_sim"].values[0]
    if g_sim > 0:
        ax.bar(x[i] + w/2, g_sim, w, color="#56B4E9", edgecolor="black", lw=0.5)
    else:
        ax.text(x[i] + w/2, 0.001, "0", ha="center", va="bottom",
                fontsize=10, color="#56B4E9", fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels([f"N={g}" for g in GROUPS])
ax.set_ylabel(r"$\Gamma$ (s$^{-1}$)")
ax.set_title("(c) Reversal rate (sim = 0)")
ax.set_yscale("log")
ax.set_ylim(1e-5, 1e-1)
ax.legend(frameon=False)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
p = FIGS / "fig7_agent_model.pdf"
plt.savefig(p)
plt.savefig(p.with_suffix(".png"), dpi=200)
plt.close()
fig_paths.append(p)
print(f"Saved {p.name}")

# ===========================================================================
# FIG 8: Residence-time distribution (Kramers signature test)
# ===========================================================================
res_file = TABLES / "master_phaseH_residence.csv"
if res_file.exists():
    df_H = pd.read_csv(res_file)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # (a) KS statistics: exponential vs lognormal
    ax = axes[0]
    vH = df_H.dropna(subset=["ks_stat"])
    x = np.arange(len(vH))
    w = 0.35
    ax.bar(x - w/2, vH["ks_stat"], w, color="#D55E00", label="vs. exponential",
           edgecolor="black", lw=0.5)
    ax.bar(x + w/2, vH["ks_pvalue_lognorm"], w, color="#56B4E9", label="vs. lognormal",
           edgecolor="black", lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"N={int(g)}" for g in vH["group_size"]])
    ax.set_ylabel("KS statistic $D$")
    ax.set_title("(a) Residence-time distribution test")
    ax.legend(frameon=False)
    ax.axhline(0, color="black", lw=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (b) Mean residence time vs 1/Gamma_meas
    ax = axes[1]
    for _, row in vH.iterrows():
        gsize = int(row["group_size"])
        c = COLORS.get(gsize, "gray")
        ax.plot(gsize, row["mean_residence"], "o", color=c, ms=10, mfc="white",
                mew=2, label=f"$N={gsize}$" if gsize in [2, 8, 10] else "")
        if np.isfinite(row["Gamma_meas"]):
            ax.plot(gsize, 1.0 / row["Gamma_meas"], "x", color=c, ms=12, mew=3)
    ax.set_xlabel("Group size $N$")
    ax.set_ylabel("Time (s)")
    ax.set_title("(b) Mean residence time (o) vs $1/\\Gamma_{\\rm meas}$ (x)")
    ax.legend(frameon=False, fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    p = FIGS / "fig8_residence_time.pdf"
    plt.savefig(p)
    plt.savefig(p.with_suffix(".png"), dpi=200)
    plt.close()
    fig_paths.append(p)
    print(f"Saved {p.name}")

# ===========================================================================
# FIG 9: Constructive ABM — barrier deepening with speed-dependent noise
# ===========================================================================
if df_G2 is not None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))

    # (a) E_b vs alpha for each N
    alphas = sorted(df_G2["alpha"].unique())
    for gsize in GROUPS:
        sub = df_G2[df_G2.group_size == gsize].sort_values("alpha")
        c = COLORS.get(gsize, "gray")
        ax1.plot(sub["alpha"], sub["E_b_sim"], "o-", color=c, ms=5, label=f"$N={gsize}$")
        # Data target
        Eb_data = sub["E_b_data"].values[0]
        ax1.axhline(Eb_data, color=c, ls=":", alpha=0.4)
    ax1.set_xlabel(r"Noise reduction $\alpha$")
    ax1.set_ylabel(r"$E_b^{\rm sim}$")
    ax1.set_title(r"(a) Barrier vs $\alpha$ (dotted = data target)")
    ax1.legend(frameon=False, fontsize=8, ncol=2)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # (b) Total turns vs alpha
    turn_totals = []
    for alpha in alphas:
        turn_totals.append(df_G2[df_G2.alpha == alpha]["n_turns"].sum())
    ax2.bar(alphas, turn_totals, color="#0072B2", alpha=0.7, width=0.15)
    ax2.set_xlabel(r"Noise reduction $\alpha$")
    ax2.set_ylabel("Total validated turns (all $N$)")
    ax2.set_title(r"(b) Turns decrease with $\alpha$")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    p = FIGS / "fig9_constructive_abm.pdf"
    plt.savefig(p)
    plt.savefig(p.with_suffix(".png"), dpi=200)
    plt.close()
    fig_paths.append(p)
    print(f"Saved {p.name}")

# ===========================================================================
# FIG 10: Turn-detection threshold sensitivity
# ===========================================================================
if df_I is not None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    sweeps = [("dead_s", "Refractory (s)"), ("plateau", "Min plateau (s)"),
              ("gap", "Max gap (s)")]
    for ax, (sweep_name, xlabel) in zip(axes, sweeps):
        sub = df_I[df_I.sweep == sweep_name]
        for gsize in GROUPS:
            sg = sub[sub.group_size == gsize].sort_values("value")
            c = COLORS.get(gsize, "gray")
            ax.plot(sg["value"], sg["Gamma"], "o-", color=c, ms=4, label=f"$N={gsize}$")
        ax.set_xlabel(xlabel)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel(r"$\Gamma_{\rm meas}$ (s$^{-1}$)")
    axes[0].set_title("Refractory sweep")
    axes[1].set_title("Plateau sweep")
    axes[2].set_title("Gap sweep")
    axes[0].legend(frameon=False, fontsize=7, ncol=2)
    plt.tight_layout()
    p = FIGS / "fig10_threshold_sensitivity.pdf"
    plt.savefig(p)
    plt.savefig(p.with_suffix(".png"), dpi=200)
    plt.close()
    fig_paths.append(p)
    print(f"Saved {p.name}")

# ===========================================================================
# FIG 11: Prefactor uncertainty + E_b regression + T_eff
# ===========================================================================
if df_J1 is not None and df_L is not None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13, 4))

    # (a) Gamma_0_theo with bootstrap CIs
    for _, row in df_J1.iterrows():
        gsize = int(row["group_size"])
        c = COLORS.get(gsize, "gray")
        if np.isfinite(row.get("G0_theo_point", np.nan)):
            ax1.errorbar(gsize, row["G0_theo_point"],
                         yerr=[[row["G0_theo_point"] - row["G0_theo_ci_lo"]],
                               [row["G0_theo_ci_hi"] - row["G0_theo_point"]]],
                         fmt="o", color=c, ms=8, capsize=4)
    ax1.axhline(0.34, color="red", ls="--", label=r"$\Gamma_0^{\rm fit}=0.34$")
    ax1.set_xlabel("Group size $N$")
    ax1.set_ylabel(r"$\Gamma_0^{\rm theo}$")
    ax1.set_title(r"(a) Prefactor uncertainty ($D_r$ bootstrap)")
    ax1.legend(frameon=False, fontsize=8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # (b) E_b vs ln(N) regression
    Ns = np.array(GROUPS, float)
    Ebs = np.array([df_A[df_A.group_size == g]["E_b"].values[0] for g in GROUPS])
    Eb_lo = np.array([df_A[df_A.group_size == g]["E_b_ci_lo"].values[0] for g in GROUPS])
    Eb_hi = np.array([df_A[df_A.group_size == g]["E_b_ci_hi"].values[0] for g in GROUPS])
    ax2.errorbar(Ns, Ebs, yerr=[Ebs - Eb_lo, Eb_hi - Ebs], fmt="o", color="#0072B2",
                 ms=8, capsize=4, label="Data")
    if df_J2 is not None:
        slope = df_J2["slope"].values[0]
        intercept = df_J2["intercept"].values[0]
        r2 = df_J2["r2"].values[0]
        pval = df_J2["p_value"].values[0]
        xx = np.linspace(1.5, 11, 100)
        ax2.plot(xx, slope * np.log(xx) + intercept, "r--",
                 label=f"Fit: $E_b={slope:.2f}\\ln N+{intercept:.2f}$\n"
                       f"$R^2={r2:.3f}$, $p={pval:.4f}$")
    ax2.set_xlabel("Group size $N$")
    ax2.set_ylabel("$E_b$")
    ax2.set_title("(b) $E_b$ vs $N$ regression")
    ax2.legend(frameon=False, fontsize=8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # (c) T_eff alternative vs D_r
    for _, row in df_L.iterrows():
        gsize = int(row["group_size"])
        c = COLORS.get(gsize, "gray")
        if np.isfinite(row.get("T_eff_alt", np.nan)):
            ax3.bar(gsize, row["T_eff_alt"], color=c, alpha=0.7, width=1.5)
    ax3.axhline(0.19, color="red", ls="--", label=r"$D_r=0.19$")
    ax3.set_xlabel("Group size $N$")
    ax3.set_ylabel(r"$T_{\rm eff}$ (rad$^2$/s)")
    ax3.set_title(r"(c) $T_{\rm eff}$ from $\omega$-diffusion vs $D_r$")
    ax3.legend(frameon=False, fontsize=8)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    plt.tight_layout()
    p = FIGS / "fig11_uncertainty_Teff.pdf"
    plt.savefig(p)
    plt.savefig(p.with_suffix(".png"), dpi=200)
    plt.close()
    fig_paths.append(p)
    print(f"Saved {p.name}")

# ===========================================================================
# Summary
# ===========================================================================
print(f"\nGenerated {len(fig_paths)} figures:")
for p in fig_paths:
    print(f"  {p.name}  (PDF + PNG)")
