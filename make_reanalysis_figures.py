"""
REVISION FIGURES (R1) — generates all reviewer-requested figures from
results/revision_r1/tables/ into results/revision_r1/figures/.

New/separate from make_master_figures.py (original figures are untouched).

Reviewer-driven changes:
  - omega(t) time series shown for experiments AND the ABM (new figure).
  - Fig. 3 analog: N=20 timing-only rate now plotted as an OPEN DIAMOND
    (was a circle — caption/figure mismatch in the original submission).
  - ABM figures now show ensemble means with 95% CIs over 20 seeds
    (error bars; original Fig. 9 had none).
  - All-frames P(omega) is the primary reconstruction (guarded shown for
    comparison), N=1 control included.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
import matplotlib.ticker

rcParams["font.size"] = 10
rcParams["axes.labelsize"] = 11
rcParams["axes.titlesize"] = 11
rcParams["legend.fontsize"] = 8.5
rcParams["xtick.labelsize"] = 9
rcParams["ytick.labelsize"] = 9
rcParams["figure.dpi"] = 150
rcParams["savefig.dpi"] = 300
rcParams["savefig.bbox"] = "tight"
rcParams["font.family"] = "DejaVu Sans"

HERE = Path(__file__).resolve().parent
REV = HERE.parent / "results" / "revision_r1"
T = REV / "tables"
FIGS = REV / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

COLORS = {1: "#CC79A7", 2: "#E69F00", 4: "#56B4E9", 5: "#009E73",
          8: "#F0E442", 10: "#0072B2", 20: "#D55E00"}
ALL_N = [1, 2, 4, 5, 8, 10]
GROUPS = [2, 4, 5, 8, 10]

df_A_all = pd.read_csv(T / "revision_phaseA_allframes.csv")
df_A_gua = pd.read_csv(T / "revision_phaseA_guarded.csv")
df_kram = pd.read_csv(T / "revision_phaseB_kramers.csv")
df_metrics = pd.read_csv(T / "revision_kramers_metrics.csv")
df_g0n = pd.read_csv(T / "revision_phaseC_Gamma0N.csv")
df_imp = pd.read_csv(T / "revision_implied_barriers.csv")
df_K = pd.read_csv(T / "revision_phaseE_K_bootstrap.csv")
df_abm = pd.read_csv(T / "revision_phaseG_abm_summary.csv")
df_res = pd.read_csv(T / "revision_phaseH_residence.csv")
df_thr = pd.read_csv(T / "revision_phaseI_threshold.csv")
df_ext = pd.read_csv(T / "revision_phaseF_n20_extrapolation.csv")
df_reg = pd.read_csv(T / "revision_phaseJ_Eb_regression.csv")
df_pref = pd.read_csv(T / "revision_phaseJ_prefactor_uncertainty.csv")
df_teff = pd.read_csv(T / "revision_phaseL_Teff.csv")
df_rob = pd.read_csv(T / "revision_phaseD_bins_sigma.csv")
df_kde = pd.read_csv(T / "revision_phaseD_kde.csv")
df_loo = pd.read_csv(T / "revision_phaseD_loo.csv")
df_sum = pd.read_csv(T / "revision_data_summary.csv")
pot = np.load(T / "revision_potentials.npz")
ts = np.load(T / "revision_timeseries.npz")

def clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

saved = []

# ============================================================================
# FIG R1 — omega(t) time series: experiments + ABM  (reviewer request)
# ============================================================================
fig, axes = plt.subplots(2, 4, figsize=(17, 6.4))

panels_exp = [(1, "exp_n1", 700.0), (2, "exp_n2", 700.0),
              (5, "exp_n5", None), (10, "exp_n10", None)]
for pi_, (ax, (n, key, win)) in enumerate(zip(axes[0], panels_exp)):
    t = ts[f"{key}_t"]; om = ts[f"{key}_omega"]; turns = ts[f"{key}_turns"]
    if win is not None:
        tc = np.median(turns) if len(turns) else t[len(t)//2]
        m = (t >= tc - win/2) & (t <= tc + win/2)
        ax.plot(t[m], om[m], lw=0.6, color=COLORS[n])
        tt = turns[(turns >= tc - win/2) & (turns <= tc + win/2)]
        ax.set_xlim(tc - win/2, tc + win/2)
    else:
        step = 25  # 0.5 s decimation for readability
        ax.plot(t[::step], om[::step], lw=0.6, color=COLORS[n])
        tt = turns
    for x in tt:
        ax.axvline(x, color="gray", ls=":", lw=0.7, alpha=0.7)
    ax.set_xlabel("time (s)")
    ax.set_ylabel(r"$\omega$ (rad s$^{-1}$)")
    ax.set_title(f"({'abcd'[pi_]}) Experiment, $N={n}$ ({len(turns)} turns)")
    ax.axhline(0, color="k", lw=0.5, alpha=0.5)
    clean(ax)

panels_abm = [("abm_minimal_n2", "Minimal ABM, $N=2$", "#56B4E9"),
              ("abm_minimal_n8", "Minimal ABM, $N=8$", "#56B4E9"),
              ("abm_constructive_n2_a0", r"Constructive ABM, $N=2$, $\alpha=0$", "#009E73"),
              ("abm_constructive_n8_a0", r"Constructive ABM, $N=8$, $\alpha=0$", "#009E73")]
for pi_, (ax, (key, title, col)) in enumerate(zip(axes[1], panels_abm)):
    ax.plot(ts[f"{key}_t"], ts[f"{key}_omega"], lw=0.6, color=col)
    ax.axhline(0, color="k", lw=0.5, alpha=0.5)
    ax.set_xlabel("time (s)"); ax.set_ylabel(r"$\omega$ (rad s$^{-1}$)")
    ax.set_ylim(-3, 3)
    ax.set_title(f"({'efgh'[pi_]}) {title} (1 seed)")
    clean(ax)

plt.tight_layout()
p = FIGS / "figR1_timeseries.pdf"
plt.savefig(p); plt.savefig(p.with_suffix(".png"), dpi=200); plt.close()
saved.append(p); print(f"Saved {p.name}")

# ============================================================================
# FIG R2 — potentials (all-frames primary), E_b all vs guarded, K(N)
# ============================================================================
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

ax = axes[0]
for n in ALL_N:
    c = COLORS[n]
    ax.plot(pot[f"allframes_{n}_centers"], pot[f"allframes_{n}_V"],
            lw=2.0, color=c, label=f"$N={n}$")
ax.set_xlabel(r"$\omega$ (rad s$^{-1}$)")
ax.set_ylabel(r"$V(\omega)/T_{\rm eff}$")
ax.set_title(r"(a) $V(\omega)=-\ln P(\omega)$, all frames")
ax.set_xlim(-3.5, 3.5)
ax.set_ylim(-0.5, 13)
ax.legend(frameon=False, ncol=2, fontsize=8)
clean(ax)

ax = axes[1]
for df_, mk, lbl, col in [(df_A_all, "o", "all frames", "#0072B2"),
                          (df_A_gua, "s", "turns excluded ($\\pm$10 s)", "#D55E00")]:
    d = df_.sort_values("group_size")
    yerr = np.vstack([d["E_b"] - d["E_b_ci_lo"], d["E_b_ci_hi"] - d["E_b"]])
    ax.errorbar(d["group_size"], d["E_b"], yerr=yerr, fmt=mk + "-", color=col,
                ms=7, mfc="white", mew=1.6, lw=1.5, capsize=3, label=lbl)
ax.set_xlabel("group size $N$")
ax.set_ylabel(r"barrier height $E_b$")
ax.set_title("(b) Barrier: all frames vs. excluded")
ax.legend(frameon=False)
clean(ax)

ax = axes[2]
for variant, mk, lbl, col in [("allframes", "o", "all frames", "#0072B2"),
                              ("guarded", "s", "turns excluded", "#D55E00")]:
    d = df_K[df_K.variant == variant].sort_values("group_size")
    yerr = np.vstack([d["K"] - d["K_ci_lo"], d["K_ci_hi"] - d["K"]])
    ax.errorbar(d["group_size"], d["K"], yerr=yerr, fmt=mk + "-", color=col,
                ms=7, mfc="white", mew=1.6, lw=1.5, capsize=3, label=lbl)
perm = pd.read_csv(T / "revision_phaseK_permutation_allframes.csv")
ax.text(0.04, 0.95, f"permutation test for non-monotonicity:\n"
        f"p = {perm['p_value'].iloc[0]:.2f} (not significant)",
        transform=ax.transAxes, va="top", fontsize=8,
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
ax.set_xlabel("group size $N$")
ax.set_ylabel("Kuramoto coupling $K$")
ax.set_title("(c) Effective coupling $K(N)$")
ax.legend(frameon=False)
clean(ax)

plt.tight_layout()
p = FIGS / "figR2_potentials_K.pdf"
plt.savefig(p); plt.savefig(p.with_suffix(".png"), dpi=200); plt.close()
saved.append(p); print(f"Saved {p.name}")

# ============================================================================
# FIG R3 — Kramers rates (N=20 as OPEN DIAMOND — fixes marker complaint)
# ============================================================================
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

ax = axes[0]
dk = df_kram[df_kram.variant == "allframes"].sort_values("group_size")
d_fit = dk[dk.group_size.isin(GROUPS)]
d1 = dk[dk.group_size == 1]
# measured rates
ax.semilogy(d_fit["group_size"], d_fit["Gamma_meas"], "o", color="#D55E00",
            ms=9, mfc="white", mew=2.2, label="measured $\\Gamma$ (trajectories)",
            zorder=5)
if len(d1):
    ax.semilogy(d1["group_size"], d1["Gamma_meas"], "o", color="#CC79A7",
                ms=9, mfc="white", mew=2.2, label="measured $\\Gamma$, $N=1$ control",
                zorder=5)
# simple Kramers prediction
ax.semilogy(d_fit["group_size"], d_fit["Gamma_pred_simple"], "--", color="#0072B2",
            lw=2, label="simple Kramers $\\Gamma_0 e^{-E_b}$", zorder=4)
# full Kramers prediction
ax.semilogy(d_fit["group_size"], d_fit["Gamma_pred_full"], "^-", color="#009E73",
            lw=1.5, ms=7, mfc="white", mew=1.4, label="full Kramers (0-param)", zorder=4)
# N=20: timing-only rate as OPEN DIAMOND with Poisson CI
d20 = df_sum[df_sum.group_size == 20].iloc[0]
n20, t20 = int(d20["n_turns"]), float(d20["total_min"] * 60)
g20 = n20 / t20
plo = max(0, n20 - 1.96 * np.sqrt(n20)) / t20
phi_ = (n20 + 1.96 * np.sqrt(n20)) / t20
ax.semilogy(20, g20, "D", color="#D55E00", ms=10, mfc="white", mew=2.2,
            label="$N=20$ (timing only)", zorder=6)
ax.errorbar([20], [g20], yerr=[[g20 - plo], [phi_ - g20]], fmt="none",
            color="#D55E00", capsize=4, lw=1.5, zorder=6)
# extrapolated simple-Kramers prediction to N=20
r = df_ext[df_ext.variant == "allframes"].iloc[0]
ax.semilogy([20], [r["Gamma20_kramers"]], "x", color="#0072B2", ms=11, mew=2.5,
            label="simple Kramers, extrapolated", zorder=5)
ms = df_metrics[(df_metrics.variant == "allframes") & (df_metrics.model == "simple")].iloc[0]
mf = df_metrics[(df_metrics.variant == "allframes") & (df_metrics.model == "full")].iloc[0]
ax.text(0.04, 0.06, f"$R^2_{{\\log}}$: simple = {ms['R2_log']:.2f}, "
        f"full = {mf['R2_log']:.2f}\nMAPE: simple = {ms['MAPE']:.0f}%, "
        f"full = {mf['MAPE']:.0f}%",
        transform=ax.transAxes, va="bottom", fontsize=9,
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
ax.set_xlabel("group size $N$")
ax.set_ylabel(r"reversal rate $\Gamma$ (s$^{-1}$)")
ax.set_title("(a) Kramers predictions vs. measured rates")
ax.legend(frameon=False, loc="upper right", fontsize=8)
clean(ax)

ax = axes[1]
d = df_g0n[(df_g0n.variant == "allframes")].sort_values("group_size")
yerr = np.vstack([d["Gamma_0"] - d["Gamma_0_ci_lo"], d["Gamma_0_ci_hi"] - d["Gamma_0"]])
ax.errorbar(d["group_size"], d["Gamma_0"], yerr=yerr, fmt="s-", color="#009E73",
            ms=8, mfc="white", mew=1.8, lw=1.5, capsize=3,
            label=r"$\Gamma_0(N)=\Gamma_{\rm meas}e^{E_b}$")
G0 = ms["Gamma_0_fit"]
ax.axhline(G0, color="gray", ls="--", lw=1.5,
           label=f"fitted constant $\\Gamma_0={G0:.3f}$")
g0s = d["Gamma_0"].values
ax.text(0.04, 0.95, f"variation across $N$: factor "
        f"{g0s.max()/g0s.min():.1f} (bootstrap CIs overlap)",
        transform=ax.transAxes, va="top", fontsize=8.5,
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
ax.set_xlabel("group size $N$")
ax.set_ylabel(r"$\Gamma_0(N)$ (s$^{-1}$)")
ax.set_title(r"(b) Attempt frequency $\Gamma_0(N)$, all frames")
ax.set_yscale("log")
ax.legend(frameon=False, loc="lower right")
clean(ax)

plt.tight_layout()
p = FIGS / "figR3_kramers_rates.pdf"
plt.savefig(p); plt.savefig(p.with_suffix(".png"), dpi=200); plt.close()
saved.append(p); print(f"Saved {p.name}")

# ============================================================================
# FIG R4 — minimal ABM vs data, ensemble error bars (fixes Fig 7)
# ============================================================================
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))

dA = df_A_all.set_index("group_size")
dP = df_K[df_K.variant == "allframes"].set_index("group_size")
dm = df_sum.set_index("group_size")
abm_min = df_abm[df_abm.model == "minimal"].sort_values("group_size")

ax = axes[0]
x = np.arange(len(GROUPS)); w = 0.38
Eb_dat = [dA.loc[g, "E_b"] for g in GROUPS]
Eb_dlo = [dA.loc[g, "E_b"] - dA.loc[g, "E_b_ci_lo"] for g in GROUPS]
Eb_dhi = [dA.loc[g, "E_b_ci_hi"] - dA.loc[g, "E_b"] for g in GROUPS]
ax.bar(x - w/2, Eb_dat, w, yerr=[Eb_dlo, Eb_dhi], color="#D55E00", capsize=3,
       label="data (all frames)", edgecolor="k", lw=0.5)
ax.bar(x + w/2, abm_min["E_b_mean"], w, yerr=[abm_min["E_b_mean"] - abm_min["E_b_ci_lo"],
       abm_min["E_b_ci_hi"] - abm_min["E_b_mean"]], color="#56B4E9", capsize=3,
       label="minimal ABM (20 seeds)", edgecolor="k", lw=0.5)
ax.set_xticks(x); ax.set_xticklabels([f"$N={g}$" for g in GROUPS])
ax.set_ylabel(r"$E_b$")
ax.set_title("(a) Barrier height")
ax.legend(frameon=False, fontsize=8)
clean(ax)

ax = axes[1]
ax.bar(x - w/2, [dP.loc[g, "P"] for g in GROUPS], w, color="#D55E00",
       label="data", edgecolor="k", lw=0.5)
ax.bar(x + w/2, abm_min["P_mean"], w, color="#56B4E9", label="minimal ABM",
       edgecolor="k", lw=0.5)
ax.set_xticks(x); ax.set_xticklabels([f"$N={g}$" for g in GROUPS])
ax.set_ylabel("polarization $P$")
ax.set_title("(b) Polarization")
ax.legend(frameon=False, fontsize=8)
clean(ax)

ax = axes[2]
ax.bar(x - w/2, [dm.loc[g, "Gamma_meas"] for g in GROUPS], w, color="#D55E00",
       label="data", edgecolor="k", lw=0.5)
ax.bar(x + w/2, abm_min["Gamma_mean"], w, color="#56B4E9",
       label="minimal ABM", edgecolor="k", lw=0.5)
ax.set_xticks(x); ax.set_xticklabels([f"$N={g}$" for g in GROUPS])
ax.set_yscale("log")
ax.set_ylim(1e-4, 0.2)
ax.set_ylabel(r"$\Gamma$ (s$^{-1}$)")
ax.set_title("(c) Reversal rate")
ax.legend(frameon=False, fontsize=8)
clean(ax)

plt.tight_layout()
p = FIGS / "figR4_abm_minimal.pdf"
plt.savefig(p); plt.savefig(p.with_suffix(".png"), dpi=200); plt.close()
saved.append(p); print(f"Saved {p.name}")

# ============================================================================
# FIG R5 — constructive ABM with error bars (fixes Fig 9)
# ============================================================================
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

ax = axes[0]
con = df_abm[df_abm.model == "constructive"]
for n in ALL_N:
    d = con[con.group_size == n].sort_values("alpha")
    c = COLORS[n]
    yerr = np.vstack([d["E_b_mean"] - d["E_b_ci_lo"], d["E_b_ci_hi"] - d["E_b_mean"]])
    ax.errorbar(d["alpha"], d["E_b_mean"], yerr=yerr, fmt="o-", color=c, ms=5,
                lw=1.5, capsize=3, label=f"$N={n}$")
    if n in dA.index:
        ax.axhline(dA.loc[n, "E_b"], color=c, ls=":", alpha=0.5, lw=1.2)
ax.set_xlabel(r"noise reduction $\alpha$")
ax.set_ylabel(r"$E_b^{\rm sim}$ (mean $\pm$ 95% CI, 20 seeds)")
ax.set_title(r"(a) Simulated barrier vs $\alpha$ (dotted = data)")
ax.legend(frameon=False, fontsize=8, ncol=2)
clean(ax)

ax = axes[1]
for n in ALL_N:
    d = con[con.group_size == n].sort_values("alpha")
    c = COLORS[n]
    yerr = np.vstack([d["turns_sd"], d["turns_sd"]])
    ax.errorbar(d["alpha"], d["turns_mean"], yerr=yerr, fmt="o-", color=c, ms=5,
                lw=1.5, capsize=3, label=f"$N={n}$")
ax.set_xlabel(r"noise reduction $\alpha$")
ax.set_ylabel("validated turns per 300 s run (mean $\\pm$ SD)")
ax.set_title(r"(b) Turn counts vs $\alpha$")
ax.legend(frameon=False, fontsize=8, ncol=2)
clean(ax)

plt.tight_layout()
p = FIGS / "figR5_constructive_abm.pdf"
plt.savefig(p); plt.savefig(p.with_suffix(".png"), dpi=200); plt.close()
saved.append(p); print(f"Saved {p.name}")

# ============================================================================
# FIG R6 — barrier diagnosis: measured vs implied (the cautionary figure)
# ============================================================================
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

ax = axes[0]
imp_all = df_imp[df_imp.variant == "allframes"].sort_values("group_size")
dE = df_A_all.set_index("group_size")
for _, row in imp_all.iterrows():
    n = int(row["group_size"])
    c = COLORS.get(n, "gray")
    if np.isfinite(row["E_b_measured"]):
        ax.plot([n, n], [row["E_b_measured"], row["E_b_implied"]], "k-", alpha=0.25, lw=1)
        ax.plot(n, row["E_b_measured"], "o", color=c, ms=9, mfc="white", mew=2,
                zorder=5)
        if n == 1:
            ax.plot(n, row["E_b_measured"], "o", color=c, ms=9, mfc="white", mew=2,
                    zorder=5, label="measured $E_b$ (all frames)")
    mk = "D" if n == 20 else "s"
    lbl = "implied $E_b=\\ln(\\Gamma_0/\\Gamma)$" if n == 2 or n == 20 else None
    if n == 20:
        yerr = [[row["E_b_implied"] - row["E_b_implied_ci_lo"]],
                [row["E_b_implied_ci_hi"] - row["E_b_implied"]]]
        ax.errorbar([n], [row["E_b_implied"]], yerr=yerr, fmt=mk, color=c, ms=9,
                    mfc="white", mew=2, capsize=3, zorder=5)
    else:
        ax.plot(n, row["E_b_implied"], mk, color=c, ms=7, mfc="white", mew=1.6,
                zorder=5)
ax.plot([], [], "s", color="gray", ms=7, mfc="white", mew=1.6,
        label=r"implied $E_b=\ln(\Gamma_0/\Gamma_{\rm meas})$")
ax.plot([], [], "D", color=COLORS[20], ms=9, mfc="white", mew=2,
        label="$N=20$: implied only (timing data)")
ax.set_xlabel("group size $N$")
ax.set_ylabel("barrier height")
ax.set_title("(a) Two routes to a barrier disagree")
ax.legend(frameon=False, fontsize=8, loc="upper left")
clean(ax)

ax = axes[1]
d = df_A_all.sort_values("group_size")
dg = d[d.group_size.isin(GROUPS)]
yerr = np.vstack([dg["E_b"] - dg["E_b_ci_lo"], dg["E_b_ci_hi"] - dg["E_b"]])
ax.errorbar(dg["group_size"], dg["E_b"], yerr=yerr, fmt="o", color="#0072B2",
            ms=9, mfc="white", mew=2, capsize=3, label="measured $E_b$")
rg = df_reg[df_reg.fit == "allframes_2_10"].iloc[0]
xx = np.linspace(1.6, 22, 200)
ax.plot(xx, rg["slope"] * np.log(xx) + rg["intercept"], "r--",
        label=f"$E_b={rg['slope']:.2f}\\ln N{rg['intercept']:+.2f}$ "
              f"($R^2$={rg['r2']:.2f})")
r = df_ext[df_ext.variant == "allframes"].iloc[0]
ax.semilogx([20], [r["E_b20_pred"]], "x", color="#0072B2", ms=12, mew=2.5,
            label="extrapolated $E_b(20)$")
i20 = imp_all[imp_all.group_size == 20].iloc[0]
yerr20 = [[i20["E_b_implied"] - i20["E_b_implied_ci_lo"]],
          [i20["E_b_implied_ci_hi"] - i20["E_b_implied"]]]
ax.errorbar([20], [i20["E_b_implied"]], yerr=yerr20, fmt="D", color="#D55E00",
            ms=9, mfc="white", mew=2, capsize=3,
            label="$N=20$ implied (from rate)")
ax.set_xscale("log")
ax.set_xticks([1, 2, 4, 5, 8, 10, 20])
ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_xlabel("group size $N$ (log scale)")
ax.set_ylabel("barrier height $E_b$")
ax.set_title("(b) Trend, extrapolation, and $N=20$ inversion")
ax.legend(frameon=False, fontsize=8, loc="upper left")
clean(ax)

plt.tight_layout()
p = FIGS / "figR6_barrier_diagnosis.pdf"
plt.savefig(p); plt.savefig(p.with_suffix(".png"), dpi=200); plt.close()
saved.append(p); print(f"Saved {p.name}")

# ============================================================================
# FIG R7 — residence-time tests (recomputed, incl. N=1 and N=20)
# ============================================================================
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

ax = axes[0]
d = df_res.dropna(subset=["ks_stat"]).sort_values("group_size")
x = np.arange(len(d))
bars = ax.bar(x, d["ks_stat"], color=[COLORS.get(int(g), "gray")
                                      for g in d["group_size"]],
              edgecolor="k", lw=0.5, width=0.62)
for xi, (_, row) in zip(x, d.iterrows()):
    p = row["ks_pvalue"]
    star = "***" if p < 0.001 else ("**" if p < 0.01 else
                                    ("*" if p < 0.05 else "n.s."))
    ax.text(xi, row["ks_stat"] + 0.012, star, ha="center", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels([f"$N={int(g)}$" + ("$^\\dagger$" if int(g) == 20 else "")
                    for g in d["group_size"]])
ax.set_ylabel("KS statistic $D$ vs. exponential")
ax.set_title("(a) Residence times vs. exponential")
ax.text(0.02, 0.96, "$^\\dagger$ N=20 from timing data (n=21, low power)\n"
        "*** p<0.001, ** p<0.01, n.s. p>0.05",
        transform=ax.transAxes, fontsize=7.5, va="top")
ax.set_ylim(0, max(d["ks_stat"]) * 1.25)
clean(ax)

ax = axes[1]
dm2 = df_sum.set_index("group_size")
for _, row in d.iterrows():
    n = int(row["group_size"])
    c = COLORS.get(n, "gray")
    ax.plot(n, row["mean_residence"], "o", color=c, ms=9, mfc="white", mew=2)
    if n in dm2.index and np.isfinite(dm2.loc[n, "Gamma_meas"]):
        ax.plot(n, 1.0 / dm2.loc[n, "Gamma_meas"], "x", color=c, ms=11, mew=2.5)
ax.plot([], [], "o", color="gray", ms=9, mfc="white", mew=2, label="mean residence")
ax.plot([], [], "x", color="gray", ms=11, mew=2.5, label=r"$1/\Gamma_{\rm meas}$")
ax.set_xlabel("group size $N$")
ax.set_ylabel("time (s)")
ax.set_yscale("log")
ax.set_title("(b) Mean residence vs. rate estimate")
ax.legend(frameon=False)
clean(ax)

plt.tight_layout()
p = FIGS / "figR7_residence.pdf"
plt.savefig(p); plt.savefig(p.with_suffix(".png"), dpi=200); plt.close()
saved.append(p); print(f"Saved {p.name}")

# ============================================================================
# FIG R8 — robustness (all-frames barrier): bins / sigma / KDE / LOO
# ============================================================================
fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))

ax = axes[0]
for n in ALL_N:
    d = df_rob[(df_rob.test == "bins") & (df_rob.group_size == n)].sort_values("param")
    ax.plot(d["param"], d["E_b"], "o-", color=COLORS[n], ms=4, lw=1.2,
            label=f"$N={n}$")
ax.set_xlabel("histogram bins"); ax.set_ylabel("$E_b$")
ax.set_title("(a) Bin sensitivity")
ax.legend(frameon=False, fontsize=7, ncol=2)
clean(ax)

ax = axes[1]
for n in ALL_N:
    d = df_rob[(df_rob.test == "sigma") & (df_rob.group_size == n)].sort_values("param")
    ax.plot(d["param"], d["E_b"], "s-", color=COLORS[n], ms=4, lw=1.2)
ax.set_xlabel("smoothing $\\sigma$ (bins)"); ax.set_ylabel("$E_b$")
ax.set_title("(b) Smoothing sensitivity")
clean(ax)

ax = axes[2]
for n in ALL_N:
    d = df_kde[df_kde.group_size == n].sort_values("bw")
    ax.plot(d["bw"], d["E_b"], "^-", color=COLORS[n], ms=4, lw=1.2)
ax.set_xlabel("KDE bandwidth"); ax.set_ylabel("$E_b$")
ax.set_title("(c) KDE bandwidth sensitivity")
clean(ax)

ax = axes[3]
for _, row in df_loo.iterrows():
    n = int(row["group_size"])
    ax.errorbar(n, row["E_b_loo_mean"], yerr=row["E_b_loo_std"], fmt="o",
                color=COLORS.get(n, "gray"), ms=8, mfc="white", mew=1.8, capsize=3)
    if n in dE.index:
        ax.plot(n, dE.loc[n, "E_b"], "x", color=COLORS.get(n, "gray"), ms=11, mew=2.5)
ax.set_xlabel("group size $N$"); ax.set_ylabel("$E_b$")
ax.set_title("(d) Leave-one-out (x = full)")
clean(ax)

plt.tight_layout()
p = FIGS / "figR8_robustness.pdf"
plt.savefig(p); plt.savefig(p.with_suffix(".png"), dpi=200); plt.close()
saved.append(p); print(f"Saved {p.name}")

# ============================================================================
# FIG R9 — threshold sensitivity (supplementary analog)
# ============================================================================
fig, axes = plt.subplots(1, 3, figsize=(13, 3.7), sharey=True)
sweeps = [("dead_s", "refractory (s)"), ("plateau", "min plateau (s)"),
          ("gap", "max gap (s)")]
for ax, (sweep_name, xlabel) in zip(axes, sweeps):
    sub = df_thr[df_thr.sweep == sweep_name]
    for n in ALL_N:
        sg = sub[sub.group_size == n].sort_values("value")
        ax.plot(sg["value"], sg["Gamma"], "o-", color=COLORS[n], ms=4,
                label=f"$N={n}$")
    ax.set_xlabel(xlabel)
    clean(ax)
axes[0].set_ylabel(r"$\Gamma_{\rm meas}$ (s$^{-1}$)")
axes[0].set_title("Refractory sweep")
axes[1].set_title("Plateau sweep")
axes[2].set_title("Gap sweep")
axes[0].legend(frameon=False, fontsize=7, ncol=2)
plt.tight_layout()
p = FIGS / "figR9_threshold.pdf"
plt.savefig(p); plt.savefig(p.with_suffix(".png"), dpi=200); plt.close()
saved.append(p); print(f"Saved {p.name}")

# ============================================================================
# FIG R10 — prefactor uncertainty, T_eff (uncertainty analog)
# ============================================================================
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

ax = axes[0]
for variant, mk, col in [("allframes", "o", "#0072B2"), ("guarded", "s", "#D55E00")]:
    d = df_pref[df_pref.variant == variant].sort_values("group_size")
    yerr = np.vstack([d["G0_theo_point"] - d["G0_theo_ci_lo"],
                      d["G0_theo_ci_hi"] - d["G0_theo_point"]])
    ax.errorbar(d["group_size"], d["G0_theo_point"], yerr=yerr, fmt=mk, color=col,
                ms=7, mfc="white", mew=1.6, capsize=3, lw=0,
                label=f"$\\Gamma_0^{{\\rm theo}}$ ({variant})")
ax.axhline(G0, color="red", ls="--", lw=1.5, label=f"fitted $\\Gamma_0={G0:.3f}$")
ax.set_xlabel("group size $N$")
ax.set_ylabel(r"$\Gamma_0^{\rm theo}$")
ax.set_title(r"(a) Theoretical prefactor ($D_r$ bootstrap)")
ax.legend(frameon=False, fontsize=8)
clean(ax)

ax = axes[1]
for variant, mk, col in [("allframes", "o", "#0072B2"), ("guarded", "s", "#D55E00")]:
    d = df_teff[df_teff.variant == variant].sort_values("group_size")
    ax.plot(d["group_size"], d["ratio"], mk + "-", color=col, ms=7, mfc="white",
            mew=1.6, lw=1.4, label=f"$T_{{\\rm eff}}/D_r$ ({variant})")
ax.axhline(1.0, color="red", ls="--", lw=1.5, label="FDT ($T_{\\rm eff}=D_r$)")
ax.set_xlabel("group size $N$")
ax.set_ylabel(r"$T_{\rm eff}(\omega\text{-diffusion}) / D_r$")
ax.set_title("(b) FDT check")
ax.set_yscale("log")
ax.legend(frameon=False, fontsize=8)
clean(ax)

plt.tight_layout()
p = FIGS / "figR10_uncertainty_teff.pdf"
plt.savefig(p); plt.savefig(p.with_suffix(".png"), dpi=200); plt.close()
saved.append(p); print(f"Saved {p.name}")

print(f"\nGenerated {len(saved)} figures in {FIGS}")
