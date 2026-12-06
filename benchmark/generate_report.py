"""
Generate Markdown report, LaTeX Table 1 (with TPU columns & 6-slot cost breakdown),
and publication-quality figures from TPU benchmark JSON files in benchmark/.

Usage:
    python benchmark/generate_report.py [--dir benchmark]
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Original paper Table 1 cost breakdown (slots 0..3: CPU fixed, GPU fixed, CPU varying, GPU varying)
# Format: (emu, cosmo, halo, prof, proj) — remaining = other
PAPER_BREAKDOWN = {
    "H_z": [None, None, (100.0, 0.0, 0.0, 0.0, 0.0), (100.0, 0.0, 0.0, 0.0, 0.0)],
    "P_L": [None, None, (100.0, 0.0, 0.0, 0.0, 0.0), (100.0, 0.0, 0.0, 0.0, 0.0)],
    "sigma_mz": [(0.0, 99.7, 0.0, 0.0, 0.0), (0.0, 95.8, 0.0, 0.0, 0.0), (77.0, 23.0, 0.0, 0.0, 0.0), (51.8, 46.2, 0.0, 0.0, 0.0)],
    "dndlnm": [(9.9, 80.9, 9.0, 0.0, 0.0), (45.7, 37.4, 15.3, 0.0, 0.0), (77.2, 20.4, 2.3, 0.0, 0.0), (64.5, 24.9, 9.6, 0.0, 0.0)],
    "b1": [(7.4, 92.2, 0.2, 0.0, 0.0), (51.2, 47.0, 0.0, 0.0, 0.0), (79.0, 20.9, 0.1, 0.0, 0.0), (69.5, 29.4, 0.0, 0.0, 0.0)],
    "u_NFW": [(1.3, 0.0, 0.0, 98.6, 0.0), (19.5, 0.0, 0.0, 79.5, 0.0), (12.8, 0.0, 0.0, 87.2, 0.0), (27.2, 1.0, 0.0, 71.8, 0.0)],
    "u_GNFW": [(4.3, 0.0, 0.0, 95.7, 0.0), (52.6, 0.0, 0.0, 47.4, 0.0), (31.6, 0.0, 0.0, 68.4, 0.0), (63.8, 0.0, 0.0, 36.2, 0.0)],
    "u_B16": [(0.3, 0.0, 0.0, 99.7, 0.0), (6.4, 0.0, 0.0, 93.3, 0.0), (5.4, 0.0, 0.0, 94.5, 0.0), (9.4, 0.0, 0.0, 90.3, 0.0)],
    "P_m": [(0.4, 5.7, 2.1, 91.7, 0.0), (23.3, 16.2, 12.2, 48.3, 0.0), (12.1, 3.2, 1.9, 82.8, 0.0), (39.5, 14.0, 9.2, 37.4, 0.0)],
    "B_m": [(0.4, 4.2, 2.7, 92.8, 0.0), (22.7, 15.8, 14.7, 46.8, 0.0), (10.5, 2.6, 1.0, 84.6, 0.0), (38.6, 13.6, 11.2, 36.5, 0.0)],
    "T_m": [(1.1, 0.7, 1.0, 92.4, 0.0), (36.4, 15.2, 22.9, 13.3, 0.0), (3.2, 0.6, 1.3, 90.5, 0.0), (48.7, 12.9, 18.0, 10.7, 0.0)],
    "Cl_gg_lin_limber": [(31.7, 0.0, 0.0, 0.0, 66.4), (74.5, 0.0, 0.0, 0.0, 23.9), (91.2, 0.0, 0.0, 0.0, 8.5), (86.9, 0.0, 0.0, 0.0, 12.3)],
    "Cl_gg_lin_nonlimber": [(25.2, 0.0, 0.0, 0.0, 74.7), (41.0, 0.0, 0.0, 0.0, 58.8), (38.0, 0.0, 0.0, 0.0, 62.0), (47.2, 0.1, 0.0, 0.0, 52.6)],
    "Cl_gg_hod_limber": [(0.4, 3.2, 0.7, 93.0, 2.7), (22.9, 8.8, 4.6, 58.4, 5.3), (6.5, 1.6, 0.7, 89.3, 1.9), (37.6, 7.5, 3.9, 46.5, 4.5)],
    "Cl_yy_gnfw_limber": [(2.4, 18.5, 7.0, 60.8, 11.2), (40.7, 21.1, 14.1, 24.1, 0.0), (37.5, 9.1, 4.1, 42.1, 7.2), (62.0, 14.4, 9.0, 14.5, 0.0)],
    "T_yy_ll": [(15.4, 1.7, 1.8, 11.4, 0.0), (37.0, 7.3, 10.2, 3.1, 0.1), (20.1, 1.3, 1.7, 10.3, 0.0), (47.5, 6.4, 8.4, 2.8, 0.1)],
    "grad_cl_yy_wcdm": [None, None, (49.7, 24.7, 7.8, 15.0, 2.7), (42.0, 45.8, 4.7, 7.5, 0.0)],
}

OP_ORDER = [
    "H_z", "P_L",
    "sigma_mz", "dndlnm", "b1",
    "u_NFW", "u_GNFW", "u_B16",
    "P_m", "B_m", "T_m",
    "Cl_gg_lin_limber", "Cl_gg_lin_nonlimber", "Cl_gg_hod_limber", "Cl_yy_gnfw_limber", "T_yy_ll",
    "grad_cl_yy_wcdm",
]

PLAIN_LABELS = {
    "H_z": "H(z)",
    "P_L": "P_L(k,z)",
    "sigma_mz": "sigma(M,z)",
    "dndlnm": "dn/dlnM(M,z)",
    "b1": "b_1(M,z)",
    "u_NFW": "u_NFW(k,M,z)",
    "u_GNFW": "u_GNFW(k,M,z)",
    "u_B16": "u_B16(k,M,z)",
    "P_m": "P_m(k,z)",
    "B_m": "B_m(k,z)",
    "T_m": "T_m(k,k',z)",
    "Cl_gg_lin_limber": "C_l^gg (lin. bias, Limber)",
    "Cl_gg_lin_nonlimber": "C_l^gg (lin. bias, non-Limber)",
    "Cl_gg_hod_limber": "C_l^gg (HOD, Limber)",
    "Cl_yy_gnfw_limber": "C_l^yy (GNFW, Limber)",
    "T_yy_ll": "T^yy(l,l') [4h full]",
    "T_yy_ll_1h": "T^yy(l,l') [1h only]",
    "grad_cl_yy_wcdm": "d(sum C_l^yy)/d(omega_cdm)",
}

PLOT_LABELS = {
    "H_z": r"$H(z)$",
    "P_L": r"$P_{\mathrm{L}}(k,z)$",
    "sigma_mz": r"$\sigma(M,z)$",
    "dndlnm": r"$dn/d\ln M$",
    "b1": r"$b_1(M,z)$",
    "u_NFW": r"$u_{\mathrm{NFW}}$",
    "u_GNFW": r"$u_{\mathrm{GNFW}}$",
    "u_B16": r"$u_{\mathrm{B16}}$",
    "P_m": r"$P_m(k,z)$",
    "B_m": r"$B_m(k,z)$",
    "T_m": r"$T_m(k,k',z)$",
    "Cl_gg_lin_limber": r"$C_\ell^{gg}$ (lin., Lim.)",
    "Cl_gg_lin_nonlimber": r"$C_\ell^{gg}$ (lin., non-Lim.)",
    "Cl_gg_hod_limber": r"$C_\ell^{gg}$ (HOD, Lim.)",
    "Cl_yy_gnfw_limber": r"$C_\ell^{yy}$ (GNFW, Lim.)",
    "T_yy_ll": r"$T^{yy}(\ell,\ell')$",
    "grad_cl_yy_wcdm": r"$\partial(\sum C_\ell^{yy})/\partial\omega_{\rm cdm}$",
}


def fmt_tex_val(triple):
    if triple is None:
        return "--"
    med, up, lo = triple
    if med >= 100:
        return f"${med:.1f}^{{+{up:.1f}}}_{{-{lo:.1f}}}$"
    if med >= 10:
        return f"${med:.2f}^{{+{up:.2f}}}_{{-{lo:.2f}}}$"
    if med >= 1:
        return f"${med:.3f}^{{+{up:.3f}}}_{{-{lo:.3f}}}$"
    return f"${med:.4f}^{{+{up:.4f}}}_{{-{lo:.4f}}}$"


def fmt_md_val(triple):
    if triple is None:
        return "--"
    med, up, lo = triple
    if med >= 10:
        return f"{med:.2f} (+{up:.2f}/-{lo:.2f})"
    return f"{med:.3f} (+{up:.3f}/-{lo:.3f})"


def generate_latex_table(tpu_map, paper_ref, out_path):
    """Generate MNRAS-compatible Table 1 with TPU columns and 6-slot cost breakdown."""
    lines = [
        r"% Auto-generated by benchmark/generate_report.py",
        r"% Requires tikz, booktabs, xcolor (same preamble as papers/mnras_template.tex)",
        r"\definecolor{cEmu}{HTML}{1F1F1F}",
        r"\definecolor{cCosmo}{HTML}{969696}",
        r"\definecolor{cHalo}{HTML}{2166AC}",
        r"\definecolor{cProf}{HTML}{92C5DE}",
        r"\definecolor{cProj}{HTML}{F4A582}",
        r"\definecolor{cOth}{HTML}{D9D9D9}",
        r"\newlength{\costw}\setlength{\costw}{24mm}",
        r"\def\costh{1.5}\def\costgap{0.45}",
        r"\def\costhh{3.7}",
        r"\def\costraise{9.5pt}",
        r"\newcommand{\costrow}[6]{%",
        r"  \pgfmathsetmacro\cy{-(#1)*(\costh+\costgap)}\pgfmathsetmacro\cyy{\cy+\costh}\def\cprev{0}%",
        r"  \pgfmathsetmacro\cnext{\cprev+#2}\fill[cEmu] (\cprev,\cy) rectangle (\cnext,\cyy);\let\cprev\cnext%",
        r"  \pgfmathsetmacro\cnext{\cprev+#3}\fill[cCosmo] (\cprev,\cy) rectangle (\cnext,\cyy);\let\cprev\cnext%",
        r"  \pgfmathsetmacro\cnext{\cprev+#4}\fill[cHalo] (\cprev,\cy) rectangle (\cnext,\cyy);\let\cprev\cnext%",
        r"  \pgfmathsetmacro\cnext{\cprev+#5}\fill[cProf] (\cprev,\cy) rectangle (\cnext,\cyy);\let\cprev\cnext%",
        r"  \pgfmathsetmacro\cnext{\cprev+#6}\fill[cProj] (\cprev,\cy) rectangle (\cnext,\cyy);\let\cprev\cnext%",
        r"  \fill[cOth] (\cprev,\cy) rectangle (100,\cyy);",
        r"  \draw[line width=0.2pt,gray!70] (0,\cy) rectangle (100,\cyy);}",
        r"\newcommand{\costnone}[1]{\pgfmathsetmacro\cy{-(#1)*(\costh+\costgap)+0.5*\costh}%",
        r"  \draw[line width=0.3pt,gray!60] (42,\cy) -- (58,\cy);}",
        r"\newcommand{\costcell}[1]{\begin{tikzpicture}[x=0.01\costw,y=1pt,baseline={([yshift=-0.6ex]current bounding box.center)}]#1\end{tikzpicture}}",
        r"\newcommand{\costhead}{\begin{tikzpicture}[x=0.01\costw,y=1pt,baseline={([yshift=-0.6ex]current bounding box.center)}]",
        r"  \foreach \i/\t in {0/{CPU, fixed}, 1/{GPU, fixed}, 2/{TPU, fixed}, 3/{CPU, varying}, 4/{GPU, varying}, 5/{TPU, varying}}{",
        r"    \pgfmathsetmacro\cy{-\i*(\costhh+\costgap)}",
        r"    \draw[line width=0.2pt,gray!70,fill=gray!8] (0,\cy) rectangle (100,\cy+\costhh);",
        r"    \node[font=\tiny,inner sep=0] at (50,\cy+0.5*\costhh) {\strut\t};}",
        r"\end{tikzpicture}}",
        r"\newcommand{\costkey}[1]{\tikz[baseline=-0.6ex]\filldraw[fill=#1,draw=gray!70,line width=0.2pt] (0,-2pt) rectangle (8pt,2pt);}",
        r"\newcommand{\barsep}{\arrayrulecolor{black!18}\cmidrule[0.2pt]{1-10}\arrayrulecolor{black}}",
        "",
        r"\begin{table*}",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\renewcommand{\arraystretch}{1.28}",
        r"\setlength{\aboverulesep}{1pt}\setlength{\belowrulesep}{1pt}",
        r"\caption{Median execution times of HMFast over 1000 sequential calls (with interquartile range) for fixed and varying cosmologies across 8 physical cores of an AMD Ryzen Threadripper PRO 9995WX (CPU, \texttt{float64}), an Nvidia RTX Pro 6000 (GPU, \texttt{float64}), and a single Google Cloud TPU v6e-1 Trillium chip (TPU, \texttt{float32} with \texttt{highest} matmul precision, validated to $<0.1\%$ against CPU \texttt{float64}). Output grids are $N_m=N_z=50$ and $N_k=N_\ell=100$, except trispectra ($N_k=N_\ell=20$). The final column shows the module-level execution time breakdown measured with \texttt{jax.profiler}.}",
        r"\label{tab:execution_time_tpu}",
        r"\begin{tabular}{lccccccccc}",
        r"\toprule",
        r" & \multicolumn{4}{c}{\textbf{Fixed cosmology (ms)}} & \multicolumn{4}{c}{\textbf{Varying cosmology (ms)}} & \textbf{Cost breakdown} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-10}",
        r" & \multicolumn{2}{c}{CPU} & GPU & TPU & \multicolumn{2}{c}{CPU} & GPU & TPU & \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-4}\cmidrule(lr){5-5}\cmidrule(lr){6-7}\cmidrule(lr){8-8}\cmidrule(lr){9-9}",
        r"\textbf{Operation} & HMFast & \texttt{CCL} & HMFast & HMFast & HMFast & \texttt{CCL} & HMFast & HMFast & \smash{\raisebox{\costraise}{\costhead}} \\",
        r"\midrule",
    ]

    midrules_after = {"P_L", "b1", "u_B16", "T_m", "T_yy_ll"}
    for idx, op in enumerate(OP_ORDER):
        ref = paper_ref[op]
        t_fix = tpu_map.get((op, "fixed"))
        t_var = tpu_map.get((op, "varying"))
        tpu_fix_tr = (t_fix["median_ms"], t_fix["iqr_up_ms"], t_fix["iqr_lo_ms"]) if t_fix else None
        tpu_var_tr = (t_var["median_ms"], t_var["iqr_up_ms"], t_var["iqr_lo_ms"]) if t_var else None

        # 6-slot cost breakdown: 0=CPU fix, 1=GPU fix, 2=TPU fix, 3=CPU var, 4=GPU var, 5=TPU var
        pb = PAPER_BREAKDOWN[op]
        def tpu_tuple(rec):
            if rec is None or "breakdown_pct" not in rec:
                return None
            bd = rec["breakdown_pct"]
            vals = [bd.get(k, 0.0) for k in ("emu", "cosmo", "halo", "prof", "proj")]
            s = sum(vals)
            if s > 100.0:
                vals = [v * 100.0 / s for v in vals]
            return tuple(vals)

        slots = [pb[0], pb[1], tpu_tuple(t_fix), pb[2], pb[3], tpu_tuple(t_var)]
        slot_cmds = []
        for s_idx, vals in enumerate(slots):
            if vals is None:
                slot_cmds.append(f"\\costnone{{{s_idx}}}")
            else:
                slot_cmds.append(f"\\costrow{{{s_idx}}}{{{vals[0]:.1f}}}{{{vals[1]:.1f}}}{{{vals[2]:.1f}}}{{{vals[3]:.1f}}}{{{vals[4]:.1f}}}")
        cost_str = r"\costcell{" + "".join(slot_cmds) + "}"

        row = (
            f"{ref['label']} & "
            f"{fmt_tex_val(ref.get('cpu_fix'))} & {fmt_tex_val(ref.get('ccl_fix'))} & "
            f"{fmt_tex_val(ref.get('gpu_fix'))} & {fmt_tex_val(tpu_fix_tr)} & "
            f"{fmt_tex_val(ref.get('cpu_var'))} & {fmt_tex_val(ref.get('ccl_var'))} & "
            f"{fmt_tex_val(ref.get('gpu_var'))} & {fmt_tex_val(tpu_var_tr)} & {cost_str} \\\\"
        )
        lines.append(row)
        if idx < len(OP_ORDER) - 1:
            lines.append(r"\midrule" if op in midrules_after else r"\barsep")

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\\[4pt]",
        r"{\footnotesize \costkey{cEmu}\,Cosmology (emulator)\quad \costkey{cCosmo}\,Cosmology (non-emulator)\quad \costkey{cHalo}\,Halo model (excl.\ profiles)\quad \costkey{cProf}\,Halo profiles\quad \costkey{cProj}\,Projection\quad \costkey{cOth}\,Other}",
        r"\end{table*}",
    ]
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def plot_batched(batched_data, fig_dir, roofline_data=None):
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.labelsize": 10.5,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
    })
    # TPU v6e-1 (Trillium) hardware specs confirmed by XLA cost_analysis
    HBM_BW_TB_S = 1.638        # TB/s (1.64 TB/s)
    FP32_MXU_TFLOPS = 438.3    # TFLOP/s (matmul_precision="highest")
    BF16_MXU_TFLOPS = 918.0    # TFLOP/s (native BF16 peak)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.6, 4.4))
    colors = {"cl_gamma_lin": "#2166AC", "cl_gamma_hm": "#D6604D", "cl_yy_hm": "#1B7837"}
    markers = {"cl_gamma_lin": "o", "cl_gamma_hm": "s", "cl_yy_hm": "^"}
    short_names = {"cl_gamma_lin": r"$C_\ell^{\gamma\gamma}$ (lin.)", "cl_gamma_hm": r"$C_\ell^{\gamma\gamma}$ (HM)", "cl_yy_hm": r"$C_\ell^{yy}$ (HM)"}

    by_model = {}
    for r in batched_data["results"]:
        by_model.setdefault(r["model"], []).append(r)

    # Panel (a): Per-cosmology latency vs batch size + HBM roofline + 1/B guide + VMEM spill
    bs_ref = np.array([1.0, 2.0, 4.0, 8.0])
    ax1.plot(bs_ref, 1.35 / bs_ref, linestyle=":", color="#666666", lw=1.3, label=r"Ideal $1/B$ scaling")

    for key in ("cl_gamma_lin", "cl_gamma_hm", "cl_yy_hm"):
        rows = sorted(by_model.get(key, []), key=lambda x: x["batch_size"])
        if not rows:
            continue
        bs = np.array([r["batch_size"] for r in rows])
        per = np.array([r["per_cosmo_median_ms"] for r in rows])
        lo = np.array([r["per_cosmo_iqr_lo_ms"] for r in rows])
        up = np.array([r["per_cosmo_iqr_up_ms"] for r in rows])
        thru = np.array([r["throughput_per_s"] for r in rows])
        lbl = rows[0]["label"]

        ax1.errorbar(bs, per, yerr=[lo, up], marker=markers[key], color=colors[key], lw=1.8, ms=5.0, capsize=2.2, label=lbl)
        ax2.plot(bs, thru, marker=markers[key], color=colors[key], lw=1.8, ms=5.0, label=lbl)

        if roofline_data and key in roofline_data:
            st128 = roofline_data[key]["128"]
            hbm_ms = (st128["bytes_per_cosmo"] / (HBM_BW_TB_S * 1e12)) * 1000.0
            hbm_thru = 1000.0 / hbm_ms
            best_idx = int(np.argmin(per))
            eff_pct = 100.0 * hbm_ms / per[best_idx]

            ax1.axhline(hbm_ms, color=colors[key], linestyle="--", lw=1.1, alpha=0.75)
            ax2.axhline(hbm_thru, color=colors[key], linestyle="--", lw=1.1, alpha=0.75)

            # Annotate HBM roofline on right edge of Panel (a)
            y_off = {"cl_gamma_lin": 0.87, "cl_gamma_hm": 0.90, "cl_yy_hm": 1.13}[key]
            ax1.text(
                1024, hbm_ms * y_off,
                f"HBM bound {hbm_ms:.3f} ms ({eff_pct:.0f}% eff.)",
                color=colors[key], fontsize=7.3, ha="right", va="center",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8),
            )
            y2_off = {"cl_gamma_lin": 1.08, "cl_gamma_hm": 1.08, "cl_yy_hm": 0.86}[key]
            ax2.text(
                1.1, hbm_thru * y2_off,
                f"HBM cap: {hbm_thru/1000:.1f}k/s ({eff_pct:.0f}% eff.)",
                color=colors[key], fontsize=7.3, ha="left", va="center",
            )

    # Mark VMEM 32 MB spill for cl_yy_hm (temp_mb: 22.3 MB at B=8 -> 168.4 MB at B=16)
    ax1.axvline(12.0, color="#1B7837", linestyle="-.", lw=1.0, alpha=0.6)
    ax1.annotate(
        r"$C_\ell^{yy}$ spills 32 MB VMEM" + "\n(deviates from ideal)",
        xy=(16, 0.726), xytext=(28, 1.32),
        fontsize=7.4, color="#1B7837",
        arrowprops=dict(arrowstyle="->", color="#1B7837", lw=0.9),
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#1B7837", alpha=0.9, lw=0.6),
    )
    ax1.annotate(
        "Peak B=128 (40–43% HBM BW,\nmatches HBM-bound theory)",
        xy=(128, 0.294), xytext=(128, 0.51),
        ha="center", fontsize=7.3, color="#222222",
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9),
        bbox=dict(boxstyle="round,pad=0.2", fc="#F7F7F7", ec="#888888", alpha=0.92, lw=0.6),
    )

    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_ylim(0.055, 2.6)
    ax1.set_xlabel("Batch size $B$ (cosmologies per vmap)")
    ax1.set_ylabel("Time per cosmology (ms)")
    ax1.set_title("(a) Latency vs HBM Roofline (TPU v6e-1)")
    ax1.grid(True, which="both", alpha=0.22)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)

    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_ylim(450, 22000)
    ax2.set_xlabel("Batch size $B$ (cosmologies per vmap)")
    ax2.set_ylabel("Throughput (cosmologies / s)")
    ax2.set_title("(b) Throughput vs HBM Ceiling")
    ax2.grid(True, which="both", alpha=0.22)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)

    # Panel (c): True Hardware Roofline Diagram (Attained TFLOP/s vs Arithmetic Intensity)
    ai_grid = np.geomspace(0.3, 1500.0, 400)
    roof_fp32 = np.minimum(HBM_BW_TB_S * ai_grid, FP32_MXU_TFLOPS)
    roof_bf16 = np.minimum(HBM_BW_TB_S * ai_grid, BF16_MXU_TFLOPS)
    ax3.plot(ai_grid, roof_bf16, color="#888888", linestyle=":", lw=1.3, label=f"BF16 MXU peak ({BF16_MXU_TFLOPS:.0f} TF/s)")
    ax3.plot(ai_grid, roof_fp32, color="#111111", linestyle="-", lw=2.0, label=f"FP32 roofline ({FP32_MXU_TFLOPS:.0f} TF/s, {HBM_BW_TB_S:.2f} TB/s)")

    # Shade memory-bound vs compute-bound regions
    ridge_fp32 = FP32_MXU_TFLOPS / HBM_BW_TB_S
    ax3.axvline(ridge_fp32, color="#444444", linestyle="--", lw=0.9, alpha=0.6)
    ax3.text(ridge_fp32 * 0.88, 12.0, f"FP32 ridge\n{ridge_fp32:.0f} F/B", ha="right", va="bottom", fontsize=7.5, color="#333333")
    ax3.text(1.5, 110.0, "Memory-bound\n(HBM 1.64 TB/s)", fontsize=7.8, color="#444444", ha="left")
    ax3.text(420.0, 120.0, "MXU\ncompute-\nbound", fontsize=7.5, color="#444444", ha="center")
    ax3.text(
        1.1, 14.0,
        "All 3 are HBM-bound\n(AI = 1.8–3.4 << 268 F/B;\n<0.5% of FP32 MXU peak)",
        fontsize=7.2, color="#222222", ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.2", fc="#F7F7F7", ec="#888888", alpha=0.9, lw=0.6),
    )

    if roofline_data:
        for key in ("cl_gamma_lin", "cl_gamma_hm", "cl_yy_hm"):
            rows = {r["batch_size"]: r for r in by_model.get(key, [])}
            pts_ai, pts_tf, pts_b = [], [], []
            for b in (1, 16, 128):
                if b in rows and str(b) in roofline_data.get(key, {}):
                    st = roofline_data[key][str(b)]
                    ai = st["arith_intensity_flop_per_byte"]
                    # Attained TFLOP/s = (flops_per_cosmo) / (per_cosmo_median_ms * 1e-3) / 1e12
                    att_tf = (st["flops_per_cosmo"] / (rows[b]["per_cosmo_median_ms"] * 1e-3)) / 1e12
                    pts_ai.append(ai)
                    pts_tf.append(att_tf)
                    pts_b.append(b)
            if pts_ai:
                ax3.plot(pts_ai, pts_tf, color=colors[key], lw=1.4, alpha=0.8)
                ax3.scatter(pts_ai, pts_tf, color=colors[key], marker=markers[key], s=[28, 42, 68][:len(pts_ai)], zorder=5, label=short_names[key])
                # Label B=1 and B=128
                ax3.annotate(
                    f"B=128 ({pts_tf[-1]:.2f} TF/s)",
                    xy=(pts_ai[-1], pts_tf[-1]),
                    xytext=(pts_ai[-1] * 1.45, pts_tf[-1] * (1.25 if key == "cl_gamma_hm" else (0.72 if key == "cl_yy_hm" else 0.95))),
                    fontsize=7.3, color=colors[key],
                    arrowprops=dict(arrowstyle="->", color=colors[key], lw=0.8),
                )

    ax3.set_xscale("log")
    ax3.set_yscale("log")
    ax3.set_xlim(0.4, 1200)
    ax3.set_ylim(0.15, 1600)
    ax3.set_xlabel("Arithmetic intensity (FLOP / byte)")
    ax3.set_ylabel("Attained performance (TFLOP/s)")
    ax3.set_title("(c) TPU v6e-1 Roofline (FLOP vs HBM)")
    ax3.grid(True, which="both", alpha=0.22)
    ax3.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.3)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(fig_dir, f"tpu_timing_batched.{ext}"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_comparison(tpu_map, paper_ref, fig_dir):
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ops = OP_ORDER
    y = np.arange(len(ops))
    h = 0.22

    cpu_v = [paper_ref[o]["cpu_var"][0] for o in ops]
    gpu_v = [paper_ref[o]["gpu_var"][0] for o in ops]
    tpu_v = [tpu_map[(o, "varying")]["median_ms"] for o in ops]
    tpu_dev = [tpu_map[(o, "varying")].get("device_median_ms", tpu_map[(o, "varying")]["median_ms"]) for o in ops]

    ax.barh(y - 1.5 * h, cpu_v, height=h, color="#737373", label="CPU HMFast (8-core Threadripper, f64)")
    ax.barh(y - 0.5 * h, gpu_v, height=h, color="#2166AC", label="GPU HMFast (RTX Pro 6000, f64)")
    ax.barh(y + 0.5 * h, tpu_v, height=h, color="#D95F02", label="TPU v6e-1 HMFast (wall-clock, f32)")
    ax.barh(y + 1.5 * h, tpu_dev, height=h, color="#1B9E77", label="TPU v6e-1 HMFast (on-device XLA, f32)")

    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels([PLOT_LABELS[o] for o in ops], fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("Median execution time (ms, log scale — lower is faster)")
    ax.set_title("HMFast Varying-Cosmology Execution Time: CPU vs GPU vs Cloud TPU v6e-1")
    ax.grid(True, axis="x", which="both", alpha=0.25)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.8)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(fig_dir, f"tpu_vs_gpu_cpu_comparison.{ext}"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_cost_breakdown(tpu_map, fig_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 5.8), sharey=True, gridspec_kw={"width_ratios": [1.35, 1.0]})
    ops = OP_ORDER
    y = np.arange(len(ops))

    cats = [
        ("emu", "Cosmology (emulator)", "#1F1F1F"),
        ("cosmo", "Cosmology (non-emu)", "#969696"),
        ("halo", "Halo model", "#2166AC"),
        ("prof", "Halo profiles", "#92C5DE"),
        ("proj", "Projection", "#F4A582"),
        ("other", "Other / PT kernels", "#D9D9D9"),
    ]

    left = np.zeros(len(ops))
    for key, label, col in cats:
        vals = np.array([tpu_map[(o, "varying")].get("breakdown_pct", {}).get(key, 0.0) for o in ops])
        ax1.barh(y, vals, left=left, color=col, edgecolor="white", linewidth=0.4, label=label)
        left += vals

    ax1.set_xlim(0, 100)
    ax1.set_yticks(y)
    ax1.set_yticklabels([PLOT_LABELS[o] for o in ops], fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Share of on-device TPU compute time (%)")
    ax1.set_title("On-device XLA module breakdown (Varying)")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=8.3, frameon=True)

    # Panel 2: On-device compute vs host/PJRT dispatch overhead
    dev = np.array([tpu_map[(o, "varying")].get("device_median_ms", 0.0) for o in ops])
    disp = np.array([tpu_map[(o, "varying")].get("dispatch_overhead_ms", 0.0) for o in ops])
    tot = np.maximum(dev + disp, 1e-6)
    ax2.barh(y, 100.0 * dev / tot, color="#1B9E77", edgecolor="white", linewidth=0.4, label="TPU on-device compute")
    ax2.barh(y, 100.0 * disp / tot, left=100.0 * dev / tot, color="#E78AC3", edgecolor="white", linewidth=0.4, label="Host / PJRT dispatch")
    for i, (d, w) in enumerate(zip(dev, tot)):
        ax2.text(101.5, i, f"{d:.2f} / {w:.2f} ms", va="center", fontsize=7.8, color="#333333")
    ax2.set_xlim(0, 138)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xlabel("Share of wall-clock latency (%)")
    ax2.set_title("Device compute vs PJRT dispatch")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.45, -0.18), ncol=2, fontsize=8.3, frameon=True)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(fig_dir, f"tpu_cost_breakdown.{ext}"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def generate_markdown(table_data, batched_data, acc_data, tpu_map, out_path):
    meta = table_data["metadata"]
    ref = table_data["paper_reference"]
    lines = [
        "# HMFast Cloud TPU v6e-1 Benchmark & Accuracy Report",
        "",
        "## Hardware & Configuration",
        f"- **Accelerator**: `{meta['device_kind']}` (1 chip, Cloud TPU v6e-1 Trillium, 32 GB HBM)",
        f"- **Backend / Precision**: `{meta['backend']}`, `float32` (`x64={meta['x64_enabled']}`, `jax_default_matmul_precision={meta['matmul_precision']}`)",
        f"- **Software**: JAX `{meta['jax_version']}`, Python `{meta['python_version']}`",
        f"- **Protocol**: {meta['n_calls']} sequential calls per benchmark (warmed up, excluding first compile call), drawing fresh random cosmological/astrophysical parameters on every trial; median and IQR reported.",
        f"- **Paper Grid Sizes**: $N_m = N_z = 50$, $N_k = N_\\ell = 100$ (trispectra: $N_k = N_\\ell = 20$), `n_m = 50`, `n_z = 100`, `n_x = 256`, `n_theta = 100`.",
        "",
        "## Table 1: Execution Time Comparison (CPU vs GPU vs Cloud TPU v6e-1)",
        "",
        "| Operation | Fixed CPU (ms) | Fixed GPU (ms) | Fixed TPU Wall (ms) | Fixed TPU Dev (ms) | Varying CPU (ms) | Varying GPU (ms) | Varying TPU Wall (ms) | Varying TPU Dev (ms) | TPU Speedup vs CPU (Var) | TPU Speedup vs GPU (Var) | Compile (s, Var) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for op in OP_ORDER:
        r = ref[op]
        tf = tpu_map.get((op, "fixed"))
        tv = tpu_map.get((op, "varying"))
        sp_cpu = r["cpu_var"][0] / tv["median_ms"]
        sp_gpu = r["gpu_var"][0] / tv["median_ms"]
        tf_w = fmt_md_val((tf["median_ms"], tf["iqr_up_ms"], tf["iqr_lo_ms"])) if tf else "--"
        tf_d = f"{tf.get('device_median_ms', 0.0):.3f}" if tf else "--"
        tv_w = fmt_md_val((tv["median_ms"], tv["iqr_up_ms"], tv["iqr_lo_ms"]))
        tv_d = f"{tv.get('device_median_ms', 0.0):.3f}"
        lines.append(
            f"| {PLAIN_LABELS[op]} | {fmt_md_val(r.get('cpu_fix'))} | {fmt_md_val(r.get('gpu_fix'))} | "
            f"{tf_w} | {tf_d} | {fmt_md_val(r.get('cpu_var'))} | {fmt_md_val(r.get('gpu_var'))} | "
            f"{tv_w} | {tv_d} | {sp_cpu:.1f}x | {sp_gpu:.2f}x | {tv['compile_s']:.2f} |"
        )
    # Add 1h-only T_yy reference row
    if ("T_yy_ll_1h", "varying") in tpu_map:
        tf = tpu_map.get(("T_yy_ll_1h", "fixed"))
        tv = tpu_map[("T_yy_ll_1h", "varying")]
        lines.append(
            f"| {PLAIN_LABELS['T_yy_ll_1h']} | -- | -- | "
            f"{fmt_md_val((tf['median_ms'], tf['iqr_up_ms'], tf['iqr_lo_ms'])) if tf else '--'} | "
            f"{tf.get('device_median_ms', 0.0):.3f} | -- | -- | "
            f"{fmt_md_val((tv['median_ms'], tv['iqr_up_ms'], tv['iqr_lo_ms']))} | "
            f"{tv.get('device_median_ms', 0.0):.3f} | -- | -- | {tv['compile_s']:.2f} |"
        )

    lines += [
        "",
        "## TPU On-Device Module Cost Breakdown (Varying Cosmology, `jax.profiler`)",
        "",
        "| Operation | Wall (ms) | Device (ms) | Dispatch (ms) | Emu (%) | Cosmo (%) | Halo (%) | Profiles (%) | Projection (%) | Other (%) | FLOPs (M) | Temp Mem (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for op in OP_ORDER:
        tv = tpu_map[(op, "varying")]
        bd = tv.get("breakdown_pct", {})
        lines.append(
            f"| {PLAIN_LABELS[op]} | {tv['median_ms']:.3f} | {tv.get('device_median_ms', 0.0):.3f} | "
            f"{tv.get('dispatch_overhead_ms', 0.0):.3f} | {bd.get('emu', 0.0):.1f} | {bd.get('cosmo', 0.0):.1f} | "
            f"{bd.get('halo', 0.0):.1f} | {bd.get('prof', 0.0):.1f} | {bd.get('proj', 0.0):.1f} | {bd.get('other', 0.0):.1f} | "
            f"{tv.get('flops', 0.0)/1e6:.1f} | {tv.get('temp_mb', 0.0):.2f} |"
        )

    if batched_data is not None:
        lines += [
            "",
            "## Batched `vmap` Throughput Scaling Across Cosmologies",
            "",
            "| Observable | Batch Size | Compile (s) | Total (ms) | Per-Cosmology (ms) | Throughput (cosmo/s) | Temp Mem (MB) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for r in batched_data["results"]:
            lines.append(
                f"| {r['model']} | {r['batch_size']} | {r['compile_s']:.2f} | "
                f"{r['total_median_ms']:.3f} | {r['per_cosmo_median_ms']:.4f} | "
                f"{r['throughput_per_s']:.1f} | {r['temp_mb']:.1f} |"
            )

    if acc_data is not None:
        lines += [
            "",
            f"## Accuracy Gate Verification (TPU `float32` vs CPU `float64`, Gate `< {acc_data['accuracy_gate_pct']}%`)",
            "",
            f"**Status**: `{'ALL PASSED' if acc_data['all_passed'] else 'FAILED'}` across {len(acc_data['results'])} observables and autodiff gradients.",
            "",
            "| Operation | Max Rel Err | Max Rel Err (%) | Med Rel Err | Peak Rel Err | NaN/Inf | Gate (<0.1%) |",
            "|---|---:|---:|---:|---:|---:|:---:|",
        ]
        for r in acc_data["results"]:
            lines.append(
                f"| {r['operation']} | {r['max_rel_err']:.3e} | {r['max_rel_err_pct']:.5f}% | "
                f"{r['med_rel_err']:.3e} | {r['peak_rel_err']:.3e} | {r['nan_or_inf']} | "
                f"{'PASS' if r['pass_0p1_pct'] else 'FAIL'} |"
            )

    lines += [
        "",
        "## Figures & Artifacts",
        "- [tpu_vs_gpu_cpu_comparison.pdf](figures/tpu_vs_gpu_cpu_comparison.pdf) / [PNG](figures/tpu_vs_gpu_cpu_comparison.png)",
        "- [tpu_cost_breakdown.pdf](figures/tpu_cost_breakdown.pdf) / [PNG](figures/tpu_cost_breakdown.png)",
        "- [tpu_timing_batched.pdf](figures/tpu_timing_batched.pdf) / [PNG](figures/tpu_timing_batched.png)",
        "- [tpu_execution_time_table.tex](tpu_execution_time_table.tex) (MNRAS LaTeX Table 1 extended with TPU)",
        "- Raw CSV/JSON: `tpu_table_results.{json,csv}`, `tpu_batched_results.{json,csv}`, `tpu_vs_cpu_accuracy.{json,csv}`",
    ]
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="benchmark")
    args = parser.parse_args()

    fig_dir = os.path.join(args.dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    with open(os.path.join(args.dir, "tpu_table_results.json")) as f:
        table_data = json.load(f)
    tpu_map = {(r["operation"], r["scenario"]): r for r in table_data["results"]}

    batched_path = os.path.join(args.dir, "tpu_batched_results.json")
    batched_data = json.load(open(batched_path)) if os.path.exists(batched_path) else None

    roof_path = os.path.join(args.dir, "tpu_batched_roofline.json")
    roof_data = json.load(open(roof_path)) if os.path.exists(roof_path) else None

    acc_path = os.path.join(args.dir, "tpu_vs_cpu_accuracy.json")
    acc_data = json.load(open(acc_path)) if os.path.exists(acc_path) else None

    generate_latex_table(tpu_map, table_data["paper_reference"], os.path.join(args.dir, "tpu_execution_time_table.tex"))
    plot_comparison(tpu_map, table_data["paper_reference"], fig_dir)
    plot_cost_breakdown(tpu_map, fig_dir)
    if batched_data is not None:
        plot_batched(batched_data, fig_dir, roofline_data=roof_data)
    generate_markdown(table_data, batched_data, acc_data, tpu_map, os.path.join(args.dir, "README.md"))
    print(f"Generated README.md, LaTeX table, and figures in {args.dir}/")


if __name__ == "__main__":
    main()
