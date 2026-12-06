"""
Verify TPU float32 accuracy against CPU float64 across all Table 1 operations,
extended observables, covariances, correlations, and autodiff gradients.

Enforces the < 0.1% (1e-3) relative accuracy gate on representable entries.

Usage:
    JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python benchmark/verify_tpu_vs_cpu_accuracy.py --save benchmark/cpu_f64_ref.npz
    python benchmark/verify_tpu_vs_cpu_accuracy.py --save benchmark/tpu_f32_out.npz --compare benchmark/cpu_f64_ref.npz
"""

import argparse
import csv
import json
import os

import jax
import jax.numpy as jnp
import numpy as np

from hmfast.cosmology import CosmoPowerCosmology
from hmfast.halos import HaloModel
from hmfast.halos.massdef import MassDefinition
from hmfast.halos.profiles import (
    B12PressureProfile,
    B16DensityProfile,
    GNFWPressureProfile,
    M21CIBProfile,
    NFWMatterProfile,
    S12CIBProfile,
    Z07GalaxyHODProfile,
)
from hmfast.stats import Bk, Pk, Tk, cl, cl_linbias, corr_3d, corr_angular, cov_cng, cov_ssc, sigma2_b_disc
from hmfast.tracers import CIBTracer, GalaxyLensingTracer, GalaxyTracer, kSZTracer, tSZTracer


def evaluate_all():
    z_grid = jnp.geomspace(1e-3, 5.0, 50)
    m_grid = jnp.geomspace(1e10, 5e15, 50)
    k_grid = jnp.geomspace(1e-3, 10.0, 100)
    k_tri = jnp.geomspace(1e-3, 10.0, 20)
    ell_grid = jnp.geomspace(10.0, 5000.0, 100)
    ell_nl = jnp.geomspace(2.0, 500.0, 100)
    ell_tri = jnp.geomspace(10.0, 5000.0, 20)

    z_dndz = jnp.linspace(0.05, 1.5, 100)
    dndz = jnp.exp(-0.5 * ((z_dndz - 0.5) / 0.1) ** 2)

    cosmo = CosmoPowerCosmology("lcdm:v1")
    hm_200c = HaloModel(cosmo, n_m=50)
    hm_500c = HaloModel(cosmo, mass_def=MassDefinition(500, "critical"), n_m=50)

    nfw = NFWMatterProfile()
    gnfw = GNFWPressureProfile(n_x=256)
    b16 = B16DensityProfile(n_x=256)
    b12 = B12PressureProfile(n_x=256)
    hod = Z07GalaxyHODProfile()
    s12 = S12CIBProfile(nu=353.0)
    m21 = M21CIBProfile(nu=353.0)

    gal_tr = GalaxyTracer(hod, dndz=(z_dndz, dndz), bias=(z_dndz, jnp.full_like(z_dndz, 1.5)))
    glens_tr = GalaxyLensingTracer(nfw, dndz=(z_dndz, dndz))
    tsz_tr = tSZTracer(gnfw)
    ksz_tr = kSZTracer(b16)
    cib_tr = CIBTracer(s12)

    pk = Pk()
    bk = Bk()
    tk = Tk(n_theta=100)
    tk_1h = Tk(include_1h=True, include_2h=False, include_3h=False, include_4h=False, n_theta=100)

    k_fft = np.geomspace(1e-3, 10.0, 128)
    l_fft = np.geomspace(10.0, 3000.0, 128)
    r_grid = jnp.geomspace(0.5, 100.0, 50)
    theta_grid = jnp.geomspace(0.05, 5.0, 50)

    @jax.jit
    def grad_wcdm(w):
        return jax.grad(lambda x: jnp.sum(cl(pk, hm_500c.update(cosmology=cosmo.update(omega_cdm=x)), ell_grid, tsz_tr, n_z=100)))(w)

    @jax.jit
    def grad_yy_all(th):
        def f(x):
            c = cosmo.update(H0=x[0], omega_cdm=x[1], omega_b=x[2], A_s=x[3], n_s=x[4])
            tr = tsz_tr.update(profile=gnfw.update(P0=x[5], beta=x[6], B=x[7]))
            return jnp.sum(cl(pk, hm_500c.update(cosmology=c), ell_grid, tr, n_z=100))
        return jax.grad(f)(th)

    @jax.jit
    def grad_gg_all(th):
        def f(x):
            c = cosmo.update(H0=x[0], omega_cdm=x[1], omega_b=x[2], A_s=x[3], n_s=x[4])
            tr = gal_tr.update(profile=hod.update(alpha_s=x[5], M1_prime=x[6], sigma_log10M=x[7]))
            return jnp.sum(cl(pk, hm_200c.update(cosmology=c), ell_grid, tr, n_z=100))
        return jax.grad(f)(th)

    theta_yy = jnp.array([68.0, 0.12, 0.02246576, 2.1053e-9, 0.965, 8.403, 5.4905, 1.25])
    theta_gg = jnp.array([68.0, 0.12, 0.02246576, 2.1053e-9, 0.965, 1.30, 10**12.87, 0.68])

    cases = [
        ("H_z", lambda: cosmo.hubble_parameter(z_grid)),
        ("D_A_z", lambda: cosmo.angular_diameter_distance(z_grid)),
        ("D_z", lambda: cosmo.growth_factor(z_grid)),
        ("P_L", lambda: cosmo.pk(k_grid, z_grid, linear=True)),
        ("P_NL", lambda: cosmo.pk(k_grid, z_grid, linear=False)),
        ("sigma_mz", lambda: cosmo.sigma_m(m_grid, z_grid)),
        ("dndlnm", lambda: hm_200c.halo_mass_function.dndlnm(cosmo, m_grid, z_grid, hm_200c.mass_def)),
        ("b1", lambda: hm_200c.halo_bias.bias(cosmo, m_grid, z_grid, hm_200c.mass_def, order=1)),
        ("u_NFW", lambda: nfw.fourier(hm_200c, k_grid, m_grid, z_grid)),
        ("u_GNFW", lambda: gnfw.fourier(hm_500c, k_grid, m_grid, z_grid)),
        ("u_B16", lambda: b16.fourier(hm_200c, k_grid, m_grid, z_grid)),
        ("u_B12", lambda: b12.fourier(hm_200c, k_grid, m_grid, z_grid)),
        ("u_HOD", lambda: hod.fourier(hm_200c, k_grid, m_grid, z_grid)),
        ("u_S12", lambda: s12.fourier(hm_200c, k_grid, m_grid, z_grid)),
        ("u_M21", lambda: m21.fourier(hm_200c, k_grid, m_grid, z_grid)),
        ("P_m", lambda: pk.pk_tot(hm_200c, k_grid, z_grid, nfw)),
        ("B_m", lambda: bk.bk_tot(hm_200c, k_grid, k_grid, -0.5, z_grid, nfw)),
        ("T_m", lambda: tk.tk_tot(hm_200c, k_tri, k_tri, z_grid, nfw)),
        ("Cl_gg_lin_limber", lambda: cl_linbias(cosmo, ell_grid, gal_tr, gal_tr, n_z=100)),
        ("Cl_gg_lin_nonlimber", lambda: cl_linbias(cosmo, ell_nl, gal_tr, gal_tr, n_z=100, l_limber=1e6)),
        ("Cl_gg_hod_limber", lambda: cl(pk, hm_200c, ell_grid, gal_tr, gal_tr, n_z=100)),
        ("Cl_yy_gnfw_limber", lambda: cl(pk, hm_500c, ell_grid, tsz_tr, tsz_tr, n_z=100)),
        ("Cl_gamma_lin_limber", lambda: cl_linbias(cosmo, ell_grid, glens_tr, glens_tr, n_z=100, linear=False)),
        ("Cl_gamma_hm_limber", lambda: cl(pk, hm_200c, ell_grid, glens_tr, glens_tr, n_z=100)),
        ("Cl_ksz_limber", lambda: cl(pk, hm_200c, ell_grid, ksz_tr, ksz_tr, n_z=100)),
        ("Cl_cib_limber", lambda: cl(pk, hm_200c, ell_grid, cib_tr, cib_tr, n_z=100)),
        ("T_yy_ll", lambda: cov_cng(tk, hm_500c, ell_tri, ell_tri, tsz_tr, n_z=100)),
        ("T_yy_ll_1h", lambda: cov_cng(tk_1h, hm_500c, ell_tri, ell_tri, tsz_tr, n_z=100)),
        ("cov_ssc_yy", lambda: cov_ssc(pk, hm_500c, ell_tri, ell_tri, tsz_tr, n_z=100)),
        ("sigma2_b_disc", lambda: sigma2_b_disc(cosmo, z_grid, f_sky=0.4)),
        ("corr_3d", lambda: corr_3d(cosmo, k_fft, pk.pk_tot(hm_200c, k_fft, jnp.array([0.5]), nfw), r_grid)),
        ("corr_angular_gg", lambda: corr_angular(cosmo, l_fft, cl_linbias(cosmo, l_fft, glens_tr, glens_tr, n_z=100), theta_grid, type="GG+")),
        ("grad_cl_yy_wcdm", lambda: grad_wcdm(jnp.asarray(cosmo.omega_cdm))),
        ("grad_cl_yy_all", lambda: grad_yy_all(theta_yy)),
        ("grad_cl_gg_all", lambda: grad_gg_all(theta_gg)),
    ]

    out = {}
    for name, fn in cases:
        val = np.asarray(jax.block_until_ready(fn()), dtype=np.float64)
        out[name] = val
    return out


def compare_and_save(cpu_npz, tpu_out, out_dir):
    cpu = np.load(cpu_npz)
    f32_tiny = float(np.finfo(np.float32).tiny)
    rows = []
    all_pass = True
    print(f"\n{'Operation':24s} {'MaxRelErr':>11s} {'MedRelErr':>11s} {'PeakErr':>11s} {'NaN/Inf':>7s} {'Gate(<0.1%)':>12s}")
    print("-" * 82)
    for k in cpu.files:
        a = cpu[k]
        b = tpu_out[k]
        bad = int(np.isnan(b).sum() + np.isinf(b).sum())
        scale = float(np.max(np.abs(a))) if a.size else 0.0
        peak = float(np.max(np.abs(b - a)) / scale) if scale > 0 else float(np.max(np.abs(b - a)))
        # Exclude values strictly below normal float32 representable floor (~1.175e-38)
        # or tiny numerical zeros (<1e-12 * peak).
        floor = max(f32_tiny, 1e-12 * scale)
        mask = np.abs(a) >= floor
        n_subnormal = int(np.sum((np.abs(a) > 0) & (np.abs(a) < f32_tiny)))
        if np.any(mask):
            rel = np.abs(b[mask] - a[mask]) / np.abs(a[mask])
            max_rel = float(np.max(rel))
            med_rel = float(np.median(rel))
        else:
            max_rel = med_rel = 0.0
        passed = (bad == 0) and (max_rel < 1e-3) and (peak < 1e-3)
        all_pass = all_pass and passed
        status = "PASS" if passed else "FAIL"
        print(f"{k:24s} {max_rel:11.3e} {med_rel:11.3e} {peak:11.3e} {bad:7d} {status:>12s}")
        rows.append({
            "operation": k,
            "shape": list(a.shape),
            "max_rel_err": max_rel,
            "med_rel_err": med_rel,
            "peak_rel_err": peak,
            "max_rel_err_pct": round(100.0 * max_rel, 6),
            "nan_or_inf": bad,
            "n_subnormal_f32": n_subnormal,
            "pass_0p1_pct": passed,
        })

    json_path = os.path.join(out_dir, "tpu_vs_cpu_accuracy.json")
    with open(json_path, "w") as f:
        json.dump({"accuracy_gate_pct": 0.1, "all_passed": all_pass, "results": rows}, f, indent=2)

    csv_path = os.path.join(out_dir, "tpu_vs_cpu_accuracy.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "operation", "max_rel_err", "med_rel_err", "peak_rel_err",
            "max_rel_err_pct", "nan_or_inf", "n_subnormal_f32", "pass_0p1_pct",
        ])
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in w.fieldnames})

    print(f"\nOverall < 0.1% gate: {'ALL PASSED' if all_pass else 'FAILED'} ({len(rows)} observables/gradients)")
    print(f"Saved accuracy report to {json_path} and {csv_path}")
    if not all_pass:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", required=True)
    parser.add_argument("--compare", default=None)
    parser.add_argument("--out-dir", default="benchmark")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Running on backend={jax.default_backend()}, x64={jax.config.jax_enable_x64}", flush=True)
    out = evaluate_all()
    np.savez(args.save, **out)
    print(f"Saved {len(out)} arrays to {args.save}", flush=True)
    if args.compare:
        compare_and_save(args.compare, out, args.out_dir)


if __name__ == "__main__":
    main()
