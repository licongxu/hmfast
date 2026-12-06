"""
Benchmark HMFast on Cloud TPU across all 17 operations of Table 1
(papers/mnras_template.tex, tab:execution_time), for both Fixed cosmology
and Varying cosmology scenarios, plus module-level XLA profiling breakdown.

Usage:
    python benchmark/benchmark_tpu_table.py [--n-calls 1000] [--n-prof 15]
"""

import argparse
import csv
import glob
import gzip
import json
import os
import platform
import shutil
import tempfile
import time
from collections import defaultdict

import jax
import jax.numpy as jnp
import numpy as np

from hmfast.cosmology import CosmoPowerCosmology
from hmfast.halos import HaloModel
from hmfast.halos.massdef import MassDefinition
from hmfast.halos.profiles import (
    B16DensityProfile,
    GNFWPressureProfile,
    NFWMatterProfile,
    Z07GalaxyHODProfile,
)
from hmfast.stats import Bk, Pk, Tk, cl, cl_linbias, cov_cng
from hmfast.tracers import GalaxyTracer, tSZTracer


# Paper Table 1 reference values (median, +iqr_up, -iqr_lo in ms)
PAPER_TABLE1 = {
    "H_z": {
        "label": r"$H(z)$",
        "cpu_var": (0.1878, 0.0064, 0.0049),
        "gpu_var": (0.184, 0.013, 0.006),
    },
    "P_L": {
        "label": r"$P_{\mathrm{L}}(k,z)$",
        "cpu_var": (0.4512, 0.0059, 0.0059),
        "gpu_var": (0.2239, 0.0072, 0.0063),
    },
    "sigma_mz": {
        "label": r"$\sigma(M,z)$",
        "cpu_fix": (0.417, 0.020, 0.015),
        "ccl_fix": (0.2440, 0.0052, 0.0028),
        "gpu_fix": (0.1552, 0.0075, 0.0030),
        "cpu_var": (1.995, 0.048, 0.054),
        "ccl_var": (21.17, 0.35, 0.30),
        "gpu_var": (0.2947, 0.0037, 0.0034),
    },
    "dndlnm": {
        "label": r"$dn/d\ln M(M,z)$",
        "cpu_fix": (0.505, 0.006, 0.028),
        "ccl_fix": (1.476, 0.084, 0.010),
        "gpu_fix": (0.500, 0.010, 0.007),
        "cpu_var": (2.02, 0.06, 0.25),
        "ccl_var": (18.24, 0.24, 0.28),
        "gpu_var": (0.6001, 0.0086, 0.0049),
    },
    "b1": {
        "label": r"$b_1(M,z)$",
        "cpu_fix": (0.479, 0.005, 0.026),
        "ccl_fix": (0.555, 0.004, 0.028),
        "gpu_fix": (0.442, 0.011, 0.005),
        "cpu_var": (1.84, 0.24, 0.10),
        "ccl_var": (17.27, 0.23, 0.24),
        "gpu_var": (0.5634, 0.0074, 0.0047),
    },
    "u_NFW": {
        "label": r"$u_{\mathrm{NFW}}(k,M,z)$",
        "cpu_fix": (1.608, 0.011, 0.010),
        "ccl_fix": (9.43, 0.29, 0.33),
        "gpu_fix": (0.4167, 0.0051, 0.0031),
        "cpu_var": (1.848, 0.020, 0.019),
        "ccl_var": (17.96, 0.82, 0.34),
        "gpu_var": (0.4613, 0.0090, 0.0067),
    },
    "u_GNFW": {
        "label": r"$u_{\mathrm{GNFW}}(k,M,z)$",
        "cpu_fix": (0.4652, 0.0056, 0.0043),
        "ccl_fix": (10.97, 0.43, 0.10),
        "gpu_fix": (0.2560, 0.0066, 0.0035),
        "cpu_var": (0.695, 0.018, 0.018),
        "ccl_var": (50.3, 1.7, 1.7),
        "gpu_var": (0.2994, 0.0078, 0.0061),
    },
    "u_B16": {
        "label": r"$u_{\mathrm{B16}}(k,M,z)$",
        "cpu_fix": (8.93, 0.13, 0.11),
        "gpu_fix": (1.0800, 0.0039, 0.0028),
        "cpu_var": (9.61, 0.12, 0.09),
        "gpu_var": (1.0884, 0.0077, 0.0060),
    },
    "P_m": {
        "label": r"$P_{m}(k,z)$",
        "cpu_fix": (10.88, 0.36, 0.36),
        "ccl_fix": (30.9, 1.2, 0.6),
        "gpu_fix": (0.6726, 0.0046, 0.0032),
        "cpu_var": (13.51, 0.33, 0.43),
        "ccl_var": (47.92, 0.87, 0.83),
        "gpu_var": (0.9197, 0.0091, 0.0052),
    },
    "B_m": {
        "label": r"$B_{m}(k,z)$",
        "cpu_fix": (14.89, 0.31, 0.37),
        "gpu_fix": (0.6890, 0.0057, 0.0037),
        "cpu_var": (17.08, 0.33, 0.41),
        "gpu_var": (0.996, 0.011, 0.006),
    },
    "T_m": {
        "label": r"$T_{m}(k,k',z)$",
        "cpu_fix": (92.5, 1.3, 1.7),
        "ccl_fix": (587.6, 9.1, 6.3),
        "gpu_fix": (0.6590, 0.0029, 0.0024),
        "cpu_var": (95.1, 1.1, 1.5),
        "ccl_var": (604.2, 8.3, 6.8),
        "gpu_var": (1.0107, 0.0077, 0.0054),
    },
    "Cl_gg_lin_limber": {
        "label": r"$C_\ell^{gg}$ (lin.\ bias, Limber)",
        "cpu_fix": (0.2465, 0.0032, 0.0041),
        "ccl_fix": (0.786, 0.008, 0.015),
        "gpu_fix": (0.5695, 0.0062, 0.0064),
        "cpu_var": (1.397, 0.025, 0.012),
        "ccl_var": (52.7, 1.4, 1.6),
        "gpu_var": (0.739, 0.015, 0.010),
    },
    "Cl_gg_lin_nonlimber": {
        "label": r"$C_\ell^{gg}$ (lin.\ bias, non-Limber)",
        "cpu_fix": (10.57, 0.26, 0.24),
        "ccl_fix": (26.95, 0.23, 0.26),
        "gpu_fix": (2.459, 0.012, 0.013),
        "cpu_var": (12.06, 0.26, 0.11),
        "ccl_var": (83.0, 1.7, 1.6),
        "gpu_var": (2.690, 0.022, 0.013),
    },
    "Cl_gg_hod_limber": {
        "label": r"$C_\ell^{gg}$ (HOD, Limber)",
        "cpu_fix": (36.86, 0.85, 0.78),
        "ccl_fix": (73.9, 2.3, 0.9),
        "gpu_fix": (1.3402, 0.0087, 0.0055),
        "cpu_var": (38.6, 1.1, 1.0),
        "ccl_var": (124.0, 1.9, 2.3),
        "gpu_var": (1.667, 0.020, 0.014),
    },
    "Cl_yy_gnfw_limber": {
        "label": r"$C_\ell^{yy}$ (GNFW, Limber)",
        "cpu_fix": (7.40, 0.41, 0.58),
        "ccl_fix": (48.1, 1.4, 0.6),
        "gpu_fix": (0.7158, 0.0083, 0.0056),
        "cpu_var": (9.04, 0.38, 0.29),
        "ccl_var": (96.9, 1.8, 1.8),
        "gpu_var": (1.034, 0.018, 0.009),
    },
    "T_yy_ll": {
        "label": r"$T^{yy}(\ell,\ell')$",
        "cpu_fix": (145.9, 2.1, 2.1),
        "ccl_fix": (1162.0, 17.0, 12.0),
        "gpu_fix": (1.4542, 0.0066, 0.0053),
        "cpu_var": (153.0, 1.7, 1.7),
        "ccl_var": (1227.0, 13.0, 13.0),
        "gpu_var": (2.289, 0.029, 0.015),
    },
    "grad_cl_yy_wcdm": {
        "label": r"$\partial(\sum C_\ell^{yy})/\partial\omega_{\rm cdm}$",
        "cpu_var": (34.4, 1.1, 1.2),
        "gpu_var": (5.20, 0.09, 0.12),
    },
}


def classify_hmfast_source(source, source_stack, tf_op=""):
    """Map an XLA op's Python source stack to Table 1's 6 module categories.

    Categories:
      - emu:   Cosmology (emulator) -- cosmopower MLP forward pass / emulated_pk / on_z_bg
      - cosmo: Cosmology (non-emulator) -- TophatVar, sigma_m, rho_x, growth_factor
      - halo:  Halo model (excl. profiles) -- massfunc, bias, concentration, massdef, halo_model
      - prof:  Halo profiles -- profiles/* and Hankel/cubic transforms invoked from profiles
      - proj:  Projection -- projected_cl, covariance, tracers
      - other: Other -- pk, bk_tk (PT/angle averaging), misc
    """
    frames = []
    if source:
        frames.append(source)
    if source_stack:
        frames.extend(source_stack.splitlines())

    hm_frames = []
    for fr in frames:
        if "src/hmfast/" in fr:
            rel = fr.rsplit("src/hmfast/", 1)[1]
            hm_frames.append(rel)
        elif "hmfast/" in fr:
            rel = fr.rsplit("hmfast/", 1)[1]
            hm_frames.append(rel)

    if not hm_frames:
        # Check mcfit / TophatVar
        if any("mcfit" in fr for fr in frames):
            return "cosmo"
        return "other"

    # Walk from innermost HMFast frame outward, skipping utils.py to attribute utilities to their caller.
    for rel in hm_frames:
        fname = rel.split(":", 1)[0]
        if fname.startswith("utils.py"):
            continue
        if fname.startswith("cosmology/cosmopower.py"):
            # Separate emulator forward passes / emulated_pk / background from FLRW growth ODE.
            if "ln_growth" in tf_op or "dopri5" in tf_op or "growth_factor" in tf_op:
                return "cosmo"
            return "emu"
        if fname.startswith("cosmology/cosmology.py"):
            return "cosmo"
        if fname.startswith("halos/profiles/"):
            return "prof"
        if fname.startswith("halos/"):
            return "halo"
        if fname.startswith("tracers/") or fname.startswith("stats/projected_cl.py") or fname.startswith("stats/covariance.py"):
            return "proj"
        if fname.startswith("stats/bk_tk.py") or fname.startswith("stats/pk.py"):
            return "other"
    return "other"


def profile_compiled_fn(compiled_fn, arg_batches, n_prof=15):
    """Profile a compiled JAX function with jax.profiler and parse TPU XLA Ops."""
    tdir = tempfile.mkdtemp(prefix="hmfast_tpu_prof_")
    try:
        with jax.profiler.trace(tdir):
            for i in range(n_prof):
                out = compiled_fn(*arg_batches[i])
                jax.block_until_ready(out)
        traces = glob.glob(os.path.join(tdir, "**", "*.trace.json.gz"), recursive=True)
        if not traces:
            return None
        with gzip.open(traces[0], "rt") as f:
            data = json.load(f)
    finally:
        shutil.rmtree(tdir, ignore_errors=True)

    events = data.get("traceEvents", [])
    pids = {e["pid"]: e["args"]["name"] for e in events if e.get("ph") == "M" and e.get("name") == "process_name"}
    tids = {(e["pid"], e["tid"]): e["args"]["name"] for e in events if e.get("ph") == "M" and e.get("name") == "thread_name"}

    tpu_pids = {pid for pid, name in pids.items() if "/device:TPU" in name}
    mod_events = []
    op_events = []
    for e in events:
        if e.get("ph") != "X" or e.get("pid") not in tpu_pids:
            continue
        tname = tids.get((e["pid"], e["tid"]), "")
        if tname == "XLA Modules":
            mod_events.append(e)
        elif tname == "XLA Ops":
            op_events.append(e)

    # Filter out tiny <5us transfer/copy helper modules if real compute modules exist
    if not mod_events:
        return None
    max_mod_dur = max(e["dur"] for e in mod_events)
    real_mods = [e for e in mod_events if e["dur"] >= 0.25 * max_mod_dur]
    mod_durs_us = [e["dur"] for e in real_mods]
    med_device_ms = float(np.median(mod_durs_us) / 1000.0)

    # Attribute leaf (non-while) XLA Ops inside all real module executions
    cat_us = defaultdict(float)
    hlo_cat_us = defaultdict(float)
    total_leaf_us = 0.0
    # Use middle executions to avoid trace start/end edge effects
    chosen_mods = real_mods[1:-1] if len(real_mods) > 3 else real_mods
    windows = [(e["ts"] - 0.1, e["ts"] + e["dur"] + 0.1) for e in chosen_mods]

    for e in op_events:
        name = e.get("name", "")
        if name.startswith("while") or name.startswith("conditional"):
            continue
        ts = e["ts"]
        end = ts + e["dur"]
        if not any(ts >= w0 and end <= w1 for w0, w1 in windows):
            continue
        dur = float(e["dur"])
        args = e.get("args", {})
        cat = classify_hmfast_source(
            args.get("source", ""),
            args.get("source_stack", ""),
            args.get("tf_op", ""),
        )
        cat_us[cat] += dur
        hlo_cat = args.get("hlo_category", "unknown")
        hlo_cat_us[hlo_cat] += dur
        total_leaf_us += dur

    cats = ("emu", "cosmo", "halo", "prof", "proj", "other")
    if total_leaf_us > 0:
        breakdown_pct = {c: round(100.0 * cat_us[c] / total_leaf_us, 2) for c in cats}
    else:
        breakdown_pct = {c: 0.0 for c in cats}
    n_win = max(len(chosen_mods), 1)
    top_hlo = sorted(
        ((k, round(v / n_win, 2), round(100.0 * v / max(total_leaf_us, 1e-9), 2)) for k, v in hlo_cat_us.items()),
        key=lambda x: -x[1],
    )[:10]

    return {
        "device_median_ms": med_device_ms,
        "device_leaf_sum_ms": float(total_leaf_us / n_win / 1000.0),
        "n_profiled_calls": len(chosen_mods),
        "breakdown_pct": breakdown_pct,
        "top_hlo_categories": [{"category": k, "us_per_call": u, "pct": p} for k, u, p in top_hlo],
    }


def extract_cost_and_memory(compiled):
    """Extract XLA static cost analysis & memory stats safely."""
    out = {}
    try:
        ca = compiled.cost_analysis()
        if isinstance(ca, list) and ca:
            ca = ca[0]
        if isinstance(ca, dict):
            out["flops"] = float(ca.get("flops", 0.0))
            out["transcendentals"] = float(ca.get("transcendentals", 0.0))
            out["bytes_accessed"] = float(ca.get("bytes accessed", 0.0))
            out["optimal_ms"] = float(ca.get("optimal_seconds", 0.0)) * 1000.0
    except Exception:
        pass
    try:
        ma = compiled.memory_analysis()
        if ma is not None:
            out["temp_mb"] = float(getattr(ma, "temp_size_in_bytes", 0)) / (1024.0 ** 2)
            out["code_mb"] = float(getattr(ma, "generated_code_size_in_bytes", 0)) / (1024.0 ** 2)
            out["output_mb"] = float(getattr(ma, "output_size_in_bytes", 0)) / (1024.0 ** 2)
    except Exception:
        pass
    return out


def benchmark_one(name, scenario, fn, arg_batches, n_calls, n_prof):
    """Compile, warm up, time n_calls sequential runs, and profile."""
    jfn = jax.jit(fn)
    sample_args = arg_batches[0]

    t0 = time.perf_counter()
    lowered = jfn.lower(*sample_args)
    compiled = lowered.compile()
    out0 = compiled(*sample_args)
    jax.block_until_ready(out0)
    compile_s = time.perf_counter() - t0

    # Extra warmup calls so TPU/PJRT caches settle
    for i in range(5):
        jax.block_until_ready(compiled(*arg_batches[i % len(arg_batches)]))

    # Sequential timing over n_calls distinct parameter draws
    times_ms = np.empty(n_calls, dtype=np.float64)
    n_b = len(arg_batches)
    for i in range(n_calls):
        args = arg_batches[i % n_b]
        ts = time.perf_counter()
        res = compiled(*args)
        jax.block_until_ready(res)
        times_ms[i] = (time.perf_counter() - ts) * 1000.0

    q25, med, q75 = np.percentile(times_ms, [25.0, 50.0, 75.0])
    cost_mem = extract_cost_and_memory(compiled)
    prof = profile_compiled_fn(compiled, arg_batches, n_prof=n_prof)

    res_dict = {
        "operation": name,
        "scenario": scenario,
        "n_calls": n_calls,
        "compile_s": round(float(compile_s), 4),
        "median_ms": round(float(med), 5),
        "q25_ms": round(float(q25), 5),
        "q75_ms": round(float(q75), 5),
        "iqr_up_ms": round(float(q75 - med), 5),
        "iqr_lo_ms": round(float(med - q25), 5),
        "mean_ms": round(float(np.mean(times_ms)), 5),
        "std_ms": round(float(np.std(times_ms)), 5),
        "min_ms": round(float(np.min(times_ms)), 5),
        "output_shape": list(np.shape(out0)),
        "has_nan": bool(np.any(np.isnan(np.asarray(out0)))),
        **cost_mem,
    }
    if prof is not None:
        res_dict["device_median_ms"] = round(prof["device_median_ms"], 5)
        res_dict["dispatch_overhead_ms"] = round(max(0.0, float(med) - prof["device_median_ms"]), 5)
        res_dict["breakdown_pct"] = prof["breakdown_pct"]
        res_dict["top_hlo_categories"] = prof["top_hlo_categories"]
    return res_dict


def build_parameter_draws(n_draws, seed=42):
    """Draw valid random cosmological and astrophysical parameters uniformly."""
    rng = np.random.default_rng(seed)
    # Safe interior of lcdm:v1 training range
    cosmo_draws = {
        "H0": rng.uniform(60.0, 76.0, n_draws).astype(np.float32),
        "omega_cdm": rng.uniform(0.095, 0.145, n_draws).astype(np.float32),
        "omega_b": rng.uniform(0.0205, 0.0245, n_draws).astype(np.float32),
        "A_s": rng.uniform(1.6e-9, 2.8e-9, n_draws).astype(np.float32),
        "n_s": rng.uniform(0.90, 1.02, n_draws).astype(np.float32),
        "tau": rng.uniform(0.03, 0.09, n_draws).astype(np.float32),
    }
    # Pack cosmology vectors shape (n_draws, 6)
    c_vecs = [jnp.asarray(np.array([
        cosmo_draws["H0"][i], cosmo_draws["omega_cdm"][i], cosmo_draws["omega_b"][i],
        cosmo_draws["A_s"][i], cosmo_draws["n_s"][i], cosmo_draws["tau"][i],
    ], dtype=np.float32)) for i in range(n_draws)]

    # Astrophysical / grid variations for Fixed cosmology scenario
    gnfw_vecs = [jnp.asarray(np.array([
        rng.uniform(5.0, 12.0),   # P0
        rng.uniform(4.5, 6.5),    # beta
        rng.uniform(1.05, 1.50),  # B
    ], dtype=np.float32)) for _ in range(n_draws)]

    b16_vecs = [jnp.asarray(np.array([
        rng.uniform(3000.0, 5000.0),  # A_rho0
        rng.uniform(3.2, 4.5),        # A_beta
    ], dtype=np.float32)) for _ in range(n_draws)]

    hod_vecs = [jnp.asarray(np.array([
        rng.uniform(1.0, 1.6),              # alpha_s
        10.0 ** rng.uniform(12.5, 13.3),    # M1_prime
        rng.uniform(0.4, 0.9),              # sigma_log10M
    ], dtype=np.float32)) for _ in range(n_draws)]

    bias_vals = [jnp.asarray(np.float32(rng.uniform(1.0, 2.5))) for _ in range(n_draws)]
    m_scales = [jnp.asarray(np.float32(rng.uniform(0.85, 1.15))) for _ in range(n_draws)]
    m_min_vals = [jnp.asarray(np.float32(10.0 ** rng.uniform(9.8, 10.3))) for _ in range(n_draws)]
    wcdm_vals = [jnp.asarray(np.float32(cosmo_draws["omega_cdm"][i])) for i in range(n_draws)]

    return {
        "cosmo": c_vecs,
        "gnfw": gnfw_vecs,
        "b16": b16_vecs,
        "hod": hod_vecs,
        "bias": bias_vals,
        "m_scale": m_scales,
        "m_min": m_min_vals,
        "wcdm": wcdm_vals,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-calls", type=int, default=1000)
    parser.add_argument("--n-prof", type=int, default=15)
    parser.add_argument("--out-dir", type=str, default="benchmark")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Backend: {jax.default_backend()} | Devices: {jax.devices()} | x64: {jax.config.jax_enable_x64}", flush=True)

    # Exact paper grids & precision settings (mnras_template.tex lines 1303, 1358)
    z_grid = jnp.geomspace(1e-3, 5.0, 50)
    m_grid = jnp.geomspace(1e10, 5e15, 50)
    k_grid = jnp.geomspace(1e-3, 10.0, 100)
    k_tri = jnp.geomspace(1e-3, 10.0, 20)
    ell_grid = jnp.geomspace(10.0, 5000.0, 100)
    ell_nl = jnp.geomspace(2.0, 500.0, 100)
    ell_tri = jnp.geomspace(10.0, 5000.0, 20)

    z_dndz = jnp.linspace(0.05, 1.5, 100)
    dndz = jnp.exp(-0.5 * ((z_dndz - 0.5) / 0.1) ** 2)

    cosmo0 = CosmoPowerCosmology("lcdm:v1")
    hm_200c = HaloModel(cosmo0, n_m=50)
    hm_500c = HaloModel(cosmo0, mass_def=MassDefinition(500, "critical"), n_m=50)
    nfw = NFWMatterProfile()
    gnfw = GNFWPressureProfile(n_x=256)
    b16 = B16DensityProfile(n_x=256)
    hod = Z07GalaxyHODProfile()
    gal_lin = GalaxyTracer(hod, dndz=(z_dndz, dndz), bias=(z_dndz, jnp.full_like(z_dndz, 1.5)))
    gal_hod = GalaxyTracer(hod, dndz=(z_dndz, dndz), bias=(z_dndz, jnp.full_like(z_dndz, 1.5)))
    tsz = tSZTracer(gnfw)

    pk = Pk()
    bk = Bk()
    tk = Tk(n_theta=100)
    tk_1h = Tk(include_1h=True, include_2h=False, include_3h=False, include_4h=False, n_theta=100)

    def upd_cosmo(c_vec):
        return cosmo0.update(
            H0=c_vec[0], omega_cdm=c_vec[1], omega_b=c_vec[2],
            A_s=c_vec[3], n_s=c_vec[4], tau=c_vec[5],
        )

    draws = build_parameter_draws(args.n_calls, seed=42)
    N = args.n_calls

    # Build list of (op_key, fixed_spec, varying_spec)
    # Each spec is (callable, list_of_arg_tuples)
    specs = [
        ("H_z", None, (
            lambda c: upd_cosmo(c).hubble_parameter(z_grid),
            [(draws["cosmo"][i],) for i in range(N)],
        )),
        ("P_L", None, (
            lambda c: upd_cosmo(c).pk(k_grid, z_grid, linear=True),
            [(draws["cosmo"][i],) for i in range(N)],
        )),
        ("sigma_mz", (
            lambda ms: cosmo0.sigma_m(m_grid * ms, z_grid),
            [(draws["m_scale"][i],) for i in range(N)],
        ), (
            lambda c, ms: upd_cosmo(c).sigma_m(m_grid * ms, z_grid),
            [(draws["cosmo"][i], draws["m_scale"][i]) for i in range(N)],
        )),
        ("dndlnm", (
            lambda ms: hm_200c.halo_mass_function.dndlnm(cosmo0, m_grid * ms, z_grid, hm_200c.mass_def),
            [(draws["m_scale"][i],) for i in range(N)],
        ), (
            lambda c, ms: hm_200c.halo_mass_function.dndlnm(upd_cosmo(c), m_grid * ms, z_grid, hm_200c.mass_def),
            [(draws["cosmo"][i], draws["m_scale"][i]) for i in range(N)],
        )),
        ("b1", (
            lambda ms: hm_200c.halo_bias.bias(cosmo0, m_grid * ms, z_grid, hm_200c.mass_def, order=1),
            [(draws["m_scale"][i],) for i in range(N)],
        ), (
            lambda c, ms: hm_200c.halo_bias.bias(upd_cosmo(c), m_grid * ms, z_grid, hm_200c.mass_def, order=1),
            [(draws["cosmo"][i], draws["m_scale"][i]) for i in range(N)],
        )),
        ("u_NFW", (
            lambda ms: nfw.fourier(hm_200c, k_grid, m_grid * ms, z_grid),
            [(draws["m_scale"][i],) for i in range(N)],
        ), (
            lambda c, ms: nfw.fourier(hm_200c.update(cosmology=upd_cosmo(c)), k_grid, m_grid * ms, z_grid),
            [(draws["cosmo"][i], draws["m_scale"][i]) for i in range(N)],
        )),
        ("u_GNFW", (
            lambda g: gnfw.update(P0=g[0], beta=g[1], B=g[2]).fourier(hm_500c, k_grid, m_grid, z_grid),
            [(draws["gnfw"][i],) for i in range(N)],
        ), (
            lambda c, g: gnfw.update(P0=g[0], beta=g[1], B=g[2]).fourier(hm_500c.update(cosmology=upd_cosmo(c)), k_grid, m_grid, z_grid),
            [(draws["cosmo"][i], draws["gnfw"][i]) for i in range(N)],
        )),
        ("u_B16", (
            lambda b: b16.update(A_rho0=b[0], A_beta=b[1]).fourier(hm_200c, k_grid, m_grid, z_grid),
            [(draws["b16"][i],) for i in range(N)],
        ), (
            lambda c, b: b16.update(A_rho0=b[0], A_beta=b[1]).fourier(hm_200c.update(cosmology=upd_cosmo(c)), k_grid, m_grid, z_grid),
            [(draws["cosmo"][i], draws["b16"][i]) for i in range(N)],
        )),
        ("P_m", (
            lambda mmin: pk.pk_tot(hm_200c.update(m_range=(mmin, 5e15)), k_grid, z_grid, nfw),
            [(draws["m_min"][i],) for i in range(N)],
        ), (
            lambda c, mmin: pk.pk_tot(hm_200c.update(cosmology=upd_cosmo(c), m_range=(mmin, 5e15)), k_grid, z_grid, nfw),
            [(draws["cosmo"][i], draws["m_min"][i]) for i in range(N)],
        )),
        ("B_m", (
            lambda mmin: bk.bk_tot(hm_200c.update(m_range=(mmin, 5e15)), k_grid, k_grid, -0.5, z_grid, nfw),
            [(draws["m_min"][i],) for i in range(N)],
        ), (
            lambda c, mmin: bk.bk_tot(hm_200c.update(cosmology=upd_cosmo(c), m_range=(mmin, 5e15)), k_grid, k_grid, -0.5, z_grid, nfw),
            [(draws["cosmo"][i], draws["m_min"][i]) for i in range(N)],
        )),
        ("T_m", (
            lambda mmin: tk.tk_tot(hm_200c.update(m_range=(mmin, 5e15)), k_tri, k_tri, z_grid, nfw),
            [(draws["m_min"][i],) for i in range(N)],
        ), (
            lambda c, mmin: tk.tk_tot(hm_200c.update(cosmology=upd_cosmo(c), m_range=(mmin, 5e15)), k_tri, k_tri, z_grid, nfw),
            [(draws["cosmo"][i], draws["m_min"][i]) for i in range(N)],
        )),
        ("Cl_gg_lin_limber", (
            lambda b: cl_linbias(cosmo0, ell_grid, gal_lin.update(bias=(z_dndz, jnp.full_like(z_dndz, b))), gal_lin.update(bias=(z_dndz, jnp.full_like(z_dndz, b))), n_z=100),
            [(draws["bias"][i],) for i in range(N)],
        ), (
            lambda c, b: cl_linbias(upd_cosmo(c), ell_grid, gal_lin.update(bias=(z_dndz, jnp.full_like(z_dndz, b))), gal_lin.update(bias=(z_dndz, jnp.full_like(z_dndz, b))), n_z=100),
            [(draws["cosmo"][i], draws["bias"][i]) for i in range(N)],
        )),
        ("Cl_gg_lin_nonlimber", (
            lambda b: cl_linbias(cosmo0, ell_nl, gal_lin.update(bias=(z_dndz, jnp.full_like(z_dndz, b))), gal_lin.update(bias=(z_dndz, jnp.full_like(z_dndz, b))), n_z=100, l_limber=1e6),
            [(draws["bias"][i],) for i in range(N)],
        ), (
            lambda c, b: cl_linbias(upd_cosmo(c), ell_nl, gal_lin.update(bias=(z_dndz, jnp.full_like(z_dndz, b))), gal_lin.update(bias=(z_dndz, jnp.full_like(z_dndz, b))), n_z=100, l_limber=1e6),
            [(draws["cosmo"][i], draws["bias"][i]) for i in range(N)],
        )),
        ("Cl_gg_hod_limber", (
            lambda h: cl(pk, hm_200c, ell_grid, gal_hod.update(profile=hod.update(alpha_s=h[0], M1_prime=h[1], sigma_log10M=h[2])), n_z=100),
            [(draws["hod"][i],) for i in range(N)],
        ), (
            lambda c, h: cl(pk, hm_200c.update(cosmology=upd_cosmo(c)), ell_grid, gal_hod.update(profile=hod.update(alpha_s=h[0], M1_prime=h[1], sigma_log10M=h[2])), n_z=100),
            [(draws["cosmo"][i], draws["hod"][i]) for i in range(N)],
        )),
        ("Cl_yy_gnfw_limber", (
            lambda g: cl(pk, hm_500c, ell_grid, tsz.update(profile=gnfw.update(P0=g[0], beta=g[1], B=g[2])), n_z=100),
            [(draws["gnfw"][i],) for i in range(N)],
        ), (
            lambda c, g: cl(pk, hm_500c.update(cosmology=upd_cosmo(c)), ell_grid, tsz.update(profile=gnfw.update(P0=g[0], beta=g[1], B=g[2])), n_z=100),
            [(draws["cosmo"][i], draws["gnfw"][i]) for i in range(N)],
        )),
        ("T_yy_ll", (
            lambda g: cov_cng(tk, hm_500c, ell_tri, ell_tri, tsz.update(profile=gnfw.update(P0=g[0], beta=g[1], B=g[2])), n_z=100),
            [(draws["gnfw"][i],) for i in range(N)],
        ), (
            lambda c, g: cov_cng(tk, hm_500c.update(cosmology=upd_cosmo(c)), ell_tri, ell_tri, tsz.update(profile=gnfw.update(P0=g[0], beta=g[1], B=g[2])), n_z=100),
            [(draws["cosmo"][i], draws["gnfw"][i]) for i in range(N)],
        )),
        ("T_yy_ll_1h", (
            lambda g: cov_cng(tk_1h, hm_500c, ell_tri, ell_tri, tsz.update(profile=gnfw.update(P0=g[0], beta=g[1], B=g[2])), n_z=100),
            [(draws["gnfw"][i],) for i in range(N)],
        ), (
            lambda c, g: cov_cng(tk_1h, hm_500c.update(cosmology=upd_cosmo(c)), ell_tri, ell_tri, tsz.update(profile=gnfw.update(P0=g[0], beta=g[1], B=g[2])), n_z=100),
            [(draws["cosmo"][i], draws["gnfw"][i]) for i in range(N)],
        )),
        ("grad_cl_yy_wcdm", None, (
            lambda c: jax.grad(lambda w: jnp.sum(cl(pk, hm_500c.update(cosmology=upd_cosmo(c).update(omega_cdm=w)), ell_grid, tsz, n_z=100)))(c[1]),
            [(draws["cosmo"][i],) for i in range(N)],
        )),
    ]

    metadata = {
        "backend": jax.default_backend(),
        "device_kind": str(jax.devices()[0].device_kind),
        "device_count": jax.device_count(),
        "jax_version": jax.__version__,
        "python_version": platform.python_version(),
        "x64_enabled": bool(jax.config.jax_enable_x64),
        "matmul_precision": str(jax.config.jax_default_matmul_precision),
        "n_calls": args.n_calls,
        "n_prof": args.n_prof,
        "grids": {"n_m": 50, "n_z": 50, "n_k": 100, "n_ell": 100, "n_k_tri": 20, "n_ell_tri": 20, "n_z_los": 100, "n_x": 256, "n_theta": 100},
    }

    records = []
    print(f"\n{'Operation':22s} {'Scenario':8s} {'Comp(s)':>7s} {'Wall(ms)':>9s} {'IQR':>12s} {'Dev(ms)':>8s} {'Opt(ms)':>8s} {'Breakdown (E/C/H/P/Pr/O)'}", flush=True)
    print("-" * 110, flush=True)
    for op_key, fix_spec, var_spec in specs:
        for scen_name, spec in (("fixed", fix_spec), ("varying", var_spec)):
            if spec is None:
                continue
            fn, arg_batches = spec
            rec = benchmark_one(op_key, scen_name, fn, arg_batches, args.n_calls, args.n_prof)
            records.append(rec)
            bd = rec.get("breakdown_pct", {})
            bd_str = "/".join(f"{bd.get(k, 0.0):4.1f}" for k in ("emu", "cosmo", "halo", "prof", "proj", "other"))
            iqr_str = f"+{rec['iqr_up_ms']:.3f}/-{rec['iqr_lo_ms']:.3f}"
            print(
                f"{op_key:22s} {scen_name:8s} {rec['compile_s']:7.2f} {rec['median_ms']:9.4f} {iqr_str:>12s} "
                f"{rec.get('device_median_ms', 0.0):8.4f} {rec.get('optimal_ms', 0.0):8.4f} {bd_str}",
                flush=True,
            )

    json_path = os.path.join(args.out_dir, "tpu_table_results.json")
    with open(json_path, "w") as f:
        json.dump({"metadata": metadata, "paper_reference": PAPER_TABLE1, "results": records}, f, indent=2)

    csv_path = os.path.join(args.out_dir, "tpu_table_results.csv")
    fieldnames = [
        "operation", "scenario", "n_calls", "compile_s", "median_ms", "iqr_up_ms", "iqr_lo_ms",
        "mean_ms", "std_ms", "min_ms", "device_median_ms", "dispatch_overhead_ms", "optimal_ms",
        "flops", "transcendentals", "bytes_accessed", "temp_mb",
        "pct_emu", "pct_cosmo", "pct_halo", "pct_prof", "pct_proj", "pct_other", "has_nan",
    ]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in records:
            bd = r.get("breakdown_pct", {})
            row = {k: r.get(k, "") for k in fieldnames if not k.startswith("pct_")}
            for c in ("emu", "cosmo", "halo", "prof", "proj", "other"):
                row[f"pct_{c}"] = bd.get(c, 0.0)
            w.writerow(row)

    print(f"\nSaved {len(records)} benchmark records to {json_path} and {csv_path}", flush=True)


if __name__ == "__main__":
    main()
