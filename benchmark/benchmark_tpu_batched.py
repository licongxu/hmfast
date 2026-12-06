"""
Benchmark batched cosmological evaluations via jax.vmap on Cloud TPU,
matching Figure timing_batched.pdf in papers/mnras_template.tex.

Tests batch sizes 1..1024 for:
  1. C_ell^{gamma gamma} (linear bias, HMcode nonlinear, Limber)
  2. C_ell^{gamma gamma} (halo model, NFW, Limber)
  3. C_ell^{yy} (halo model, GNFW n_x=256, Limber)
"""

import argparse
import csv
import json
import os
import platform
import time

import jax
import jax.numpy as jnp
import numpy as np

from hmfast.cosmology import CosmoPowerCosmology
from hmfast.halos import HaloModel
from hmfast.halos.massdef import MassDefinition
from hmfast.halos.profiles import GNFWPressureProfile, NFWMatterProfile
from hmfast.stats import Pk, cl, cl_linbias
from hmfast.tracers import GalaxyLensingTracer, tSZTracer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="benchmark")
    parser.add_argument("--max-batch", type=int, default=1024)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Backend: {jax.default_backend()} | Devices: {jax.devices()}", flush=True)

    cosmo0 = CosmoPowerCosmology("lcdm:v1")
    hm_200c = HaloModel(cosmo0, n_m=50)
    hm_500c = HaloModel(cosmo0, mass_def=MassDefinition(500, "critical"), n_m=50)
    nfw = NFWMatterProfile()
    gnfw = GNFWPressureProfile(n_x=256)
    pk = Pk()

    ell = jnp.geomspace(10.0, 5000.0, 100)
    z_dndz = jnp.linspace(0.05, 1.5, 100)
    dndz = jnp.exp(-0.5 * ((z_dndz - 0.5) / 0.1) ** 2)
    glens_tr = GalaxyLensingTracer(nfw, dndz=(z_dndz, dndz))
    tsz_tr = tSZTracer(gnfw)

    def upd_cosmo(c_vec):
        return cosmo0.update(
            H0=c_vec[0], omega_cdm=c_vec[1], omega_b=c_vec[2],
            A_s=c_vec[3], n_s=c_vec[4], tau=c_vec[5],
        )

    def single_gamma_lin(c_vec):
        return cl_linbias(upd_cosmo(c_vec), ell, glens_tr, glens_tr, n_z=100, linear=False)

    def single_gamma_hm(c_vec):
        return cl(pk, hm_200c.update(cosmology=upd_cosmo(c_vec)), ell, glens_tr, glens_tr, n_z=100)

    def single_yy_hm(c_vec):
        return cl(pk, hm_500c.update(cosmology=upd_cosmo(c_vec)), ell, tsz_tr, tsz_tr, n_z=100)

    models = [
        ("cl_gamma_lin", r"$C_\ell^{\gamma\gamma}$ (linear bias)", single_gamma_lin),
        ("cl_gamma_hm", r"$C_\ell^{\gamma\gamma}$ (halo model)", single_gamma_hm),
        ("cl_yy_hm", r"$C_\ell^{yy}$ (halo model)", single_yy_hm),
    ]

    batch_sizes = [b for b in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024) if b <= args.max_batch]
    rng = np.random.default_rng(123)

    def make_batch(b):
        arr = np.stack([
            rng.uniform(60.0, 76.0, b),
            rng.uniform(0.095, 0.145, b),
            rng.uniform(0.0205, 0.0245, b),
            rng.uniform(1.6e-9, 2.8e-9, b),
            rng.uniform(0.90, 1.02, b),
            rng.uniform(0.03, 0.09, b),
        ], axis=-1).astype(np.float32)
        return jnp.asarray(arr)

    records = []
    print(f"\n{'Model':16s} {'Batch':>6s} {'Comp(s)':>8s} {'Total(ms)':>10s} {'PerCosmo(ms)':>13s} {'Thru(c/s)':>11s} {'Temp(MB)':>9s}", flush=True)
    print("-" * 80, flush=True)

    for key, label, single_fn in models:
        batched_fn = jax.jit(jax.vmap(single_fn))
        for b in batch_sizes:
            n_trials = 100 if b <= 32 else (50 if b <= 128 else 25)
            n_sets = min(n_trials, 10)
            batches = [make_batch(b) for _ in range(n_sets)]
            try:
                t0 = time.perf_counter()
                compiled = batched_fn.lower(batches[0]).compile()
                out0 = compiled(batches[0])
                jax.block_until_ready(out0)
                compile_s = time.perf_counter() - t0

                # Warmup
                for i in range(3):
                    jax.block_until_ready(compiled(batches[i % n_sets]))

                times_ms = np.empty(n_trials, dtype=np.float64)
                for i in range(n_trials):
                    ts = time.perf_counter()
                    res = compiled(batches[i % n_sets])
                    jax.block_until_ready(res)
                    times_ms[i] = (time.perf_counter() - ts) * 1000.0

                q25, med, q75 = np.percentile(times_ms, [25.0, 50.0, 75.0])
                per_med = med / b
                per_up = (q75 - med) / b
                per_lo = (med - q25) / b
                thru = 1000.0 / per_med
                temp_mb = 0.0
                try:
                    ma = compiled.memory_analysis()
                    if ma is not None:
                        temp_mb = float(getattr(ma, "temp_size_in_bytes", 0)) / (1024.0 ** 2)
                except Exception:
                    pass

                rec = {
                    "model": key,
                    "label": label,
                    "batch_size": b,
                    "n_trials": n_trials,
                    "compile_s": round(float(compile_s), 4),
                    "total_median_ms": round(float(med), 5),
                    "per_cosmo_median_ms": round(float(per_med), 5),
                    "per_cosmo_iqr_up_ms": round(float(per_up), 5),
                    "per_cosmo_iqr_lo_ms": round(float(per_lo), 5),
                    "throughput_per_s": round(float(thru), 2),
                    "temp_mb": round(float(temp_mb), 2),
                    "has_nan": bool(np.any(np.isnan(np.asarray(out0)))),
                }
                records.append(rec)
                print(
                    f"{key:16s} {b:6d} {compile_s:8.2f} {med:10.3f} {per_med:13.4f} {thru:11.1f} {temp_mb:9.1f}",
                    flush=True,
                )
            except Exception as e:
                print(f"{key:16s} {b:6d} FAILED: {type(e).__name__}: {str(e)[:120]}", flush=True)
                break

    metadata = {
        "backend": jax.default_backend(),
        "device_kind": str(jax.devices()[0].device_kind),
        "jax_version": jax.__version__,
        "python_version": platform.python_version(),
        "x64_enabled": bool(jax.config.jax_enable_x64),
        "matmul_precision": str(jax.config.jax_default_matmul_precision),
    }

    json_path = os.path.join(args.out_dir, "tpu_batched_results.json")
    with open(json_path, "w") as f:
        json.dump({"metadata": metadata, "results": records}, f, indent=2)

    csv_path = os.path.join(args.out_dir, "tpu_batched_results.csv")
    fieldnames = [
        "model", "batch_size", "n_trials", "compile_s", "total_median_ms",
        "per_cosmo_median_ms", "per_cosmo_iqr_up_ms", "per_cosmo_iqr_lo_ms",
        "throughput_per_s", "temp_mb", "has_nan",
    ]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in records:
            w.writerow({k: r[k] for k in fieldnames})

    print(f"\nSaved {len(records)} batched records to {json_path} and {csv_path}", flush=True)


if __name__ == "__main__":
    main()
