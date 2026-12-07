# RTX Pro 6000 float32 run

These files are the RTX Pro 6000 Blackwell float32 run. The scripts hardcode the `tpu_*` filenames, so `tpu_vs_cpu_accuracy.*`, `tpu_table_results.*`, and `tpu_batched_results.*` in this directory are GPU float32 results, not a TPU re-run. The committed copies under `benchmark/` were not regenerated.

One visible device (`CUDA_VISIBLE_DEVICES=0`). JAX 0.12.1, backend `gpu`, `jax_enable_x64` false, `jax_default_matmul_precision` `highest`. Working dtype float32. The accuracy comparison is this GPU float32 process against a separate CPU float64 reference (`JAX_PLATFORMS=cpu`, `JAX_ENABLE_X64=1`).

Device: NVIDIA RTX PRO 6000 Blackwell Workstation Edition. Table metadata: backend `gpu`, x64 `False`, matmul `highest`, n_calls `1000`. Batched metadata: backend `gpu`, x64 `False`, matmul `highest`.

## Accuracy versus CPU float64

35 cases. Gate is max relative error and peak error below 0.1%, and no NaN/Inf. Overall: **ALL PASSED**. Gate failures: 0.

Largest max relative error: `T_m` 6.935e-04 (0.069352%), median 4.553e-06, NaN/Inf 0, gate PASS.

The GPU process printed one `RuntimeWarning: overflow encountered in cast` inside JAX `pxla.py` while building arguments. Every saved output still has `nan_or_inf` 0.

| Operation | Max rel err | Median rel err | NaN/Inf | Gate <0.1% |
|---|---:|---:|---:|---|
| `H_z` | 5.074e-07 | 1.569e-07 | 0 | PASS |
| `D_A_z` | 7.086e-07 | 1.035e-07 | 0 | PASS |
| `D_z` | 4.235e-07 | 1.242e-07 | 0 | PASS |
| `P_L` | 3.300e-06 | 7.433e-07 | 0 | PASS |
| `P_NL` | 3.893e-06 | 6.855e-07 | 0 | PASS |
| `sigma_mz` | 1.106e-06 | 1.937e-07 | 0 | PASS |
| `dndlnm` | 2.929e-05 | 3.033e-06 | 0 | PASS |
| `b1` | 2.327e-06 | 2.372e-07 | 0 | PASS |
| `u_NFW` | 1.594e-04 | 1.177e-06 | 0 | PASS |
| `u_GNFW` | 7.010e-06 | 2.286e-06 | 0 | PASS |
| `u_B16` | 3.598e-05 | 1.194e-06 | 0 | PASS |
| `u_B12` | 6.353e-06 | 1.963e-06 | 0 | PASS |
| `u_HOD` | 1.482e-04 | 1.387e-06 | 0 | PASS |
| `u_S12` | 1.376e-04 | 9.535e-07 | 0 | PASS |
| `u_M21` | 1.398e-04 | 6.794e-06 | 0 | PASS |
| `P_m` | 5.107e-06 | 9.474e-07 | 0 | PASS |
| `B_m` | 8.455e-06 | 1.947e-06 | 0 | PASS |
| `T_m` | 6.935e-04 | 4.553e-06 | 0 | PASS |
| `Cl_gg_lin_limber` | 1.529e-06 | 3.141e-07 | 0 | PASS |
| `Cl_gg_lin_nonlimber` | 3.500e-04 | 4.710e-06 | 0 | PASS |
| `Cl_gg_hod_limber` | 2.626e-06 | 1.361e-06 | 0 | PASS |
| `Cl_yy_gnfw_limber` | 6.447e-06 | 5.187e-06 | 0 | PASS |
| `Cl_gamma_lin_limber` | 1.597e-06 | 4.610e-07 | 0 | PASS |
| `Cl_gamma_hm_limber` | 2.928e-06 | 8.508e-07 | 0 | PASS |
| `Cl_ksz_limber` | 6.193e-06 | 1.962e-06 | 0 | PASS |
| `Cl_cib_limber` | 2.397e-06 | 1.595e-06 | 0 | PASS |
| `T_yy_ll` | 1.458e-05 | 9.266e-06 | 0 | PASS |
| `T_yy_ll_1h` | 1.413e-05 | 9.296e-06 | 0 | PASS |
| `cov_ssc_yy` | 1.320e-05 | 6.453e-06 | 0 | PASS |
| `sigma2_b_disc` | 4.855e-06 | 6.713e-07 | 0 | PASS |
| `corr_3d` | 3.897e-06 | 1.042e-06 | 0 | PASS |
| `corr_angular_gg` | 2.164e-06 | 3.466e-07 | 0 | PASS |
| `grad_cl_yy_wcdm` | 4.115e-06 | 4.115e-06 | 0 | PASS |
| `grad_cl_yy_all` | 5.565e-06 | 4.496e-06 | 0 | PASS |
| `grad_cl_gg_all` | 2.810e-05 | 1.158e-06 | 0 | PASS |

## Table timings (1000 sequential calls)

Wall-clock median, IQR, and compile time from `benchmark/benchmark_tpu_table.py --n-calls 1000`. Every record has finite `median_ms`, `iqr_up_ms`, `iqr_lo_ms`, and `compile_s`, and `has_nan` false. `device_median_ms` is absent on all 33 records: `profile_compiled_fn` keeps trace events whose process name contains `/device:TPU`, and CUPTI subscribe failed on this GPU (`CUPTI_ERROR_INVALID_PARAMETER`). Wall-clock time is the timing result. The TPU median column is the committed TPU v6 lite campaign (`benchmark/tpu_table_results.json`), not a new measurement.

| Operation | Scenario | GPU median ms | IQR up | IQR lo | Compile s | TPU v6 lite median ms | has_nan |
|---|---|---:|---:|---:|---:|---:|---|
| `H_z` | varying | 0.0467 | 0.0013 | 0.0007 | 0.17 | 0.1464 | False |
| `P_L` | varying | 0.0569 | 0.0010 | 0.0008 | 1.39 | 0.1428 | False |
| `sigma_mz` | fixed | 0.0720 | 0.0009 | 0.0007 | 0.94 | 0.1431 | False |
| `sigma_mz` | varying | 0.0773 | 0.0008 | 0.0006 | 0.26 | 0.1744 | False |
| `dndlnm` | fixed | 0.1313 | 0.0011 | 0.0014 | 0.49 | 0.1481 | False |
| `dndlnm` | varying | 0.1372 | 0.0019 | 0.0026 | 0.42 | 0.1870 | False |
| `b1` | fixed | 0.0906 | 0.0016 | 0.0014 | 0.29 | 0.1464 | False |
| `b1` | varying | 0.0993 | 0.0011 | 0.0008 | 0.31 | 0.1684 | False |
| `u_NFW` | fixed | 0.0651 | 0.0007 | 0.0010 | 0.31 | 0.1663 | False |
| `u_NFW` | varying | 0.0673 | 0.0080 | 0.0013 | 0.30 | 0.1930 | False |
| `u_GNFW` | fixed | 0.2082 | 0.0019 | 0.0011 | 0.46 | 0.2530 | False |
| `u_GNFW` | varying | 0.2142 | 0.0011 | 0.0011 | 0.23 | 0.2668 | False |
| `u_B16` | fixed | 1.3725 | 0.0071 | 0.0049 | 1.62 | 0.4916 | False |
| `u_B16` | varying | 1.3729 | 0.0089 | 0.0101 | 0.50 | 0.5048 | False |
| `P_m` | fixed | 0.1558 | 0.0012 | 0.0011 | 0.81 | 0.2420 | False |
| `P_m` | varying | 0.1913 | 0.0030 | 0.0017 | 0.72 | 0.2534 | False |
| `B_m` | fixed | 0.2072 | 0.0029 | 0.0010 | 0.94 | 0.4231 | False |
| `B_m` | varying | 0.2096 | 0.0027 | 0.0020 | 0.95 | 0.4356 | False |
| `T_m` | fixed | 0.2878 | 0.0037 | 0.0055 | 1.44 | 1.0607 | False |
| `T_m` | varying | 0.2961 | 0.0026 | 0.0045 | 1.29 | 1.0954 | False |
| `Cl_gg_lin_limber` | fixed | 0.1688 | 0.0047 | 0.0085 | 1.38 | 0.3494 | False |
| `Cl_gg_lin_limber` | varying | 0.1716 | 0.0068 | 0.0024 | 0.67 | 0.3763 | False |
| `Cl_gg_lin_nonlimber` | fixed | 0.5897 | 0.0097 | 0.0072 | 3.72 | 0.7930 | False |
| `Cl_gg_lin_nonlimber` | varying | 0.5881 | 0.0054 | 0.0130 | 1.89 | 0.8144 | False |
| `Cl_gg_hod_limber` | fixed | 0.2534 | 0.0047 | 0.0018 | 1.52 | 0.4958 | False |
| `Cl_gg_hod_limber` | varying | 0.2641 | 0.0043 | 0.0025 | 1.56 | 0.4924 | False |
| `Cl_yy_gnfw_limber` | fixed | 0.4477 | 0.0039 | 0.0029 | 0.85 | 0.5861 | False |
| `Cl_yy_gnfw_limber` | varying | 0.4528 | 0.0028 | 0.0014 | 0.86 | 0.5978 | False |
| `T_yy_ll` | fixed | 2.2328 | 0.0144 | 0.0121 | 1.53 | 3.6584 | False |
| `T_yy_ll` | varying | 2.2202 | 0.0173 | 0.0115 | 1.17 | 3.6306 | False |
| `T_yy_ll_1h` | fixed | 0.2915 | 0.0076 | 0.0073 | 1.09 | 0.2724 | False |
| `T_yy_ll_1h` | varying | 0.2926 | 0.0039 | 0.0057 | 0.72 | 0.3123 | False |
| `grad_cl_yy_wcdm` | varying | 0.7826 | 0.0038 | 0.0040 | 4.12 | 1.1663 | False |

## Batched C_ell

Three models, batch sizes 1, 2, 4, …, 1024. The script printed no `FAILED` line and did not stop a model early. Each point has finite `total_median_ms`, `per_cosmo_median_ms`, and `throughput_per_s`.

| Model | Batch | Total median ms | Per cosmology ms | Throughput /s | Compile s |
|---|---:|---:|---:|---:|---:|
| `cl_gamma_lin` | 1 | 0.561 | 0.5607 | 1783.4 | 2.44 |
| `cl_gamma_lin` | 2 | 0.560 | 0.2800 | 3571.6 | 2.77 |
| `cl_gamma_lin` | 4 | 0.569 | 0.1424 | 7024.8 | 2.84 |
| `cl_gamma_lin` | 8 | 0.598 | 0.0747 | 13386.4 | 3.54 |
| `cl_gamma_lin` | 16 | 0.651 | 0.0407 | 24580.0 | 3.75 |
| `cl_gamma_lin` | 32 | 0.684 | 0.0214 | 46775.4 | 4.06 |
| `cl_gamma_lin` | 64 | 0.827 | 0.0129 | 77424.2 | 4.78 |
| `cl_gamma_lin` | 128 | 1.076 | 0.0084 | 118930.7 | 4.90 |
| `cl_gamma_lin` | 256 | 1.594 | 0.0062 | 160616.2 | 5.44 |
| `cl_gamma_lin` | 512 | 2.873 | 0.0056 | 178207.3 | 5.77 |
| `cl_gamma_lin` | 1024 | 5.759 | 0.0056 | 177812.5 | 6.59 |
| `cl_gamma_hm` | 1 | 0.640 | 0.6402 | 1562.0 | 2.34 |
| `cl_gamma_hm` | 2 | 0.699 | 0.3495 | 2860.9 | 1.55 |
| `cl_gamma_hm` | 4 | 0.757 | 0.1893 | 5282.5 | 1.77 |
| `cl_gamma_hm` | 8 | 0.870 | 0.1087 | 9198.5 | 3.08 |
| `cl_gamma_hm` | 16 | 1.055 | 0.0659 | 15170.8 | 3.02 |
| `cl_gamma_hm` | 32 | 1.522 | 0.0476 | 21020.5 | 2.93 |
| `cl_gamma_hm` | 64 | 2.353 | 0.0368 | 27199.7 | 3.37 |
| `cl_gamma_hm` | 128 | 4.400 | 0.0344 | 29088.4 | 3.20 |
| `cl_gamma_hm` | 256 | 8.885 | 0.0347 | 28811.2 | 3.18 |
| `cl_gamma_hm` | 512 | 19.287 | 0.0377 | 26546.8 | 4.49 |
| `cl_gamma_hm` | 1024 | 33.470 | 0.0327 | 30594.2 | 4.75 |
| `cl_yy_hm` | 1 | 0.724 | 0.7239 | 1381.3 | 1.50 |
| `cl_yy_hm` | 2 | 0.935 | 0.4674 | 2139.4 | 1.26 |
| `cl_yy_hm` | 4 | 1.252 | 0.3130 | 3195.2 | 1.26 |
| `cl_yy_hm` | 8 | 1.957 | 0.2446 | 4088.3 | 1.50 |
| `cl_yy_hm` | 16 | 4.634 | 0.2896 | 3452.6 | 1.49 |
| `cl_yy_hm` | 32 | 12.165 | 0.3801 | 2630.6 | 1.35 |
| `cl_yy_hm` | 64 | 28.233 | 0.4411 | 2266.8 | 1.60 |
| `cl_yy_hm` | 128 | 58.616 | 0.4579 | 2183.7 | 1.62 |
| `cl_yy_hm` | 256 | 120.864 | 0.4721 | 2118.1 | 1.85 |
| `cl_yy_hm` | 512 | 250.141 | 0.4886 | 2046.8 | 2.48 |
| `cl_yy_hm` | 1024 | 497.798 | 0.4861 | 2057.1 | 2.70 |

