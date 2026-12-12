"""Run DES Y3 3x2pt (MagLim, NLA) + shear-ratio NUTS chains on TPU v6 lite.

Uses the exact model, priors, and likelihood from des_y3_nuts.ipynb with
des_y3_data.npz built from the official DES Y3 MagLim FITS + shear-ratio release.
Uses num_chains=4 (vectorized) to fit comfortably within TPU v6 lite 31.24 GB HBM
(num_chains=8/16 exceed HBM during XLA backward-pass compilation).
"""
import json
import os
import pickle
import time

os.environ.setdefault(
    "HMFAST_DATA_PATH",
    os.path.join(os.path.expanduser("~"), ".cache", "hmfast"),
)
os.chdir("/home/ext_andyxlcnb_gmail_com")

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_default_matmul_precision", "highest")
print("Device:", jax.devices()[0].device_kind, flush=True)

# Load exact halofit, des_cosmology, theory, loglike from des_y3_nuts.ipynb
nb = json.load(open("/home/ext_andyxlcnb_gmail_com/des_y3_nuts.ipynb"))
ns = {}
for idx in (1, 3, 5, 7):
    src = "".join(line for line in nb["cells"][idx]["source"] if not line.strip().startswith("!"))
    exec(src, ns)

BOX = ns["BOX"]
des_cosmology = ns["des_cosmology"]
loglike = ns["loglike"]

import numpyro
import numpyro.distributions as dist
from numpyro.diagnostics import split_gelman_rubin
from numpyro.infer import MCMC, NUTS, init_to_value

FLAT = dict(
    omb=BOX["omega_b"],
    omc=BOX["omega_cdm"],
    h=(0.55, 0.91),
    ns=(0.87, 1.07),
    As9=(0.5, 5.0),
    mnu=(0.06, 0.6),
    A1=(-5.0, 5.0),
    alpha1=(-5.0, 5.0),
    b1=(0.8, 3.0),
    b2=(0.8, 3.0),
    b3=(0.8, 3.0),
    b4=(0.8, 3.0),
)
GAUSS = dict(  # mean, sigma, lower, upper
    dzl1=(-0.009, 0.007, -0.05, 0.05),
    dzl2=(-0.035, 0.011, -0.05, 0.05),
    dzl3=(-0.005, 0.006, -0.05, 0.05),
    dzl4=(-0.007, 0.006, -0.05, 0.05),
    wl1=(0.975, 0.062, 0.1, 1.9),
    wl2=(1.306, 0.093, 0.1, 1.9),
    wl3=(0.87, 0.054, 0.1, 1.9),
    wl4=(0.918, 0.051, 0.1, 1.9),
    dzs1=(0.0, 0.018, -0.1, 0.1),
    dzs2=(0.0, 0.015, -0.1, 0.1),
    dzs3=(0.0, 0.011, -0.1, 0.1),
    dzs4=(0.0, 0.017, -0.1, 0.1),
    m1=(-0.0063, 0.0091, -0.1, 0.1),
    m2=(-0.0198, 0.0078, -0.1, 0.1),
    m3=(-0.0241, 0.0076, -0.1, 0.1),
    m4=(-0.0369, 0.0076, -0.1, 0.1),
)
# Start near the DES Y3 MagLim posterior mode (inside all priors) for faster warmup
START = dict(
    omb=0.02285,
    omc=0.1350,
    h=0.69,
    ns=0.965,
    As9=1.55,
    mnu=0.0773,
    A1=0.2,
    alpha1=-1.0,
    b1=1.45,
    b2=1.75,
    b3=1.80,
    b4=1.90,
    **{k: v[0] for k, v in GAUSS.items()},
)


def model():
    p = {k: numpyro.sample(k, dist.Uniform(*v)) for k, v in FLAT.items()}
    p |= {
        k: numpyro.sample(k, dist.TruncatedNormal(mu, s, low=lo, high=hi))
        for k, (mu, s, lo, hi) in GAUSS.items()
    }
    p["Om"] = numpyro.deterministic("Om", (p["omc"] + p["omb"] + p["mnu"] / 93.14) / p["h"] ** 2)
    p["Ob"] = numpyro.deterministic("Ob", p["omb"] / p["h"] ** 2)
    inside = (p["Om"] >= 0.1) & (p["Om"] <= 0.9) & (p["Ob"] >= 0.03) & (p["Ob"] <= 0.07)
    numpyro.factor("des_prior", jnp.where(inside, -4 * jnp.log(p["h"]), -jnp.inf))
    numpyro.factor("likelihood", loglike(p))


def summarize_chains():
    files = sorted(f for f in os.listdir("chains") if f.startswith("samples") and f.endswith(".npz"))
    if not files:
        return
    keys = list(np.load(f"chains/{files[0]}").files)
    s = {k: np.concatenate([np.load(f"chains/{f}")[k] for f in files], axis=1) for k in keys}
    sigma8_fn = jax.jit(jax.vmap(lambda p: des_cosmology(p).sigma8(0.0)))
    flat_in = {k: jnp.asarray(s[k].ravel(), dtype=jnp.float32) for k in ("Om", "Ob", "h", "ns", "As9", "mnu")}
    s["sigma8"] = np.asarray(sigma8_fn(flat_in)).reshape(s["Om"].shape)
    s["S8"] = s["sigma8"] * np.sqrt(s["Om"] / 0.3)
    print(f"--- Summary after {len(files)} chunks ({s['Om'].shape[0]} chains x {s['Om'].shape[1]} draws) ---", flush=True)
    for k in ("Om", "sigma8", "S8", "A1", "b1", "b2", "b3", "b4"):
        arr = np.asarray(s[k], dtype=np.float64)
        rhat = float(split_gelman_rubin(arr))
        print(f"  {k:7s} = {arr.mean():.4f} +/- {arr.std():.4f}   R-hat {rhat:.4f}", flush=True)


def main():
    os.makedirs("chains", exist_ok=True)
    num_chains = 4
    num_warmup = 250
    num_samples = 100
    n_chunks = 5

    mcmc = MCMC(
        NUTS(model, dense_mass=True, max_tree_depth=6, init_strategy=init_to_value(values=START)),
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        chain_method="vectorized",
        progress_bar=True,
    )
    if os.path.exists("chains/state.pkl"):
        mcmc.post_warmup_state = pickle.load(open("chains/state.pkl", "rb"))
        print("Resuming from chains/state.pkl", flush=True)

    t_all = time.perf_counter()
    for chunk in range(n_chunks):
        t0 = time.perf_counter()
        rng = mcmc.post_warmup_state.rng_key if mcmc.post_warmup_state else jax.random.PRNGKey(0)
        mcmc.run(rng, extra_fields=("diverging", "num_steps", "accept_prob"))
        dt = time.perf_counter() - t0
        mcmc.post_warmup_state = mcmc.last_state
        pickle.dump(jax.device_get(mcmc.last_state), open("chains/state.pkl", "wb"))
        n = len([f for f in os.listdir("chains") if f.startswith("samples") and f.endswith(".npz")])
        samples = jax.device_get(mcmc.get_samples(group_by_chain=True))
        np.savez(f"chains/samples_{n:03d}.npz", **samples)
        ef = jax.device_get(mcmc.get_extra_fields())
        n_div = int(np.sum(ef["diverging"]))
        mean_steps = float(np.mean(ef["num_steps"]))
        mean_acc = float(np.mean(ef["accept_prob"]))
        print(
            f"chunk {n} saved in {dt:.1f}s (total {time.perf_counter()-t_all:.1f}s): "
            f"diverging={n_div}, mean_leapfrog={mean_steps:.1f}, mean_accept={mean_acc:.3f}",
            flush=True,
        )
        summarize_chains()


if __name__ == "__main__":
    main()
