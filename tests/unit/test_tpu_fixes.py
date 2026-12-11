"""Unit tests for TPU interpolation, 2D-k dispatch, ede:v3 registration, and non-Limber shared D(k,z)."""

import jax.numpy as jnp
import numpy as np

from hmfast.cosmology import Cosmology, CosmoPowerCosmology
from hmfast.stats import cl_linbias
from hmfast.tracers import GalaxyTracer
from hmfast.utils import _cubic_interp_shared, _cubic_interp_uniform


def test_cubic_interp_shared_matches_uniform_2d_and_3d():
    rng = np.random.default_rng(42)
    fp2 = jnp.asarray(rng.normal(size=(71, 64)), dtype=jnp.float32)
    x2 = jnp.linspace(-0.1, 3.6, 120, dtype=jnp.float32)
    got2 = _cubic_interp_shared(x2, 0.0, 0.05, fp2, fp2[0], fp2[-1])
    ref2 = _cubic_interp_uniform(jnp.broadcast_to(x2[:, None], (120, 64)), 0.0, 0.05, fp2, fp2[0], fp2[-1])
    np.testing.assert_allclose(np.asarray(got2), np.asarray(ref2), rtol=1e-5, atol=1e-5)

    fp3 = jnp.asarray(rng.normal(size=(20, 4, 5)), dtype=jnp.float32)
    x3 = jnp.linspace(-0.2, 2.2, 35, dtype=jnp.float32)
    got3 = _cubic_interp_shared(x3, 0.0, 0.1, fp3, fp3[0], fp3[-1])
    ref3 = _cubic_interp_uniform(jnp.broadcast_to(x3[:, None, None], (35, 4, 5)), 0.0, 0.1, fp3, fp3[0], fp3[-1])
    np.testing.assert_allclose(np.asarray(got3), np.asarray(ref3), rtol=1e-5, atol=1e-5)


def test_pk_2d_k_opt_in_dispatch():
    called_2d = {"flag": False}

    def pk_nl(k, z, _params):
        if k.ndim == 2:
            called_2d["flag"] = True
            return k * (1.0 + z[None, :])
        return k[:, None] * (1.0 + z[None, :])

    pk_nl.supports_k_2d = True
    cosmo = Cosmology(
        lambda z, _: jnp.full_like(z, 70.0),
        lambda k, z, _: k[:, None] * (1.0 + z[None, :]),
        lambda z, _: 1000.0 * z,
        pk_nl,
        lambda z, _: 1.0 / (1.0 + z),
    )
    k_2d = jnp.ones((5, 4), dtype=jnp.float32)
    z = jnp.array([0.1, 0.2, 0.3, 0.4], dtype=jnp.float32)
    out = cosmo._pk_2d_k(k_2d, z, linear=False)
    assert called_2d["flag"]
    assert out.shape == (5, 4)
    np.testing.assert_allclose(np.asarray(out), np.asarray(k_2d * (1.0 + z[None, :])), rtol=1e-6)


def test_ede_v3_registered_and_finite():
    cosmo = CosmoPowerCosmology("ede:v3", f_ede=0.001, m_ncdm=0.02, ncdm_mode="m")
    hz = cosmo.hubble_parameter(jnp.array([0.0, 0.5, 1.0]))
    assert np.all(np.isfinite(np.asarray(hz)))


def test_nonlimber_auto_matches_identical_pair():
    cosmo = CosmoPowerCosmology("ede:v3", f_ede=0.001, m_ncdm=0.02, ncdm_mode="m")
    z = jnp.linspace(0.01, 1.5, 60)
    nz = jnp.exp(-0.5 * ((z - 0.5) / 0.2) ** 2)
    nz = nz / jnp.trapezoid(nz, z)
    t1 = GalaxyTracer(dndz=(z, nz), bias=(z, 1.5 * jnp.ones_like(z)), has_rsd=True)
    t2 = GalaxyTracer(dndz=(z, nz), bias=(z, 1.5 * jnp.ones_like(z)), has_rsd=True)
    ell = jnp.geomspace(2.0, 200.0, 20)
    cl_auto = cl_linbias(cosmo, ell, t1, None, n_z=100, linear=True, l_limber=1e9)
    cl_pair = cl_linbias(cosmo, ell, t1, t2, n_z=100, linear=True, l_limber=1e9)
    np.testing.assert_allclose(np.asarray(cl_auto), np.asarray(cl_pair), rtol=1e-5)
