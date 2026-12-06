import jax
import jax.numpy as jnp

from .cib import CIBProfile
from .hod import GalaxyHODProfile
from .matter import NFWMatterProfile


def _profile_fourier_2d_k(halo_model, profile, k_2d, m, z):
    """Evaluate ``profile.fourier`` on per-redshift wavenumbers ``k_2d`` (N_l, N_z), shape (N_l, N_m, N_z)."""
    fn = getattr(profile, "_fourier_2d_k", None)
    if fn is not None:
        return fn(halo_model, k_2d, m, z)
    n_l, n_m = k_2d.shape[0], len(m)
    return jax.vmap(
        lambda ki, zi: jnp.reshape(profile.fourier(halo_model, ki, m, zi), (n_l, n_m)),
        in_axes=(1, 0), out_axes=2,
    )(k_2d, z)


def _fourier_2pt_hod(halo_model, profile1, profile2, k, m, z):
    k = jnp.atleast_1d(k)
    m = jnp.atleast_1d(m)
    z = jnp.atleast_1d(z)

    ns1 = jnp.atleast_1d(profile1.n_sat(halo_model, m))
    ns2 = jnp.atleast_1d(profile2.n_sat(halo_model, m))
    ng1 = jnp.atleast_1d(profile1.ng_bar(halo_model, z))
    ng2 = ng1 if profile2 is profile1 else jnp.atleast_1d(profile2.ng_bar(halo_model, z))

    # Unit-mass NFW satellite profile, shared by both legs.
    u1 = u2 = jnp.reshape(NFWMatterProfile().fourier(halo_model, k, m, z), (len(k), len(m), len(z))) * ((halo_model.cosmology.rho_x(0.0, "matter") * 1e-12) / (m * 1e-12))[None, :, None]

    sat_sat = ns1[None, :, None] * ns2[None, :, None] * u1 * u2
    sat_cen = ns1[None, :, None] * u1 + ns2[None, :, None] * u2
    return jnp.squeeze((sat_sat + sat_cen) / (ng1[None, None, :] * ng2[None, None, :]))


def _fourier_2pt_cib(halo_model, profile1, profile2, k, m, z):
    k = jnp.atleast_1d(k)
    m = jnp.atleast_1d(m)
    z = jnp.atleast_1d(z)

    ls1 = jnp.reshape(profile1.l_sat(halo_model, m, z), (len(m), len(z)))
    lc1 = jnp.reshape(profile1.l_cen(halo_model, m, z), (len(m), len(z)))
    ls2 = ls1 if profile2 is profile1 else jnp.reshape(profile2.l_sat(halo_model, m, z), (len(m), len(z)))
    lc2 = lc1 if profile2 is profile1 else jnp.reshape(profile2.l_cen(halo_model, m, z), (len(m), len(z)))

    # Unit-mass NFW satellite profile, shared by both legs.
    u1 = u2 = jnp.reshape(NFWMatterProfile().fourier(halo_model, k, m, z), (len(k), len(m), len(z))) * ((halo_model.cosmology.rho_x(0.0, "matter") * 1e-12) / (m * 1e-12))[None, :, None]

    prefactor = 1.0 / (4.0 * jnp.pi) ** 2
    sat_sat = ls1[None, :, :] * ls2[None, :, :] * u1 * u2
    sat_cen = ls1[None, :, :] * lc2[None, :, :] * u1
    cen_sat = ls2[None, :, :] * lc1[None, :, :] * u2
    return jnp.squeeze(prefactor * (sat_sat + sat_cen + cen_sat))


def _fourier_2pt(halo_model, profile1, profile2, k, m, z):
    """
    Transitional helper for 1-halo Fourier-space second moments.

    This private API is intended to replace the legacy central/satellite split
    in the halo-model 1-halo term. For now it supports special handling only
    for HOD x HOD and CIB x CIB. Mixed HOD x CIB pairs fall back to the
    product of the two first moments.
    """
    k = jnp.atleast_1d(k)
    m = jnp.atleast_1d(m)
    z = jnp.atleast_1d(z)

    if isinstance(profile1, GalaxyHODProfile) and isinstance(profile2, GalaxyHODProfile):
        return _fourier_2pt_hod(halo_model, profile1, profile2, k, m, z)

    if isinstance(profile1, CIBProfile) and isinstance(profile2, CIBProfile):
        return _fourier_2pt_cib(halo_model, profile1, profile2, k, m, z)

    u1 = jnp.reshape(profile1.fourier(halo_model, k, m, z), (len(k), len(m), len(z)))
    u2 = u1 if profile2 is profile1 else jnp.reshape(profile2.fourier(halo_model, k, m, z), (len(k), len(m), len(z)))
    return jnp.squeeze(u1 * u2)


def _fourier_1h_2h_shared(halo_model, profile1, profile2, k_or_k2d, m, z, *, is_2d_k=False, need_1h=True, need_2h=True):
    """Compute ``(u12, u1, u2)`` sharing profile and NFW evaluations across 1-halo and 2-halo terms.

    Returns arrays of shape ``(N_k, N_m, N_z)`` (or ``None`` for unused terms).
    """
    m, z = jnp.atleast_1d(m), jnp.atleast_1d(z)
    if is_2d_k:
        n_k = k_or_k2d.shape[0]
        eval_u_nfw = lambda: NFWMatterProfile()._unit_fourier_2d_k(halo_model, k_or_k2d, m, z)
        eval_prof = lambda p: _profile_fourier_2d_k(halo_model, p, k_or_k2d, m, z)
    else:
        k = jnp.atleast_1d(k_or_k2d)
        n_k = len(k)
        eval_u_nfw = lambda: (
            jnp.reshape(NFWMatterProfile().fourier(halo_model, k, m, z), (n_k, len(m), len(z)))
            * ((halo_model.cosmology.rho_x(0.0, "matter") * 1e-12) / (m * 1e-12))[None, :, None]
        )
        eval_prof = lambda p: jnp.reshape(p.fourier(halo_model, k, m, z), (n_k, len(m), len(z)))

    if isinstance(profile1, GalaxyHODProfile) and isinstance(profile2, GalaxyHODProfile):
        u_m = eval_u_nfw()
        ns1 = jnp.atleast_1d(profile1.n_sat(halo_model, m))
        ns2 = ns1 if profile2 is profile1 else jnp.atleast_1d(profile2.n_sat(halo_model, m))
        ng1 = jnp.atleast_1d(profile1.ng_bar(halo_model, z))
        ng2 = ng1 if profile2 is profile1 else jnp.atleast_1d(profile2.ng_bar(halo_model, z))
        ns1_u = ns1[None, :, None] * u_m
        ns2_u = ns1_u if profile2 is profile1 else ns2[None, :, None] * u_m
        u12 = (ns1_u * ns2_u + ns1_u + ns2_u) / (ng1[None, None, :] * ng2[None, None, :]) if need_1h else None
        if need_2h:
            nc1 = jnp.atleast_1d(profile1.n_cen(halo_model, m))
            u1 = (nc1[None, :, None] + ns1_u) / ng1[None, None, :]
            if profile2 is profile1:
                u2 = u1
            else:
                nc2 = jnp.atleast_1d(profile2.n_cen(halo_model, m))
                u2 = (nc2[None, :, None] + ns2_u) / ng2[None, None, :]
        else:
            u1 = u2 = None
        return u12, u1, u2

    if isinstance(profile1, CIBProfile) and isinstance(profile2, CIBProfile):
        u_m = eval_u_nfw()
        ls1 = jnp.reshape(profile1.l_sat(halo_model, m, z), (len(m), len(z)))
        lc1 = jnp.reshape(profile1.l_cen(halo_model, m, z), (len(m), len(z)))
        ls2 = ls1 if profile2 is profile1 else jnp.reshape(profile2.l_sat(halo_model, m, z), (len(m), len(z)))
        lc2 = lc1 if profile2 is profile1 else jnp.reshape(profile2.l_cen(halo_model, m, z), (len(m), len(z)))
        ls1_u = ls1[None, :, :] * u_m
        ls2_u = ls1_u if profile2 is profile1 else ls2[None, :, :] * u_m
        inv4pi = 1.0 / (4.0 * jnp.pi)
        u12 = (inv4pi * inv4pi) * (ls1_u * ls2_u + ls1_u * lc2[None, :, :] + ls2_u * lc1[None, :, :]) if need_1h else None
        if need_2h:
            u1 = inv4pi * (lc1[None, :, :] + ls1_u)
            u2 = u1 if profile2 is profile1 else inv4pi * (lc2[None, :, :] + ls2_u)
        else:
            u1 = u2 = None
        return u12, u1, u2

    u1 = eval_prof(profile1)
    u2 = u1 if profile2 is profile1 else eval_prof(profile2)
    u12 = u1 * u2 if need_1h else None
    return u12, (u1 if need_2h else None), (u2 if need_2h else None)