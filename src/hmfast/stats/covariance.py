"""
Angular power spectrum covariances: Gaussian, from the angular power spectra, and connected
non-Gaussian and super-sample, from the halo model.
"""

from functools import partial

import jax
import jax.numpy as jnp
import mcfit
import numpy as np

from hmfast.halos.profiles.hod import GalaxyHODProfile
from hmfast.halos.profiles.profiles_2pt import _fourier_1h_2h_shared
from hmfast.utils import log_interp1d_extrap, pairwise_sum, _interp_uniform_2d

from . import projected_cl as _cl
from .pk import Pk as _Pk


def _log_product(factors, extra_log=0.0):
    """Sign and log-absolute-value of a product, without forming the product.

    A zero factor gives sign 0 and log ``-inf``. A NaN factor stays NaN.
    """
    sign = jnp.ones_like(factors[0])
    log_abs = jnp.zeros_like(factors[0]) + extra_log
    for factor in factors:
        sign = sign * jnp.where(factor < 0.0, -1.0, jnp.where(factor > 0.0, 1.0, factor))
        log_abs = log_abs + jnp.where(factor == 0.0, -jnp.inf, jnp.log(jnp.abs(factor)))
    return sign, log_abs


def _sum_from_logs(sign, log_abs, weight):
    """Sum ``sign * exp(log_abs) * weight`` over axis 0.

    ``weight`` broadcasts over that axis. The exponential is shifted by the
    largest log so values near the float32 floor are not flushed to zero
    before they are added.
    """
    sign = sign * jnp.where(weight < 0.0, -1.0, jnp.where(weight > 0.0, 1.0, weight))
    logs = jnp.where(weight == 0.0, -jnp.inf, log_abs + jnp.log(jnp.abs(weight)))
    has_nan = jnp.any(jnp.isnan(logs), axis=0)
    finite = jnp.isfinite(logs)
    scale = jnp.max(jnp.where(finite, logs, -jnp.inf), axis=0)
    usable = jnp.isfinite(scale)
    scale_safe = jnp.where(usable, scale, 0.0)
    acc = pairwise_sum(jnp.where(finite, sign * jnp.exp(logs - scale_safe), 0.0), axis=0)
    # Combine log(|acc|) with scale_safe before exp so a sum of ~100 sub-1e-38
    # slices whose total is representable in float32 does not flush exp(scale_safe) to 0.
    nonzero = usable & (acc != 0.0)
    safe_abs = jnp.where(nonzero, jnp.abs(acc), 1.0)
    total = jnp.where(nonzero, jnp.sign(acc) * jnp.exp(jnp.log(safe_abs) + scale_safe), 0.0)
    return jnp.where(has_nan, jnp.nan, total)


def _pair_pk(halo_model, tracer_a, tracer_b):
    """Halo-model power spectrum of a tracer pair, the reference of any redshift-space distortion term."""
    pk = _Pk(k_damp=0.01)
    return lambda k, z: (pk.pk_1h(halo_model, k, z, tracer_a.profile, tracer_b.profile)
                         + pk.pk_2h(halo_model, k, z, tracer_a.profile, tracer_b.profile))


def _dPk_response(halo_model, k, z, profile1, profile2=None, include_1h=True, include_2h=True,
                  needs_counterterm1=None, needs_counterterm2=None):
    """
    Halo-model power-spectrum response :math:`\\partial P_{u,v}(k,z) /
    \\partial\\delta_b`, the effective "trispectrum" entering the
    super-sample covariance (Wagner et al. 2015; Takada & Hu 2013):

    .. math::

        \\frac{\\partial P_{u,v}(k,z)}{\\partial\\delta_b} =
        \\left(\\frac{47}{21} - \\frac{1}{3}\\frac{d\\ln P_{\\rm lin}}{d\\ln k}\\right)
        P_{\\rm lin}(k,z)\\, I_1^1(k \\,|\\, u)\\, I_1^1(k \\,|\\, v)
        + I_1^2(k \\,|\\, u, v)

    where :math:`I_1^1` and :math:`I_1^2` are the linearly-biased single- and
    paired-profile mass integrals (:meth:`~hmfast.halos.HaloModel.mass_integral`
    with ``bias_order=1``), the latter the plain product of first moments at
    matching :math:`k` for both legs.

    If :math:`u` or :math:`v` is a discrete number-counts observable
    (a :class:`GalaxyHODProfile`) rather than a continuous field, the
    number-counts counter-term is subtracted:

    .. math::

        \\partial P_{u,v}/\\partial\\delta_b \\; \\mathrel{-}= \\;
        (b_u+b_v)\\,P_{u,v}(k,z), \\qquad
        P_{u,v} = P_{\\rm lin}\\,I_1^1(k\\,|\\,u)\\,I_1^1(k\\,|\\,v) + I_1^{2,\\rm 2pt}(k\\,|\\,u,v)

    where :math:`b_u = I_1^1(k\\,|\\,u)` (only included for number-counts legs) and :math:`I_1^{2,\\rm 2pt}` is the unweighted pair integral
    :meth:`~hmfast.halos.HaloModel.mass_integral` at a shared :math:`k`, which
    uses the 1-halo second moment rather than a naive profile product.

    Parameters
    ----------
    halo_model : HaloModel
    k : float or jnp.ndarray
        Wavenumber grid in :math:`\\mathrm{Mpc}^{-1}`.
    z : float or jnp.ndarray
        Redshift grid.
    profile1 : HaloProfile
        First profile (:math:`u`).
    profile2 : HaloProfile or None, default None
        Second profile (:math:`v`). If None, defaults to ``profile1``.
    include_1h, include_2h : bool, default True
        Whether to keep the terms built from :math:`I_1^2`/:math:`I_1^{2,\\rm 2pt}` (1-halo)
        and from :math:`P_{\\rm lin}` (2-halo) (static).
    needs_counterterm1, needs_counterterm2 : bool or None, default None
        Whether ``profile1``/``profile2`` gets the counter-term; None detects a
        :class:`GalaxyHODProfile` (static).

    Returns
    -------
    array
        Response with shape :math:`(N_k, N_z)`, where singleton dimensions
        are squeezed before return.
    """
    hm = halo_model
    profile2 = profile2 if profile2 is not None else profile1
    if needs_counterterm1 is None:
        needs_counterterm1 = isinstance(profile1, GalaxyHODProfile)
    if needs_counterterm2 is None:
        needs_counterterm2 = isinstance(profile2, GalaxyHODProfile)
    k_arr, z_arr = jnp.atleast_1d(k), jnp.atleast_1d(z)
    nk, nz = len(k_arr), len(z_arr)

    i11_u = jnp.reshape(hm.mass_integral(k_arr, z_arr, profile1, bias_order=1), (nk, nz))
    i11_v = jnp.reshape(hm.mass_integral(k_arr, z_arr, profile2, bias_order=1), (nk, nz))
    # (k, k) rather than a shared k keeps the plain product of first moments, not the 1-halo second moment.
    i12_uv = jnp.reshape(hm.mass_integral((k_arr, k_arr), z_arr, (profile1, profile2), bias_order=1), (nk, nz))
    pk_lin = jnp.reshape(hm.cosmology.pk(k_arr, z_arr, linear=True), (nk, nz))

    # dlnP/dlnk needs a properly resolved k grid -- a finite difference on a sparse query k_arr is inaccurate.
    k_fine = np.geomspace(*hm.cosmology.k_range, hm.cosmology.n_k)
    pk_fine = jnp.reshape(hm.cosmology.pk(k_fine, z_arr, linear=True), (len(k_fine), nz))
    dlnp_fine = jnp.gradient(jnp.log(pk_fine), jnp.log(k_fine), axis=0)
    dlnp_dlnk = jax.vmap(
        lambda dp: jnp.interp(jnp.log(k_arr), jnp.log(k_fine), dp), in_axes=1, out_axes=1
    )(dlnp_fine)

    pk_2h = pk_lin * i11_u * i11_v if include_2h else 0.0
    response = (47.0 / 21.0 - dlnp_dlnk / 3.0) * pk_2h + (i12_uv if include_1h else 0.0)

    if needs_counterterm1 or needs_counterterm2:
        i02_uv = jnp.reshape(hm.mass_integral(k_arr, z_arr, (profile1, profile2), bias_order=0), (nk, nz))
        P_uv = pk_2h + (i02_uv if include_1h else 0.0)
        b_u = i11_u if needs_counterterm1 else 0.0
        b_v = i11_v if needs_counterterm2 else 0.0
        response = response - (b_u + b_v) * P_uv

    return jnp.squeeze(response)


def _dPk_response_2d_k(halo_model, k_2d, z_arr, profile1, profile2=None, *, include_1h=True, include_2h=True,
                       needs_counterterm1=None, needs_counterterm2=None):
    """Vectorized ``_dPk_response`` on per-redshift wavenumbers ``k_2d`` (N_l, N_z), shape (N_l, N_z)."""
    hm = halo_model
    profile2 = profile2 if profile2 is not None else profile1
    if needs_counterterm1 is None:
        needs_counterterm1 = isinstance(profile1, GalaxyHODProfile)
    if needs_counterterm2 is None:
        needs_counterterm2 = isinstance(profile2, GalaxyHODProfile)
    nz = len(z_arr)
    need_ct = needs_counterterm1 or needs_counterterm2

    m_u, w0, w1, _, c0, c1, _ = hm._mass_grid_weights(z_arr, need_b1=True)
    u12, u1, u2 = _fourier_1h_2h_shared(
        hm, profile1, profile2, k_2d, m_u, z_arr, is_2d_k=True, need_1h=(need_ct and include_1h), need_2h=True
    )

    def contract(u_arr, w, c_min):
        val = jnp.sum(u_arr[:, 1:, :] * w[None, :, :], axis=1)
        return val + c_min[None, :] * u_arr[:, 0, :] if hm.hm_consistency else val

    i11_u = contract(u1, w1, c1)
    i11_v = i11_u if u2 is u1 else contract(u2, w1, c1)
    i12_uv = contract(u1 * u2, w1, c1) if include_1h else 0.0

    if include_2h:
        pk_lin = hm.cosmology._pk_2d_k(k_2d, z_arr, linear=True)
        k_fine = np.geomspace(*hm.cosmology.k_range, hm.cosmology.n_k)
        pk_fine = jnp.reshape(hm.cosmology.pk(k_fine, z_arr, linear=True), (len(k_fine), nz))
        lk0 = float(np.log(k_fine[0]))
        dlk = float(np.log(k_fine[-1] / k_fine[0]) / (len(k_fine) - 1))
        dlnp_fine = jnp.gradient(jnp.log(pk_fine), dlk, axis=0)
        dlnp_dlnk = _interp_uniform_2d(
            jnp.log(k_2d), lk0, dlk, dlnp_fine,
            extrap=False, x_last=float(np.log(k_fine[-1])), left=dlnp_fine[0][None, :], right=dlnp_fine[-1][None, :],
        )
        pk_2h = pk_lin * i11_u * i11_v
        response = (47.0 / 21.0 - dlnp_dlnk / 3.0) * pk_2h + i12_uv
    else:
        pk_2h = 0.0
        response = i12_uv

    if need_ct:
        i02_uv = contract(u12, w0, c0) if include_1h else 0.0
        P_uv = pk_2h + i02_uv
        b_u = i11_u if needs_counterterm1 else 0.0
        b_v = i11_v if needs_counterterm2 else 0.0
        response = response - (b_u + b_v) * P_uv

    return response


# ------------------------------------------------------------------
# Gaussian angular power spectrum covariance
# ------------------------------------------------------------------

@jax.jit
def cov_g(l, cl13, cl24=None, cl14=None, cl23=None, *, f_sky=1.0, delta_l=1.0):
    """
    Gaussian covariance between two angular power spectra
    :math:`C_{\\ell}^{12}` and :math:`C_{\\ell}^{34}`,

    .. math::

        {\\rm Cov}(\\ell_1, \\ell_2) =
        \\frac{\\delta_{\\ell_1 \\ell_2}}{(2\\ell_1 + 1)\\, f_{\\rm sky}\\, \\Delta\\ell}
        \\left[\\tilde C_{\\ell_1}^{13} \\tilde C_{\\ell_1}^{24} + \\tilde C_{\\ell_1}^{14} \\tilde C_{\\ell_1}^{23}\\right],

    where :math:`\\tilde C_\\ell^{ij} = C_\\ell^{ij} + N_\\ell^{ij}` includes any noise. The spectra can come
    from :func:`~hmfast.stats.cl`, :func:`~hmfast.stats.cl_linbias` or elsewhere. Each argument pairs one
    tracer of :math:`C^{12}` with one of :math:`C^{34}`; for the variance of a cross spectrum
    :math:`C^{12}`, for instance, pass ``cl11``, ``cl22`` and ``cl12``.

    Parameters
    ----------
    l : float or jnp.ndarray
        Multipoles (bin centres), scalar or shape :math:`(N_\\ell,)`.
    cl13 : float or jnp.ndarray
        :math:`\\tilde C_\\ell^{13}` at ``l``, with noise added if any.
    cl24 : float or jnp.ndarray or None, default None
        :math:`\\tilde C_\\ell^{24}`. If None, defaults to ``cl13``.
    cl14 : float or jnp.ndarray or None, default None
        :math:`\\tilde C_\\ell^{14}`. If None, defaults to ``cl13``.
    cl23 : float or jnp.ndarray or None, default None
        :math:`\\tilde C_\\ell^{23}`. If None, defaults to (the resolved) ``cl14``.
    f_sky : float, default 1.0
        Observed sky fraction.
    delta_l : float or jnp.ndarray, default 1.0
        Bin width, scalar or shape :math:`(N_\\ell,)`.

    Returns
    -------
    cov : jnp.ndarray
        Diagonal covariance with shape :math:`(N_\\ell, N_\\ell)`, where singleton
        dimensions get squeezed before return.
    """
    l = jnp.atleast_1d(l)
    cl24 = cl13 if cl24 is None else cl24
    cl14 = cl13 if cl14 is None else cl14
    cl23 = cl14 if cl23 is None else cl23

    var = (cl13 * cl24 + cl14 * cl23) / ((2.0 * l + 1.0) * f_sky * delta_l)
    return jnp.squeeze(jnp.diag(jnp.broadcast_to(var, l.shape)))


# ------------------------------------------------------------------
# Connected (non-Gaussian) angular power spectrum covariance
# ------------------------------------------------------------------

@partial(jax.jit, static_argnames=("n_z",))
def cov_cng(tk, halo_model, l1, l2, tracer1, tracer2=None, tracer3=None, tracer4=None, *, n_z=100,
            f_sky=1.0):
    """
    Connected non-Gaussian covariance between two angular power spectra
    :math:`C_{\\ell_1}^{12}` and :math:`C_{\\ell_2}^{34}`,

    .. math::

        {\\rm Cov}(\\ell_1, \\ell_2) = \\frac{T_{\\ell_1 \\ell_2}}{4\\pi f_{\\rm sky}},

    where :math:`T_{\\ell_1 \\ell_2}` is the angular trispectrum, in the Limber approximation

    .. math::

        T_{\\ell_1 \\ell_2} = \\int d\\chi\\,
        \\frac{W_1(\\chi)\\, W_2(\\chi)\\, W_3(\\chi)\\, W_4(\\chi)}{\\chi^6}\\,
        T\\!\\left(k_1 = \\frac{\\ell_1 + 1/2}{\\chi}, k_2 = \\frac{\\ell_2 + 1/2}{\\chi}, z(\\chi)\\right),

    with :math:`W_i` the tracer kernels and :math:`T` the halo-model trispectrum,
    with the terms selected by ``tk``.

    Parameters
    ----------
    tk : Tk
        Trispectrum object; ``tk.include_1h``/``include_2h``/``include_3h``/``include_4h`` select the terms.
    halo_model : HaloModel
        Halo model object.
    l1, l2 : float or jnp.ndarray
        Multipoles of the first and second angular power spectrum, scalar or
        shapes :math:`(N_{\\ell_1},)` and :math:`(N_{\\ell_2},)`.
    tracer1 : Tracer
        First tracer of the :math:`C_{\\ell_1}` pair.
    tracer2 : Tracer or None, default None
        Second tracer of the :math:`C_{\\ell_1}` pair. If None, defaults to ``tracer1``.
    tracer3 : Tracer or None, default None
        First tracer of the :math:`C_{\\ell_2}` pair. If None, defaults to ``tracer1``.
    tracer4 : Tracer or None, default None
        Second tracer of the :math:`C_{\\ell_2}` pair. If None, defaults to (the resolved) ``tracer3``.
    n_z : int, default 100
        Number of redshift nodes, over the range inferred from all four tracers
        as in :func:`~hmfast.stats.cl`.
    f_sky : float, default 1.0
        Observed sky fraction.

    Returns
    -------
    cov : jnp.ndarray
        Covariance with shape :math:`(N_{\\ell_1}, N_{\\ell_2})`, where singleton
        dimensions get squeezed before return.
    """
    hm = halo_model
    l1, l2 = jnp.atleast_1d(l1), jnp.atleast_1d(l2)
    tracer2 = tracer2 if tracer2 is not None else tracer1
    tracer3 = tracer3 if tracer3 is not None else tracer1
    tracer4 = tracer4 if tracer4 is not None else tracer3
    z, z_gl_w, (kernels12, kernels34) = _cl._limber_kernels(
        hm.cosmology, ((tracer1, tracer2), (tracer3, tracer4)), (l1, l2),
        (_pair_pk(hm, tracer1, tracer2), _pair_pk(hm, tracer3, tracer4)), n_z,
    )

    chi = hm.cosmology.angular_diameter_distance(z) * (1.0 + z)
    k1_2d = (l1[:, None] + 0.5) / chi[None, :]
    k2_2d = (l2[:, None] + 0.5) / chi[None, :]
    T = jnp.moveaxis(
        tk._tk_tot_2d_k(
            hm, k1_2d, k2_2d, z, tracer1.profile, tracer2.profile, tracer3.profile, tracer4.profile,
            l1=l1, l2=l2, chi=chi,
        ),
        -1, 0,
    )  # (Nz, N_l1, N_l2)
    volume = jnp.atleast_1d(hm.cosmology.comoving_volume_element(z))
    # chi**8 and the four kernels sit many decades apart. Form the product (and
    # 1/(4 pi f_sky)) in log space so float32 does not flush intermediate values
    # to zero before the line-of-sight sum.
    signs, logs = _log_product(
        (T, kernels12[:, :, None], kernels34[:, None, :], volume[:, None, None]),
        extra_log=-8.0 * jnp.log(chi)[:, None, None] - jnp.log(4.0 * jnp.pi * f_sky),
    )
    cov = _sum_from_logs(signs, logs, z_gl_w[:, None, None])

    return jnp.squeeze(cov)


# ------------------------------------------------------------------
# Super-sample covariance
# ------------------------------------------------------------------

# Decades of power-law P_lin below the emulator's k_min: the output radii then reach ~1e6 Mpc, past chi(z) * pi.
_DISC_VAR_LOW_K_DECADES = 2


def _disc_var_transform(cosmology):
    """The disc-variance transform and its input k grid, the cosmology's extended below k_min at the same log spacing."""
    k_grid = np.geomspace(*cosmology.k_range, cosmology.n_k)
    dlnk = np.log(k_grid[1] / k_grid[0])
    n_low = int(np.ceil(_DISC_VAR_LOW_K_DECADES * np.log(10.0) / dlnk))
    k_ext = np.concatenate([k_grid[0] * np.exp(dlnk * np.arange(-n_low, 0)), k_grid])
    # Build eagerly even when first reached inside jit: mcfit needs a concrete grid to plan on.
    with jax.ensure_compile_time_eval():
        # Same as Cosmology's TophatVar, but dim=2 (disc window) instead of dim=3 (sphere).
        disc_var = mcfit.mcfit(k_ext, mcfit.kernels.Mellin_TophatSq(2), q=1.5, lowring=True, backend='jax')
        disc_var.prefac *= disc_var.x**2 / (2.0 * jnp.pi)
    return partial(disc_var, extrap=True), k_ext


@jax.jit
def sigma2_b_disc(cosmology, z, *, f_sky=1.0):
    """
    Variance of the linear density field over a circular footprint of sky
    fraction :math:`f_{\\rm sky}`, entering :func:`cov_ssc`,

    .. math::

        \\sigma_B^2(z) = \\int_0^\\infty \\frac{k\\,dk}{2\\pi}\\,
        P_{\\rm lin}(k, z)\\, \\left[\\frac{2 J_1(kR)}{kR}\\right]^2,
        \\qquad R(z) = \\chi(z) \\arccos(1 - 2 f_{\\rm sky}),

    by an FFTLog transform.

    Parameters
    ----------
    cosmology : Cosmology
        Cosmology object.
    z : float or jnp.ndarray
        Redshifts, scalar or shape :math:`(N_z,)`.
    f_sky : float, default 1.0
        Observed sky fraction.

    Returns
    -------
    sigma2_b : jnp.ndarray
        Footprint variance with shape :math:`(N_z,)`, where singleton dimensions
        get squeezed before return.
    """
    z_arr = jnp.atleast_1d(z)
    k_grid = np.geomspace(*cosmology.k_range, cosmology.n_k)
    pk_grid = jnp.reshape(cosmology.pk(k_grid, z_arr, linear=True), (len(k_grid), len(z_arr)))
    transform, k_ext = _disc_var_transform(cosmology)
    # Power-law continuation of P_lin below k_min, whatever the cosmology returns there.
    pk_ext = jax.vmap(lambda pk_i: log_interp1d_extrap(k_ext, k_grid, pk_i), in_axes=1, out_axes=1)(pk_grid)

    R_grid, var_grid = jax.vmap(transform, in_axes=1, out_axes=(0, 0))(pk_ext)
    R_grid = R_grid[0]  # same R grid for every z -- only depends on k_grid

    chi = cosmology.angular_diameter_distance(z_arr) * (1.0 + z_arr)
    R_target = chi * jnp.arccos(1.0 - 2.0 * f_sky)

    ln_var = jax.vmap(
        lambda r_i, var_i: jnp.interp(jnp.log(r_i), jnp.log(R_grid), jnp.log(var_i))
    )(R_target, var_grid)

    return jnp.squeeze(jnp.exp(ln_var))


@partial(jax.jit, static_argnames=("n_z", "counterterms"))
def cov_ssc(pk, halo_model, l1, l2, tracer1, tracer2=None, tracer3=None, tracer4=None, *, n_z=100,
            f_sky=1.0, sigma2_b=None, counterterms=None):
    """
    Super-sample covariance between two angular power spectra
    :math:`C_{\\ell_1}^{12}` and :math:`C_{\\ell_2}^{34}`, from density modes larger
    than the survey footprint. In the Limber approximation

    .. math::

        {\\rm Cov}(\\ell_1, \\ell_2) = \\int d\\chi\\,
        \\frac{W_1(\\chi)\\, W_2(\\chi)\\, W_3(\\chi)\\, W_4(\\chi)}{\\chi^4}\\,
        \\sigma_B^2(z)\\,
        \\frac{\\partial P_{12}(k_1, z)}{\\partial \\delta_b}\\,
        \\frac{\\partial P_{34}(k_2, z)}{\\partial \\delta_b},

    with :math:`k_i = (\\ell_i + 1/2)/\\chi`, :math:`W_i` the tracer kernels and
    :math:`\\sigma_B^2(z)` the variance of the background mode over the footprint
    (:func:`sigma2_b_disc` by default). The halo-model response of a profile pair
    :math:`(u, v)` (Takada & Hu 2013) is

    .. math::

        \\frac{\\partial P_{uv}}{\\partial \\delta_b} =
        \\left(\\frac{47}{21} - \\frac{1}{3}\\frac{d\\ln P_{\\rm lin}}{d\\ln k}\\right) P_{2h}
        + I_1^2(k \\,|\\, u, v)
        - \\left(\\theta_u b_u + \\theta_v b_v\\right) P_{uv},

    where :math:`I_1^2` is the bias-weighted 1-halo integral, :math:`b_u(k, z)` the
    large-scale bias of :math:`u`, :math:`P_{uv} = P_{\\rm lin} b_u b_v + I_1^{2,\\rm 2pt}(k \\,|\\, u, v)`
    with :math:`I_1^{2,\\rm 2pt}` the halo's 2-point pair integral (the profile product for
    continuous fields), and :math:`\\theta_u \\in \\{0, 1\\}` switches on the number-count
    counter-term (see ``counterterms``).

    Parameters
    ----------
    pk : Pk
        Power spectrum object; ``pk.include_1h``/``include_2h`` select the terms of the response.
    halo_model : HaloModel
        Halo model object.
    l1, l2 : float or jnp.ndarray
        Multipoles of the first and second angular power spectrum, scalar or
        shapes :math:`(N_{\\ell_1},)` and :math:`(N_{\\ell_2},)`.
    tracer1 : Tracer
        First tracer of the :math:`C_{\\ell_1}` pair.
    tracer2 : Tracer or None, default None
        Second tracer of the :math:`C_{\\ell_1}` pair. If None, defaults to ``tracer1``.
    tracer3 : Tracer or None, default None
        First tracer of the :math:`C_{\\ell_2}` pair. If None, defaults to ``tracer1``.
    tracer4 : Tracer or None, default None
        Second tracer of the :math:`C_{\\ell_2}` pair. If None, defaults to (the resolved) ``tracer3``.
    n_z : int, default 100
        Number of redshift nodes, over the range inferred from all four tracers
        as in :func:`~hmfast.stats.cl`.
    f_sky : float, default 1.0
        Observed sky fraction, used only by the default ``sigma2_b``.
    sigma2_b : tuple of jnp.ndarray or None, default None
        :math:`\\sigma_B^2(z)` tabulated as ``(z, sigma2_b)``, each of shape :math:`(N,)`,
        linearly interpolated in :math:`z` and held constant beyond the ends.
        For gradients with respect to cosmology, compute it from the same ``Cosmology``.
        If None, :func:`sigma2_b_disc` for a circular footprint of ``f_sky``.
    counterterms : tuple of 4 bool or None, default None
        :math:`\\theta` for ``tracer1``..``tracer4``, e.g. ``(1, 1, 0, 0)`` (static).
        If None, a tracer gets the counter-term if its profile is a
        :class:`GalaxyHODProfile`.

    Returns
    -------
    cov : jnp.ndarray
        Covariance with shape :math:`(N_{\\ell_1}, N_{\\ell_2})`, where singleton
        dimensions get squeezed before return.
    """
    hm = halo_model
    same_l = l1 is l2
    l1, l2 = jnp.atleast_1d(l1), jnp.atleast_1d(l2)
    tracer2 = tracer2 if tracer2 is not None else tracer1
    tracer3 = tracer3 if tracer3 is not None else tracer1
    tracer4 = tracer4 if tracer4 is not None else tracer3
    z, z_gl_w, (kernels12, kernels34) = _cl._limber_kernels(
        hm.cosmology, ((tracer1, tracer2), (tracer3, tracer4)), (l1, l2),
        (_pair_pk(hm, tracer1, tracer2), _pair_pk(hm, tracer3, tracer4)), n_z,
    )
    if counterterms is None:
        counterterms = (None,) * 4
    elif len(counterterms) != 4:
        raise ValueError(f"counterterms must have one entry per tracer (4); got {counterterms!r}.")
    ct1, ct2, ct3, ct4 = (None if c is None else bool(c) for c in counterterms)
    if sigma2_b is None:
        sigma2_b_z = jnp.atleast_1d(sigma2_b_disc(hm.cosmology, z, f_sky=f_sky))
    else:
        sigma2_b_z = jnp.interp(z, jnp.asarray(sigma2_b[0]), jnp.asarray(sigma2_b[1]))

    chi = hm.cosmology.angular_diameter_distance(z) * (1.0 + z)
    volume = jnp.atleast_1d(hm.cosmology.comoving_volume_element(z))
    k1_2d = (l1[:, None] + 0.5) / chi[None, :]
    response1 = _dPk_response_2d_k(
        hm, k1_2d, z, tracer1.profile, tracer2.profile, include_1h=pk.include_1h, include_2h=pk.include_2h,
        needs_counterterm1=ct1, needs_counterterm2=ct2,
    ).T  # (Nz, N_l1)
    if same_l and tracer1 is tracer3 and tracer2 is tracer4 and ct1 == ct3 and ct2 == ct4:
        response2 = response1
    else:
        k2_2d = (l2[:, None] + 0.5) / chi[None, :]
        response2 = _dPk_response_2d_k(
            hm, k2_2d, z, tracer3.profile, tracer4.profile, include_1h=pk.include_1h, include_2h=pk.include_2h,
            needs_counterterm1=ct3, needs_counterterm2=ct4,
        ).T  # (Nz, N_l2)

    # Pass response1 and response2 separately so their product (~1e-40 for tSZ)
    # does not underflow float32 before entering log space.
    # No 1/(4*pi*f_sky) prefactor: the footprint enters only through sigma2_b.
    signs, logs = _log_product(
        (response1[:, :, None], response2[:, None, :], kernels12[:, :, None], kernels34[:, None, :],
         volume[:, None, None], sigma2_b_z[:, None, None]),
        extra_log=-6.0 * jnp.log(chi)[:, None, None],
    )
    cov = _sum_from_logs(signs, logs, z_gl_w[:, None, None])

    return jnp.squeeze(cov)
