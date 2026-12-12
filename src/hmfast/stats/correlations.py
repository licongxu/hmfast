"""
Real-space correlation functions: FFTLog transforms of a tabulated 3D power
spectrum or angular power spectrum, from any source (``Cosmology.pk``,
``Pk.pk_tot``, ``cl``, ``cl_linbias``, ...).
"""

import functools

import jax
import jax.numpy as jnp
import mcfit
import numpy as np

from hmfast.precision import numpy_real_dtype


# Bessel order of the flat-sky Hankel kernel for each angular correlation type.
_ANGULAR_NU = {"NN": 0, "NG": 2, "GG+": 0, "GG-": 4}


def _log_grid(x, name):
    """Return ``x`` as a concrete 1D numpy array, checking it is log-uniformly spaced."""
    try:
        x64 = np.asarray(x, dtype=np.float64)
    except jax.errors.TracerArrayConversionError:
        raise ValueError(
            f"`{name}` must be concrete (e.g. a numpy array), not traced: the FFTLog plan is built from its values."
        ) from None
    if x64.ndim != 1 or x64.size < 2 or np.any(x64 <= 0):
        raise ValueError(f"`{name}` must be a 1D array of at least 2 positive values.")
    # Validate log-uniformity in float64 before casting; float32 rounding of
    # np.geomspace adds ~1e-6 jitter to np.diff(np.log(x)).
    dlnx = np.diff(np.log(x64))
    if not np.allclose(dlnx, dlnx[0], rtol=1e-6, atol=0.0):
        raise ValueError(f"`{name}` must be log-uniformly spaced, e.g. np.geomspace({x64[0]:g}, {x64[-1]:g}, {x64.size}).")
    return x64


@functools.lru_cache(maxsize=None)
def _transform(kind, x_bytes, nu, extrap):
    """Jitted mcfit transform along axis 0, built once per grid outside any trace."""
    x = np.frombuffer(x_bytes, dtype=np.float64).astype(numpy_real_dtype(), copy=False)
    # mcfit plans on concrete values, so keep its setup concrete even when first reached under a trace.
    with jax.ensure_compile_time_eval():
        if kind == "P2xi":
            T = mcfit.P2xi(x, lowring=True, backend="jax")
        else:
            T = mcfit.C2w(x, nu=nu, lowring=True, backend="jax")
    return jax.jit(functools.partial(T, axis=0, extrap=extrap))


def _fftlog_interp(kind, x, f, y, nu, extrap):
    """Transform ``f`` (tabulated on ``x`` along axis 0) and interpolate the result onto ``y``."""
    f = jnp.asarray(f)
    if f.shape[0] != x.size:
        raise ValueError(f"Leading axis of the input ({f.shape[0]}) must match the grid length ({x.size}).")
    trailing = f.shape[1:]
    y_native, g_native = _transform(kind, x.tobytes(), nu, bool(extrap))(f.reshape(x.size, -1))

    # Linear in the output against ln y rather than log-log, so sign changes are safe
    ln_y, ln_y_native = jnp.log(jnp.atleast_1d(y)), jnp.log(y_native)
    g = jax.vmap(lambda col: jnp.interp(ln_y, ln_y_native, col), in_axes=1, out_axes=1)(g_native)
    return jnp.squeeze(g.reshape(ln_y.shape + trailing))


def corr_3d(cosmology, k, pk, r, *, extrapolate=True):
    """
    3D correlation function of a tabulated power spectrum,

    .. math::

        \\xi(r) = \\frac{1}{2\\pi^2} \\int dk\\, k^2\\, P(k)\\, j_0(kr),

    by an FFTLog transform interpolated onto ``r``. Works for matter power
    spectra (:meth:`~hmfast.cosmology.Cosmology.pk`) and halo-model power
    spectra (:class:`~hmfast.stats.Pk`).

    Parameters
    ----------
    cosmology : Cosmology
        Cosmology object.
    k : array-like
        Wavenumbers in :math:`\\mathrm{Mpc}^{-1}`, shape :math:`(N_k,)`;
        concrete, positive and log-uniformly spaced.
    pk : jnp.ndarray
        Power spectrum in :math:`\\mathrm{Mpc}^3` on ``k``, shape :math:`(N_k,)` at
        one redshift or :math:`(N_k, N_z)` at :math:`N_z` redshifts.
    r : float or jnp.ndarray
        Comoving separations in :math:`\\mathrm{Mpc}`, scalar or shape :math:`(N_r,)`.
        Only reliable well inside :math:`[1/k_{\\max}, 1/k_{\\min}]`; FFTLog rings near the edges.
    extrapolate : bool
        If True (default), ``pk`` is extended as a power law beyond the ends of ``k`` before the transform;
        if False, it is padded with zeros.

    Returns
    -------
    xi : jnp.ndarray
        Correlation function with shape :math:`(N_r, N_z)`, where singleton
        dimensions get squeezed before return.
    """
    k = _log_grid(k, "k")
    return _fftlog_interp("P2xi", k, pk, r, 0, extrapolate)


@functools.lru_cache(maxsize=None)
def _fullsky_proj_np(type, l_bytes, th_bytes, binned):
    """Precompute exact (N_out, N_l) linear projection W = M^T S in host float64.

    Collapses the full-sky Wigner-d kernel M (Fang, Eifler & Krause 2020) and the
    Keys cubic spline interpolation S onto integer multipoles l = 0..floor(l[-1])
    into a single dense matrix of shape (N_out, len(l)). Computing both in host
    float64 avoids float32 cancellation in 1 - cos(theta)^2 and eliminates large
    integer-ell gathers during JIT compilation and reverse-mode differentiation.
    """
    l_grid = np.frombuffer(l_bytes, dtype=np.float64)
    th = np.frombuffer(th_bytes, dtype=np.float64)
    lmax = int(l_grid[-1])
    x = np.cos(th)
    n_x = x.size
    P = np.empty((lmax + 2, n_x), dtype=np.float64)
    dP = np.empty((lmax + 2, n_x), dtype=np.float64)
    p0 = np.ones(n_x, dtype=np.float64)
    p1 = np.ones(n_x, dtype=np.float64)
    d0 = np.zeros(n_x, dtype=np.float64)
    d1 = np.zeros(n_x, dtype=np.float64)
    for ell in range(lmax + 2):
        P[ell] = p1
        dP[ell] = d1
        p_next = ((2.0 * ell + 1.0) * x * p1 - ell * p0) / (ell + 1.0)
        d_next = d0 + (2.0 * ell + 1.0) * p1
        p0, p1 = p1, p_next
        d0, d1 = d1, d_next

    l = np.arange(lmax + 1, dtype=np.float64)[:, None]
    Pm = np.concatenate([P[:1], P[:-2]], axis=0)
    Pl = P[:-1]
    Pp = P[1:]
    dPm = np.concatenate([np.zeros_like(dP[:1]), dP[:-2]], axis=0)
    dPl = dP[:-1]
    sgn = {"GG+": 1.0, "GG-": -1.0}.get(type, 0.0)
    if binned:
        if type == "NN":
            F = (Pp - Pm) / (2.0 * l + 1.0)
        elif type == "NG":
            F = (l + 2.0 / (2.0 * l + 1.0)) * Pm + (2.0 - l) * x * Pl - 2.0 / (2.0 * l + 1.0) * Pp
        else:
            F = (
                -l * (l - 1.0) / 2.0 * ((l + 2.0 / (2.0 * l + 1.0)) * Pm + (2.0 - l) * x * Pl - 2.0 / (2.0 * l + 1.0) * Pp)
                + (4.0 - l) * dPl
                + (l + 2.0) * (x * dPm - Pm)
                + sgn * (2.0 * (l - 1.0) * (x * dPl - Pl) - 2.0 * (l + 2.0) * dPm)
            )
        K = (F[:, 1:] - F[:, :-1]) / (x[1:] - x[:-1])
    else:
        P2l = 2.0 * x * dPl - l * (l + 1.0) * Pl
        P2m = 2.0 * x * dPm - (l - 1.0) * l * Pm
        s = np.sin(th) ** 2
        if type == "NN":
            K = Pl
        elif type == "NG":
            K = P2l
        else:
            K = (
                -((l - 4.0) / s + l * (l - 1.0) / 2.0) * P2l
                + (l + 2.0) * x / s * P2m
                + sgn * 2.0 / s * ((l - 1.0) * x * P2l - (l + 2.0) * P2m)
            )
    f4 = np.where(l >= 2.0, (l - 1.0) * l * (l + 1.0) * (l + 2.0), 1.0)
    if type == "NN":
        norm = np.ones_like(l)
    elif type == "NG":
        norm = np.where(l >= 2.0, 1.0 / np.sqrt(f4), 0.0)
    else:
        norm = np.where(l >= 2.0, 2.0 / f4, 0.0)
    M = (2.0 * l + 1.0) / (4.0 * np.pi) * norm * K  # (lmax+1, n_out)

    # Fold Keys cubic interpolation (matching cubic_interp_uniform) into W = M^T @ S
    n = l_grid.size
    ln_l0 = float(np.log(l_grid[0]))
    dln_l = float((np.log(l_grid[-1]) - ln_l0) / (n - 1))
    ell_arr = np.arange(lmax + 1, dtype=np.float64)
    active = ell_arr >= l_grid[0]
    ell_act = np.clip(ell_arr[active], l_grid[0], l_grid[-1])
    M_act = M[active]  # (n_act, n_out)
    t = (np.log(ell_act) - ln_l0) / dln_l

    W = np.zeros((M.shape[1], n), dtype=np.float64)
    cubic_mask = (t >= 1.0) & (t <= n - 2.0)
    if np.any(cubic_mask):
        tc = t[cubic_mask]
        Mc = M_act[cubic_mask]  # (nc, n_out)
        ic = np.clip(np.floor(tc).astype(np.int64), 1, n - 3)
        d = tc - ic
        w0 = 0.5 * d * (-1.0 + d * (2.0 - d))
        w1 = 1.0 + 0.5 * d * d * (-5.0 + 3.0 * d)
        w2 = 0.5 * d * (1.0 + d * (4.0 - 3.0 * d))
        w3 = 0.5 * d * d * (-1.0 + d)
        for idx, wt in ((ic - 1, w0), (ic, w1), (ic + 1, w2), (ic + 2, w3)):
            np.add.at(W.T, idx, Mc * wt[:, None])
    lin_mask = ~cubic_mask
    if np.any(lin_mask):
        tl = t[lin_mask]
        Ml = M_act[lin_mask]
        jl = np.clip(np.floor(tl).astype(np.int64), 0, n - 2)
        dj = np.clip(tl - jl, 0.0, 1.0)
        np.add.at(W.T, jl, Ml * (1.0 - dj)[:, None])
        np.add.at(W.T, jl + 1, Ml * dj[:, None])
    return W.astype(numpy_real_dtype(), copy=False)


def corr_angular(cosmology, l, cl, theta, *, type="NN", extrapolate=True, fullsky=False, bin_average=False):
    """
    Flat-sky angular correlation function of a tabulated angular power spectrum,

    .. math::

        \\xi(\\theta) = \\int \\frac{d\\ell\\, \\ell}{2\\pi}\\, C_\\ell\\, J_\\nu(\\ell\\theta),

    by an FFTLog transform interpolated onto ``theta``, with
    :math:`\\nu = 0, 2, 0, 4` for ``type`` = NN (e.g. :math:`w(\\theta)`),
    NG (:math:`\\gamma_t`), GG+ (:math:`\\xi_+`), GG- (:math:`\\xi_-`).
    Works for halo-model (:func:`~hmfast.stats.cl`) and linear-bias
    (:func:`~hmfast.stats.cl_linbias`) angular power spectra.

    .. warning::

        This is the flat-sky (small-angle) approximation: sub-percent below a
        few degrees, increasingly wrong above. Do not use it for large-angle
        measurements without checking against a full-sky Legendre sum.

    For clustering at large ``theta``, compute :math:`C_\\ell` with
    ``l_limber > 0``, since Limber is inaccurate at low :math:`\\ell`. Shear
    :math:`C_\\ell` vanish at :math:`\\ell \\le 1`, so with ``extrapolate=True`` start ``l`` at
    :math:`\\ell \\ge 2`; power-law extrapolation of a zero gives NaN.

    Parameters
    ----------
    cosmology : Cosmology
        Cosmology object.
    l : array-like
        Multipoles, shape :math:`(N_\\ell,)`; concrete, positive and log-uniformly spaced.
    cl : jnp.ndarray
        Angular power spectrum on ``l``, shape :math:`(N_\\ell,)` for one spectrum
        or :math:`(N_\\ell, N_c)` for :math:`N_c` spectra stacked as columns
        (e.g. tomographic bin pairs).
    theta : float or jnp.ndarray
        Angular separations in degrees, scalar or shape :math:`(N_\\theta,)`. Only reliable
        well inside :math:`[1/\\ell_{\\max}, 1/\\ell_{\\min}]` (radians); FFTLog rings near the edges.
    type : str, default "NN"
        Spin combination; ``type`` ∈ {"NN", "NG", "GG+", "GG-"} (static).
    extrapolate : bool
        If True (default), ``cl`` is extended as a power law beyond the ends of ``l`` before the transform;
        if False, it is padded with zeros.

    Returns
    -------
    xi : jnp.ndarray
        Correlation function with shape :math:`(N_\\theta, N_c)`, where singleton
        dimensions get squeezed before return.
    """
    if type not in _ANGULAR_NU:
        raise ValueError(f"type must be one of {sorted(_ANGULAR_NU)}; got {type!r}.")
    l = _log_grid(l, "l")
    if not (fullsky or bin_average):
        return _fftlog_interp("C2w", l, cl, jnp.deg2rad(theta), _ANGULAR_NU[type], extrapolate)

    if bin_average and not fullsky:
        raise ValueError("bin_average requires fullsky=True; average flat-sky points directly instead.")
    try:
        th = np.deg2rad(np.atleast_1d(np.asarray(theta, dtype=np.float64)))
    except jax.errors.TracerArrayConversionError:
        raise ValueError("`theta` must be concrete with fullsky=True.") from None
    if np.any(th <= 0) or np.any(th >= np.pi) or (bin_average and (th.size < 2 or np.any(np.diff(th) <= 0))):
        raise ValueError("`theta` must lie in (0, 180) degrees, and be increasing edges with bin_average.")
    if l.size < 4:
        raise ValueError("`l` needs at least 4 multipoles with fullsky=True.")

    trailing, cl_arr = jnp.shape(cl)[1:], jnp.asarray(cl).reshape(l.size, -1)
    W = jnp.asarray(_fullsky_proj_np(type, l.tobytes(), th.tobytes(), bool(bin_average)))
    return jnp.squeeze((W @ cl_arr).reshape(W.shape[:1] + trailing))
