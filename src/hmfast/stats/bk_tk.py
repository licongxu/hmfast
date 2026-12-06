from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from hmfast.utils import pairwise_sum



# -------------------------
# Perturbation theory helpers
# -------------------------
def _F2(k1, k2, mu):
    """Leading-order SPT kernel F2 (EdS approximation)."""
    k1_over_k2 = jnp.where(k2 == 0.0, 0.0, k1 / k2)
    k2_over_k1 = jnp.where(k1 == 0.0, 0.0, k2 / k1)
    return 5.0 / 7.0 + 0.5 * (k1_over_k2 + k2_over_k1) * mu + 2.0 / 7.0 * mu ** 2

@jax.jit
def _mu(k1, k2, k3):
    """Cosine between k1 and k2 given opposite side k3."""
    den = 2.0 * k1 * k2
    return jnp.where(
        den == 0.0,
        0.0,
        (k3 ** 2 - k1 ** 2 - k2 ** 2) / den
    )

@jax.jit
def _ksum(k1, k2, mu):
    """Magnitude of the vector sum of k1, k2 given the cosine of the angle between them."""
    return jnp.sqrt(k1 ** 2 + k2 ** 2 + 2.0 * k1 * k2 * mu)


def _check_bk_inputs(k1, k2, mu12):
    """k1, k2 must be positive wavenumbers; mu12 must be a genuine cosine.

    Validated with numpy rather than jnp: a jnp comparison inside a jit trace is staged
    into the jaxpr even for concrete inputs, so the bool() below would see a tracer and
    make every caller un-jittable. Traced inputs carry no values to check and are
    skipped.
    """
    if any(isinstance(x, jax.core.Tracer) for x in (k1, k2, mu12)):
        return
    if np.any(np.asarray(k1) <= 0.0) or np.any(np.asarray(k2) <= 0.0):
        raise ValueError("k1 and k2 must be positive.")
    if np.any(np.abs(np.asarray(mu12)) > 1.0):
        raise ValueError("mu12 must be in [-1, 1].")


# Trispectrum tree-level helpers (4-halo term)
#
# The 4-halo trispectrum term needs the tree-level kernel angle-averaged over
# the relative orientation of the k_u and k_v leg pairs -- a genuinely free
# angle in the parallelogram configuration, unlike the bispectrum's triangle
# angle which is fixed by k1,k2,k3. This is new numerical machinery not
# needed elsewhere in hmfast: a fixed-order Gauss-Legendre quadrature over
# theta in [0, pi], evaluating the tree-level trispectrum kernel of
# Takada & Hu (2013), Eq. 30 (arXiv:1302.6994).
def _theta_quadrature(n_theta):
    """cos(theta) nodes and weights (summing to 1) of an n_theta-point Gauss-Legendre average over theta in [0, pi]."""
    x, w = np.polynomial.legendre.leggauss(n_theta)
    return np.cos(0.5 * np.pi * (x + 1.0)), 0.5 * w


def _theta_half_quadrature(n_theta):
    """Half-range Gauss-Legendre nodes on [0, pi/2] pairing theta with pi - theta.

    Precomputing cos(theta), sin(theta), cos^2(theta/2) and sin^2(theta/2) in host float64
    avoids 1 - cos^2(theta) and 1 + cos(theta) cancellation in float32 near theta = 0 or pi.
    Works for both even and odd n_theta.
    """
    x, w = np.polynomial.legendre.leggauss(n_theta)
    theta = 0.5 * np.pi * (x + 1.0)
    n_half = (n_theta + 1) // 2
    th = theta[:n_half]
    w_half = w[:n_half].copy()  # 2 * 0.5 * w_i for paired nodes
    if n_theta % 2 == 1:
        w_half[-1] *= 0.5  # unpaired midpoint theta = pi/2
    return (
        jnp.asarray(np.cos(th)),
        jnp.asarray(np.sin(th)),
        jnp.asarray(np.cos(0.5 * th) ** 2),
        jnp.asarray(np.sin(0.5 * th) ** 2),
        jnp.asarray(w_half),
    )


def _f2_pm(rad, c_b, ch2_b, sh2_b):
    """Exact cancellation-free F2(k_leg, |k_leg +- k_other|, mu) for paired (+c, -c).

    Algebraically simplifies F2(1, sqrt(1 + r^2 +- 2rc), mu) and factors out
    sin^2(theta/2) and cos^2(theta/2) so r = 1, theta -> 0 has zero cancellation.
    """
    s_sc = jnp.where(rad > 1.0, 1.0 / rad, 1.0)
    rs = rad * s_sc
    d_p = (s_sc - rs) ** 2 + 4.0 * s_sc * rs * ch2_b
    d_m = (s_sc - rs) ** 2 + 4.0 * s_sc * rs * sh2_b
    num_p = rs * rs * (ch2_b * (3.0 - 10.0 * c_b) / 7.0 - 0.5 * (rad - 1.0) * c_b)
    num_m = rs * rs * (sh2_b * (3.0 + 10.0 * c_b) / 7.0 + 0.5 * (rad - 1.0) * c_b)
    return (
        jnp.where(d_p > 0.0, num_p / d_p, 13.0 / 28.0),
        jnp.where(d_m > 0.0, num_m / d_m, 13.0 / 28.0),
    )


def _kr_pm(k_b, kp_b, ch2_b, sh2_b):
    """Exact cancellation-free |k + k'| for paired (+c, -c) using half-angle identities."""
    diff2 = (k_b - kp_b) ** 2
    four_kkp = 4.0 * k_b * kp_b
    return jnp.sqrt(diff2 + four_kkp * ch2_b), jnp.sqrt(diff2 + four_kkp * sh2_b)


def _log_pk_table(hm, z_arr):
    """Linear log P(k, z) tabulated on cosmology's log-uniform k grid."""
    k_tab = np.geomspace(*hm.cosmology.k_range, hm.cosmology.n_k)
    lp_tab = jnp.log(jnp.reshape(hm.cosmology.pk(jnp.asarray(k_tab), z_arr, linear=True), (len(k_tab), len(z_arr))))
    return k_tab, lp_tab


def _dlogp_pair(k_tab, lp_tab, k0, d_p, d_m, d_sum):
    """Accurate (ln P(k0 e^{d_p}) - ln P(k0), ln P(k0 e^{d_m}) - ln P(k0), their sum).

    Evaluates slopes on the uniform ln(k) grid so tiny offsets d ~ 1/r never cancel
    against ln(k0), and combines the symmetric sum via d_sum = d_p + d_m ~ O(1/r^2).
    """
    n_k = len(k_tab)
    lk_min = float(np.log(k_tab[0]))
    dlk = float(np.log(k_tab[1] / k_tab[0]))
    lk_tab = jnp.asarray(np.log(k_tab))
    slopes = (lp_tab[1:] - lp_tab[:-1]) / dlk

    lk_b = jnp.broadcast_to(jnp.log(k0), d_p.shape)
    u0 = (lk_b - lk_min) / dlk
    i0 = jnp.clip(jnp.floor(u0).astype(jnp.int32), 0, n_k - 2)
    s0 = slopes[i0]
    rem0 = lk_b - lk_tab[i0]

    def eval_branch(delta):
        u1 = (lk_b + delta - lk_min) / dlk
        i1 = jnp.clip(jnp.floor(u1).astype(jnp.int32), 0, n_k - 2)
        same = (i1 == i0)[..., None]
        s1 = slopes[i1]
        kink = jnp.where(
            same,
            0.0,
            (lp_tab[i1] - lp_tab[i0]) + s1 * (lk_b - lk_tab[i1])[..., None] - s0 * rem0[..., None],
        )
        ds = jnp.where(same, 0.0, s1 - s0)
        val = kink + s1 * delta[..., None]
        return val, kink, ds

    a, kink_p, ds_p = eval_branch(d_p)
    b, kink_m, ds_m = eval_branch(d_m)
    apb = kink_p + kink_m + s0 * d_sum[..., None] + ds_p * d_p[..., None] + ds_m * d_m[..., None]
    return a, b, apb


def _A_sym_large_r(rad, c_b, s_b):
    """Exact rational (A(r, +c) + A(r, -c))/2 - (7/9)*r^2*(2c^2 - 1) for r > 10.

    All O(r^2) and O(r) cancelling terms vanish identically by algebra, leaving an O(1)
    expression with zero cancellation even at r = 1e4 in float32.
    """
    ss = 1.0 / (rad * rad)
    y = c_b * c_b
    s2 = s_b * s_b
    c0 = -7.0 / 9.0 + (14.0 / 9.0) * y
    c1 = -136.0 / 63.0 + (430.0 / 63.0) * y - (88.0 / 9.0) * y * y
    c2 = -212.0 / 147.0 + (40.0 / 441.0) * y + (88.0 / 49.0) * y * y + (128.0 / 9.0) * y ** 3
    c3 = 212.0 / 441.0 - (122.0 / 63.0) * y - (1336.0 / 441.0) * y * y - (1856.0 / 147.0) * y ** 3
    c4 = 239.0 / 441.0 + (782.0 / 441.0) * y + (656.0 / 147.0) * y * y
    dd = (1.0 - ss) ** 2 + 4.0 * ss * s2
    return (c4 + ss * (c3 + ss * (c2 + ss * (c1 + ss * c0)))) / (dd * dd)


def _f2_sq_EO(rad, c_b, ch2_b, sh2_b):
    """Even and odd parts E = (f2_+^2 + f2_-^2)/2, O = (f2_+^2 - f2_-^2)/2 without cancellation for r > 10."""
    s = 1.0 / rad
    s2 = s * s
    d_p = (1.0 - s) ** 2 + 4.0 * s * ch2_b
    d_m = (1.0 - s) ** 2 + 4.0 * s * sh2_b
    dd = d_p * d_m
    t0 = 3.0 / 14.0 - (5.0 / 7.0) * c_b ** 2
    t1 = 0.5 * rad * c_b
    f_sum = (2.0 * t0 * (1.0 + s2) + 4.0 * s * c_b * t1) / dd
    f_dif = (-4.0 * s * c_b * t0 - 2.0 * (1.0 + s2) * t1) / dd
    return 0.25 * (f_sum ** 2 + f_dif ** 2), 0.5 * f_sum * f_dif


@partial(jax.jit, static_argnums=2)
def _X3(k, kp, n_theta):
    """
    Closed-form, angle-averaged tree-level F3-type kernel entering the
    "1113" diagram of the 4-halo trispectrum, following Eq. 30 of
    Takada & Hu (2013). Depends only on the ratio r = kp/k.

    ``k``, ``kp`` : (Nk,), (Nkp,) independent arrays, broadcast into an
    (Nk, Nkp) grid of pairs. Returns an (Nk, Nkp) array, not squeezed --
    this is only ever used as an internal building block of ``Tk.tk_4h``.
    """
    r = kp[None, :] / k[:, None]              # (Nk, Nkp)
    cth, wgt = _theta_quadrature(n_theta)
    cth, wgt = cth[None, None, :], wgt[None, None, :]   # (1, 1, N_theta)

    r_b = r[:, :, None]  # (Nk, Nkp, 1)
    kr = _ksum(k[:, None, None], kp[None, :, None], cth)  # (Nk, Nkp, N_theta)
    intd = (
        (5.0 * r_b + (7.0 - 2.0 * r_b ** 2) * cth) / (1.0 + r_b ** 2 + 2.0 * r_b * cth)
        * (3.0 / 7.0 * r_b + 0.5 * (1.0 + r_b ** 2) * cth + 4.0 / 7.0 * r_b * cth ** 2)
    )
    intd = jnp.where(kr == 0.0, 0.0, intd)

    isotropized = jnp.sum(intd * wgt, axis=2)  # (Nk, Nkp)
    return -7.0 / 4.0 * (1.0 + r ** 2) + isotropized



# Shared angle-averaging helper for the Tk kernels

def _kr_pkr_half(hm, k, kp, z_arr, ch2_b, sh2_b):
    """Paired (+c, -c) cancellation-free kr and P_lin(kr) arrays for the half-range theta grid."""
    k_b, kp_b = k[:, None, None], kp[None, :, None]
    kr_p, kr_m = _kr_pm(k_b, kp_b, ch2_b, sh2_b)
    nz = len(z_arr)
    kr_both = jnp.concatenate([kr_p.ravel(), kr_m.ravel()])
    pkr_both = jnp.reshape(hm.cosmology.pk(kr_both, z_arr, linear=True), (2,) + kr_p.shape + (nz,))
    return k_b, kp_b, kr_p, kr_m, pkr_both[0], pkr_both[1]


def _tree_level_trispectrum(hm, k, kp, z_arr, n_theta):
    """Parallelogram tree-level trispectrum, cancellation-free in both equal-k and squeezed regimes.

    Pairs (+cos theta, -cos theta) on the half-range quadrature grid. For moderate ratios
    (0.1 <= k'/k <= 10), combines the 1122 diagrams into 8 P(k_r) (P(k) F2_k + P(k') F2_p)^2
    and factors out sin^2(theta/2) at k = k'. For squeezed ratios (k'/k > 10 or k/k' > 10),
    replaces the O(r^2)-cancelling 1113+1122 pieces with the exact rational _A_sym_large_r
    and the identity (e^a - 1) + (e^b - 1) = (e^{a+b} - 1) - (e^a - 1)(e^b - 1), preserving
    full float32 precision even at r = 1e4.
    """
    c_pos, s_pos, ch2, sh2, w_pos = _theta_half_quadrature(n_theta)
    c_b = c_pos[None, None, :]
    s_b = s_pos[None, None, :]
    ch2_b = ch2[None, None, :]
    sh2_b = sh2[None, None, :]
    w_b = w_pos[None, None, :, None]

    k_b, kp_b, kr_p, kr_m, pkr_p, pkr_m = _kr_pkr_half(hm, k, kp, z_arr, ch2_b, sh2_b)
    n_z = len(z_arr)
    pk = jnp.reshape(hm.cosmology.pk(k, z_arr, linear=True), (len(k), 1, 1, n_z))
    pkp = jnp.reshape(hm.cosmology.pk(kp, z_arr, linear=True), (1, len(kp), 1, n_z))

    r_b = kp_b / k_b
    ri_b = k_b / kp_b
    f2k_p, f2k_m = _f2_pm(r_b, c_b, ch2_b, sh2_b)
    f2p_p, f2p_m = _f2_pm(ri_b, c_b, ch2_b, sh2_b)

    def intd_minus_closed_pm(rad):
        s_sc = jnp.where(rad > 1.0, 1.0 / rad, 1.0)
        rs = rad * s_sc
        d_p = (s_sc - rs) ** 2 + 4.0 * s_sc * rs * ch2_b
        d_m = (s_sc - rs) ** 2 + 4.0 * s_sc * rs * sh2_b
        num_p = (5.0 * rad + (7.0 - 2.0 * rad * rad) * c_b) * s_sc
        ang_p = ((3.0 / 7.0) * rad + 0.5 * (1.0 + rad * rad) * c_b + (4.0 / 7.0) * rad * c_b * c_b) * s_sc
        num_m = ((rad - 1.0) * (2.0 * rad + 7.0) + 2.0 * (7.0 - 2.0 * rad * rad) * sh2_b) * s_sc
        ang_m = (-0.5 * (rad - 1.0) ** 2 + sh2_b * (1.0 + rad * rad - (16.0 / 7.0) * rad * (1.0 - sh2_b))) * s_sc
        i_p = jnp.where(d_p > 0.0, num_p * ang_p / d_p, 0.0)
        i_m = jnp.where(d_m > 0.0, num_m * ang_m / d_m, 0.0)
        return 0.5 * (i_p + i_m) - 1.75 * (1.0 + rad * rad)

    ic_u = intd_minus_closed_pm(r_b)[..., None]
    ic_v = intd_minus_closed_pm(ri_b)[..., None]

    # Moderate-ratio form (exact cancellation-free through r = 1)
    t_direct = (
        pk ** 2 * (4.0 / 9.0) * pkp * ic_u
        + pkp ** 2 * (4.0 / 9.0) * pk * ic_v
        + 4.0 * (
            pkr_p * (pk * f2k_p[..., None] + pkp * f2p_p[..., None]) ** 2
            + pkr_m * (pk * f2k_m[..., None] + pkp * f2p_m[..., None]) ** 2
        )
    )

    # Squeezed-ratio form (r > 10 or 1/r > 10): exact rational A_sym + compensated expm1 sum
    k_tab, lp_tab = _log_pk_table(hm, z_arr)

    def exact_deltas(m_ratio):
        m = jnp.minimum(m_ratio, 0.5)
        m2 = m * m
        dp = 0.5 * jnp.log1p(m * (m + 2.0 * c_b))
        dm = 0.5 * jnp.log1p(m * (m - 2.0 * c_b))
        dsum = 0.5 * jnp.log1p(m2 * (2.0 * (1.0 - 2.0 * c_b ** 2) + m2))
        return dp, dm, dsum

    r_u_safe = jnp.where(r_b > 10.0, r_b, 20.0)
    dp_u, dm_u, dsum_u = exact_deltas(ri_b)
    a_u, b_u, apb_u = _dlogp_pair(k_tab, lp_tab, kp[None, :, None], dp_u, dm_u, dsum_u)
    Eu, Ou = _f2_sq_EO(r_u_safe, c_b, ch2_b, sh2_b)
    ep_u, em_u = jnp.expm1(a_u), jnp.expm1(b_u)
    bu_sq = pkp * (
        _A_sym_large_r(r_u_safe, c_b, s_b)[..., None]
        + 4.0 * ((jnp.expm1(apb_u) - ep_u * em_u) * Eu[..., None] + (ep_u - em_u) * Ou[..., None])
    )
    t_sq_u = (
        pk ** 2 * bu_sq
        + pkp ** 2 * ((4.0 / 9.0) * pk * ic_v + 4.0 * (pkr_p * f2p_p[..., None] ** 2 + pkr_m * f2p_m[..., None] ** 2))
        + 8.0 * pk * pkp * (pkr_p * (f2k_p * f2p_p)[..., None] + pkr_m * (f2k_m * f2p_m)[..., None])
    )

    r_v_safe = jnp.where(ri_b > 10.0, ri_b, 20.0)
    dp_v, dm_v, dsum_v = exact_deltas(r_b)
    a_v, b_v, apb_v = _dlogp_pair(k_tab, lp_tab, k[:, None, None], dp_v, dm_v, dsum_v)
    Ev, Ov = _f2_sq_EO(r_v_safe, c_b, ch2_b, sh2_b)
    ep_v, em_v = jnp.expm1(a_v), jnp.expm1(b_v)
    bv_sq = pk * (
        _A_sym_large_r(r_v_safe, c_b, s_b)[..., None]
        + 4.0 * ((jnp.expm1(apb_v) - ep_v * em_v) * Ev[..., None] + (ep_v - em_v) * Ov[..., None])
    )
    t_sq_v = (
        pkp ** 2 * bv_sq
        + pk ** 2 * ((4.0 / 9.0) * pkp * ic_u + 4.0 * (pkr_p * f2k_p[..., None] ** 2 + pkr_m * f2k_m[..., None] ** 2))
        + 8.0 * pk * pkp * (pkr_p * (f2k_p * f2p_p)[..., None] + pkr_m * (f2k_m * f2p_m)[..., None])
    )

    sq_u = (r_b > 10.0)[..., None]
    sq_v = (ri_b > 10.0)[..., None]
    integrand = jnp.where(sq_u, t_sq_u, jnp.where(sq_v, t_sq_v, t_direct))
    return jnp.sum(w_b * integrand, axis=2)


# -------------------------
# Halo model bispectrum
# -------------------------

class Bk:
    """
    Halo model bispectrum.

    .. math::

        B(k_1, k_2, k_3, z) = B_{1h} + B_{2h} + B_{3h}

    where the three terms are built from the generalised halo-model mass
    integral

    .. math::

        I_\\mu^\\beta(k_1, \\dots, k_\\mu, z) = \\int d\\ln M\\,
        \\frac{dn}{d\\ln M}\\, b_\\beta(M, z) \\prod_{i=1}^{\\mu} u_i(k_i \\,|\\, M, z)

    where :math:`\\mu` is the number of profiles/wavenumbers in the
    product, :math:`b_\\beta` is the :math:`\\beta`-th order halo bias
    (:math:`b_0 = 1` unweighted, :math:`b_1` linear, :math:`b_2`
    quadratic), and :math:`u_i` are the Fourier-space profiles (first
    moments). See :meth:`bk_1h`, :meth:`bk_2h` and :meth:`bk_3h` for how
    each term is assembled from :math:`I_\\mu^\\beta`.

    .. note::

        This implementation is limited to profiles whose 3-point function
        within a single halo reduces to the product of their (1-point)
        Fourier-space profiles, i.e. :math:`u_{123}(k_1,k_2,k_3 \\,|\\, M) =
        u_1(k_1 \\,|\\, M)\\, u_2(k_2 \\,|\\, M)\\, u_3(k_3 \\,|\\, M)`. This holds
        for matter density and electron pressure/density profiles, but
        not in general for profiles with non-trivial intra-halo occupancy
        statistics such as HOD or CIB.

    Attributes
    ----------
    include_1h : bool
        Whether :meth:`bk_tot` includes the 1-halo term.
    include_2h : bool
        Whether :meth:`bk_tot` includes the 2-halo term.
    include_3h : bool
        Whether :meth:`bk_tot` includes the 3-halo term.
    k_damp : float
        Damping wavenumber in :math:`\\mathrm{Mpc}^{-1}` for :meth:`bk_1h`'s
        low-k suppression factor.
    """

    def __init__(self, *, include_1h=True, include_2h=True, include_3h=True, k_damp=0.01):
        """
        Parameters
        ----------
        include_1h : bool, default True
            Whether :meth:`bk_tot` includes the 1-halo term.
        include_2h : bool, default True
            Whether :meth:`bk_tot` includes the 2-halo term.
        include_3h : bool, default True
            Whether :meth:`bk_tot` includes the 3-halo term.
        k_damp : float, default 0.01
            Damping wavenumber in :math:`\\mathrm{Mpc}^{-1}` for :meth:`bk_1h`'s
            low-k suppression factor.
        """
        self.include_1h = include_1h
        self.include_2h = include_2h
        self.include_3h = include_3h
        self.k_damp = jnp.asarray(k_damp)

    def _tree_flatten(self):
        return (self.k_damp,), (self.include_1h, self.include_2h, self.include_3h)

    @classmethod
    def _tree_unflatten(cls, aux_data, children):
        obj = cls.__new__(cls)
        (obj.k_damp,) = children
        obj.include_1h, obj.include_2h, obj.include_3h = aux_data
        return obj

    # ------------------------------------------------------------------
    # 1-halo term
    # ------------------------------------------------------------------

    def bk_1h(self, halo_model, k1, k2, mu12, z, profile1, profile2=None, profile3=None):
        """
        1-halo bispectrum term.


        .. math::

            B_{1h}(k_1, k_2, k_3, z) = I_3^0(k_1, k_2, k_3, z)

        where :math:`I_3^0` is the unweighted (:math:`\\beta=0`) triple mass
        integral :math:`I_\\mu^\\beta` with :math:`\\mu=3`.

        A low-k suppression factor :math:`1 - e^{-(k_{\\min}/k_{\\mathrm{damp}})^2}`
        is applied at the smallest wavenumber of the triplet.

        Parameters
        ----------
        halo_model : HaloModel
        k1, k2 : float or jnp.ndarray
            Two triangle sides in :math:`\\mathrm{Mpc}^{-1}`. Must be the same size.
        mu12 : float or jnp.ndarray
            Cosine of the angle between the :math:`k_1` and :math:`k_2`
            vectors. Must be a scalar or an array of shape :math:`(N_k,)`
            matching k1, k2.
        z : float or jnp.ndarray
            Redshift grid.
        profile1 : HaloProfile
            Halo profile at wavenumber k1.
        profile2, profile3 : HaloProfile or None, default None
            Halo profiles at wavenumbers k2, k3 respectively. Each defaults
            to profile1 if None.

        Returns
        -------
        array
            1-halo bispectrum in :math:`\\mathrm{Mpc}^6`, shape :math:`(N_k, N_z)` before
            singleton dimensions get squeezed before return.
        """
        # Validated out here, where k1/k2/mu12 are still concrete.
        _check_bk_inputs(k1, k2, mu12)
        return self._bk_1h(halo_model, k1, k2, mu12, z, profile1, profile2, profile3)

    @jax.jit
    def _bk_1h(self, halo_model, k1, k2, mu12, z, profile1, profile2=None, profile3=None):
        hm = halo_model
        profile2 = profile2 if profile2 is not None else profile1
        profile3 = profile3 if profile3 is not None else profile1
        z_arr = jnp.atleast_1d(z)

        k1a, k2a = jnp.asarray(k1), jnp.asarray(k2)
        k3 = _ksum(k1a, k2a, jnp.asarray(mu12))

        k1s, k2s, k3s = jnp.atleast_1d(k1a), jnp.atleast_1d(k2a), jnp.atleast_1d(k3)
        bk1h = jnp.reshape(
            hm.mass_integral((k1s, k2s, k3s), z_arr, (profile1, profile2, profile3), bias_order=0),
            jnp.broadcast_shapes(k1s.shape, k2s.shape, k3s.shape) + (len(z_arr),),
        )  # (Nk, Nz)

        k_min = jnp.minimum(jnp.minimum(k1a, k2a), k3)
        mask = self.k_damp > 0
        damping = jnp.where(mask, 1.0 - jnp.exp(-(k_min / jnp.where(mask, self.k_damp, 1.0))**2), 1.0)

        # Reshape damping to (N_k, 1) so it broadcasts correctly over (N_k, N_z)
        damping_bc = jnp.reshape(damping, jnp.shape(damping) + (1,))
        return jnp.squeeze(bk1h * damping_bc)

    # ------------------------------------------------------------------
    # 2-halo term
    # ------------------------------------------------------------------

    def bk_2h(self, halo_model, k1, k2, mu12, z, profile1, profile2=None, profile3=None):
        """
        2-halo bispectrum term.

        .. math::

            B_{2h}(k_1, k_2, k_3, z) = P_{\\mathrm{lin}}(k_1)\\, I_1^1(k_1)\\, I_2^1(k_2, k_3)
            \\;+\\; 2\\,\\mathrm{cyc.}

        where :math:`I_1^1` and :math:`I_2^1` are the linearly-biased
        (:math:`\\beta=1`) single- and pair-profile mass integrals
        :math:`I_\\mu^\\beta`, and
        "+ 2 cyc" denotes the sum over the two cyclic permutations of
        :math:`(1,2,3)`.

        Parameters
        ----------
        halo_model : HaloModel
        k1, k2 : float or jnp.ndarray
            Two triangle sides in :math:`\\mathrm{Mpc}^{-1}`. Must be the same size.
        mu12 : float or jnp.ndarray
            Cosine of the angle between the :math:`k_1` and :math:`k_2`
            vectors. Must be a scalar or an array of shape :math:`(N_k,)`
            matching k1, k2.
        z : float or jnp.ndarray
            Redshift grid.
        profile1 : HaloProfile
            Halo profile at wavenumber k1.
        profile2, profile3 : HaloProfile or None, default None
            Halo profiles at wavenumbers k2, k3 respectively. Each defaults
            to profile1 if None.

        Returns
        -------
        array
            2-halo bispectrum in :math:`\\mathrm{Mpc}^6`, shape :math:`(N_k, N_z)` before
            singleton dimensions get squeezed before return.
        """
        # Validated out here, where k1/k2/mu12 are still concrete.
        _check_bk_inputs(k1, k2, mu12)
        return self._bk_2h(halo_model, k1, k2, mu12, z, profile1, profile2, profile3)

    @jax.jit
    def _bk_2h(self, halo_model, k1, k2, mu12, z, profile1, profile2=None, profile3=None):
        hm = halo_model
        profile2 = profile2 if profile2 is not None else profile1
        profile3 = profile3 if profile3 is not None else profile1
        z_arr = jnp.atleast_1d(z)

        k1a, k2a = jnp.asarray(k1), jnp.asarray(k2)
        k3 = _ksum(k1a, k2a, jnp.asarray(mu12))

        I1 = hm.mass_integral(k1, z, profile1, bias_order=1)
        I2 = hm.mass_integral(k2, z, profile2, bias_order=1)
        I3 = hm.mass_integral(k3, z, profile3, bias_order=1)

        J23 = hm.mass_integral((k2, k3), z, (profile2, profile3), bias_order=1)
        J13 = hm.mass_integral((k1, k3), z, (profile1, profile3), bias_order=1)
        J12 = hm.mass_integral((k1, k2), z, (profile1, profile2), bias_order=1)

        P1 = jnp.squeeze(hm.cosmology.pk(jnp.atleast_1d(k1), z_arr, linear=True))
        P2 = jnp.squeeze(hm.cosmology.pk(jnp.atleast_1d(k2), z_arr, linear=True))
        P3 = jnp.squeeze(hm.cosmology.pk(jnp.atleast_1d(k3), z_arr, linear=True))

        return jnp.squeeze(P1 * I1 * J23 + P2 * I2 * J13 + P3 * I3 * J12)

    # ------------------------------------------------------------------
    # 3-halo term
    # ------------------------------------------------------------------

    def bk_3h(self, halo_model, k1, k2, mu12, z, profile1, profile2=None, profile3=None):
        """
        3-halo bispectrum term.

        .. math::

            \\begin{aligned}
                B_{3h}(k_1, k_2, k_3, z) &= B^{\\mathrm{PT}}(k_1, k_2, k_3)\\,
                I_1^1(k_1)\\, I_1^1(k_2)\\, I_1^1(k_3) \\\\
                &\\quad +\\; \\Big[\\, I_1^2(k_1)\\, I_1^1(k_2)\\, I_1^1(k_3)\\,
                P_{\\mathrm{lin}}(k_2)\\, P_{\\mathrm{lin}}(k_3) \\;+\\; 2\\,\\mathrm{cyc.} \\,\\Big]
            \\end{aligned}

        where :math:`I_1^\\beta(k_i)` is the single-profile mass integral
        :math:`I_\\mu^\\beta` (with
        :math:`\\mu=1`; :math:`\\beta=1` linear or :math:`\\beta=2`
        quadratic bias), "+ 2 cyc" denotes the sum over the two cyclic
        permutations of :math:`(1,2,3)`, and

        .. math::

            B^{\\mathrm{PT}}(k_1, k_2, k_3) = 2\\, F_2(k_1, k_2)\\, P_{\\mathrm{lin}}(k_1)\\,
            P_{\\mathrm{lin}}(k_2) \\;+\\; 2\\,\\mathrm{cyc.}

        is the tree-level SPT bispectrum and :math:`F_2` is the standard second-order SPT kernel.

        Parameters
        ----------
        halo_model : HaloModel
        k1, k2 : float or jnp.ndarray
            Two triangle sides in :math:`\\mathrm{Mpc}^{-1}`. Must be the same size.
        mu12 : float or jnp.ndarray
            Cosine of the angle between the :math:`k_1` and :math:`k_2`
            vectors. Must be a scalar or an array of shape :math:`(N_k,)`
            matching k1, k2.
        z : float or jnp.ndarray
            Redshift grid.
        profile1 : HaloProfile
            Halo profile at wavenumber k1.
        profile2, profile3 : HaloProfile or None, default None
            Halo profiles at wavenumbers k2, k3 respectively. Each defaults
            to profile1 if None.

        Returns
        -------
        array
            3-halo bispectrum in :math:`\\mathrm{Mpc}^6`, shape :math:`(N_k, N_z)` before
            singleton dimensions get squeezed before return.
        """
        # Validated out here, where k1/k2/mu12 are still concrete.
        _check_bk_inputs(k1, k2, mu12)
        return self._bk_3h(halo_model, k1, k2, mu12, z, profile1, profile2, profile3)

    @jax.jit
    def _bk_3h(self, halo_model, k1, k2, mu12, z, profile1, profile2=None, profile3=None):
        hm = halo_model
        profile2 = profile2 if profile2 is not None else profile1
        profile3 = profile3 if profile3 is not None else profile1
        z_arr = jnp.atleast_1d(z)

        # Every factor is kept at (Nk, Nz) so the k-only F2 kernels broadcast against multiple redshifts.
        k1a, k2a, mu12 = jnp.broadcast_arrays(jnp.atleast_1d(k1), jnp.atleast_1d(k2), jnp.atleast_1d(mu12))
        k3a = _ksum(k1a, k2a, mu12)
        shape = (len(k1a), len(z_arr))

        I1_b1 = jnp.reshape(hm.mass_integral(k1a, z_arr, profile1, bias_order=1), shape)
        I2_b1 = jnp.reshape(hm.mass_integral(k2a, z_arr, profile2, bias_order=1), shape)
        I3_b1 = jnp.reshape(hm.mass_integral(k3a, z_arr, profile3, bias_order=1), shape)
        I1_b2 = jnp.reshape(hm.mass_integral(k1a, z_arr, profile1, bias_order=2), shape)
        I2_b2 = jnp.reshape(hm.mass_integral(k2a, z_arr, profile2, bias_order=2), shape)
        I3_b2 = jnp.reshape(hm.mass_integral(k3a, z_arr, profile3, bias_order=2), shape)

        P1 = jnp.reshape(hm.cosmology.pk(k1a, z_arr, linear=True), shape)
        P2 = jnp.reshape(hm.cosmology.pk(k2a, z_arr, linear=True), shape)
        P3 = jnp.reshape(hm.cosmology.pk(k3a, z_arr, linear=True), shape)

        # Tree-level SPT bispectrum with correct cosine convention:
        # mu_ij = (k_k^2 - k_i^2 - k_j^2) / (2 k_i k_j)  [opposite-side law]
        mu23 = _mu(k2a, k3a, k1a)
        mu31 = _mu(k3a, k1a, k2a)
        B_tree = (
            2.0 * _F2(k1a, k2a, mu12)[:, None] * P1 * P2
            + 2.0 * _F2(k2a, k3a, mu23)[:, None] * P2 * P3
            + 2.0 * _F2(k3a, k1a, mu31)[:, None] * P3 * P1
        )

        tree_term = B_tree * I1_b1 * I2_b1 * I3_b1

        # Quadratic-bias corrections
        b2_term = (
            I1_b2 * I2_b1 * I3_b1 * P2 * P3
            + I1_b1 * I2_b2 * I3_b1 * P1 * P3
            + I1_b1 * I2_b1 * I3_b2 * P1 * P2
        )

        return jnp.squeeze(tree_term + b2_term)

    # ------------------------------------------------------------------
    # Combined 1-halo + 2-halo + 3-halo term
    # ------------------------------------------------------------------

    def bk_tot(self, halo_model, k1, k2, mu12, z, profile1, profile2=None, profile3=None):
        """
        Combine the 1-halo, 2-halo and 3-halo terms into the total halo-model bispectrum.

        .. math::

            B(k_1, k_2, k_3, z) = B_{1h} + B_{2h} + B_{3h}

        A term excluded via :attr:`include_1h`/:attr:`include_2h`/:attr:`include_3h`
        is simply left out of the sum.

        Parameters
        ----------
        halo_model : HaloModel
        k1, k2 : float or jnp.ndarray
            Two triangle sides in :math:`\\mathrm{Mpc}^{-1}`. Must be the same size.
        mu12 : float or jnp.ndarray
            Cosine of the angle between the :math:`k_1` and :math:`k_2`
            vectors. Must be a scalar or an array of shape :math:`(N_k,)`
            matching k1, k2.
        z : float or jnp.ndarray
            Redshift grid.
        profile1 : HaloProfile
            Halo profile at wavenumber k1.
        profile2, profile3 : HaloProfile or None, default None
            Halo profiles at wavenumbers k2, k3 respectively. Each defaults
            to profile1 if None.

        Returns
        -------
        array
            Combined bispectrum in :math:`\\mathrm{Mpc}^6`, shape :math:`(N_k, N_z)` before
            singleton dimensions get squeezed before return.
        """
        # Validated out here, where k1/k2/mu12 are still concrete.
        _check_bk_inputs(k1, k2, mu12)
        return self._bk_tot(halo_model, k1, k2, mu12, z, profile1, profile2, profile3)

    @jax.jit
    def _bk_tot(self, halo_model, k1, k2, mu12, z, profile1, profile2=None, profile3=None):
        b1h = self._bk_1h(halo_model, k1, k2, mu12, z, profile1, profile2, profile3) if self.include_1h else 0.0
        b2h = self._bk_2h(halo_model, k1, k2, mu12, z, profile1, profile2, profile3) if self.include_2h else 0.0
        b3h = self._bk_3h(halo_model, k1, k2, mu12, z, profile1, profile2, profile3) if self.include_3h else 0.0
        return b1h + b2h + b3h


jax.tree_util.register_pytree_node(
    Bk,
    lambda obj: obj._tree_flatten(),
    lambda aux_data, children: Bk._tree_unflatten(aux_data, children)
)


# -------------------------
# Halo model trispectrum
# -------------------------

class Tk:
    """
    Isotropized halo model trispectrum in the parallelogram ("covariance")
    configuration.

    .. math::

        T(k_u, k_v, z) = T_{1h} + T_{2h} + T_{3h} + T_{4h}

    with :math:`k_1 = -k_2 = k_u` and :math:`k_3 = -k_4 = k_v`,
    angle-averaged over the angle between the two diagonals, where the
    four terms are built from the generalised halo-model mass integral

    .. math::

        I_\\mu^\\beta(k_1, \\dots, k_\\mu, z) = \\int d\\ln M\\,
        \\frac{dn}{d\\ln M}\\, b_\\beta(M, z) \\prod_{i=1}^{\\mu} u_i(k_i \\,|\\, M, z)

    where :math:`\\mu` is the number of
    profiles/wavenumbers in the product, :math:`b_\\beta` is the
    :math:`\\beta`-th order halo bias (:math:`b_0 = 1` unweighted,
    :math:`b_1` linear, :math:`b_2` quadratic), and :math:`u_i` are the
    Fourier-space profiles (first moments). See :meth:`tk_1h`, :meth:`tk_2h`,
    :meth:`tk_3h` and :meth:`tk_4h` for how each term is assembled from
    :math:`I_\\mu^\\beta`.

    .. note::

        This implementation is limited to profiles whose 3- and 4-point
        functions within a single halo reduce to products of their
        (1-point) Fourier-space profiles, i.e.
        :math:`u_{1234}(k_1,k_2,k_3,k_4 \\,|\\, M) = u_1(k_1 \\,|\\, M)\\,
        u_2(k_2 \\,|\\, M)\\, u_3(k_3 \\,|\\, M)\\, u_4(k_4 \\,|\\, M)` (and
        similarly for the 3-point sub-clumps entering the 2-halo "13" term).
        This holds for matter density and electron pressure/density profiles,
        but not in general for profiles with non-trivial
        intra-halo occupancy statistics such as HOD or CIB.

    Attributes
    ----------
    include_1h : bool
        Whether :meth:`tk_tot` includes the 1-halo term.
    include_2h : bool
        Whether :meth:`tk_tot` includes the 2-halo term.
    include_3h : bool
        Whether :meth:`tk_tot` includes the 3-halo term.
    include_4h : bool
        Whether :meth:`tk_tot` includes the 4-halo term.
    n_theta : int
        Number of nodes in the angle average.
    """

    def __init__(self, *, include_1h=True, include_2h=True, include_3h=True, include_4h=True, n_theta=96):
        """
        Parameters
        ----------
        include_1h : bool, default True
            Whether :meth:`tk_tot` includes the 1-halo term.
        include_2h : bool, default True
            Whether :meth:`tk_tot` includes the 2-halo term.
        include_3h : bool, default True
            Whether :meth:`tk_tot` includes the 3-halo term.
        include_4h : bool, default True
            Whether :meth:`tk_tot` includes the 4-halo term.
        n_theta : int, default 96
            Number of nodes in the angle average.
        """
        self.include_1h = include_1h
        self.include_2h = include_2h
        self.include_3h = include_3h
        self.include_4h = include_4h
        self.n_theta = int(n_theta)

    def _tree_flatten(self):
        return (), (self.include_1h, self.include_2h, self.include_3h, self.include_4h, self.n_theta)

    @classmethod
    def _tree_unflatten(cls, aux_data, children):
        obj = cls.__new__(cls)
        obj.include_1h, obj.include_2h, obj.include_3h, obj.include_4h, obj.n_theta = aux_data
        return obj

    # ------------------------------------------------------------------
    # 1-halo term
    # ------------------------------------------------------------------

    @jax.jit
    def tk_1h(self, halo_model, k_u, k_v, z, profile1, profile2=None, profile3=None, profile4=None):
        """
        1-halo trispectrum term.

        .. math::

            T_{1h}(k_u, k_v, z) = I_4^0\\!\\left(k_u \\,|\\, u_1,\\, k_u \\,|\\, u_2,
            \\, k_v \\,|\\, v_1,\\, k_v \\,|\\, v_2\\right)

        where :math:`I_4^0` is the unweighted (:math:`\\beta=0`) quadruple
        mass integral :math:`I_\\mu^\\beta` with :math:`\\mu=4`.

        Parameters
        ----------
        halo_model : HaloModel
        k_u, k_v : float or jnp.ndarray
            Independent wavenumber grids of the parallelogram
            configuration, in :math:`\\mathrm{Mpc}^{-1}`. Need not be the
            same length; the two are broadcast into an (N_u, N_v) grid,
            one trispectrum value per combination.
        z : float or jnp.ndarray
            Redshift grid.
        profile1 : HaloProfile
            First profile at wavenumber ``k_u`` (the :math:`u_1` leg).
        profile2, profile3, profile4 : HaloProfile or None, default None
            Second profile at ``k_u`` (:math:`u_2`) and the two profiles at
            ``k_v`` (:math:`v_1, v_2`), respectively. If None, profile2 and
            profile3 default to profile1, and profile4 defaults to
            (the resolved) profile2.

        Returns
        -------
        array
            1-halo trispectrum in :math:`\\mathrm{Mpc}^9`, with shape
            :math:`(N_u, N_v, N_z)`, where singleton dimensions are
            squeezed before return.
        """
        hm = halo_model
        profile2 = profile2 if profile2 is not None else profile1
        profile3 = profile3 if profile3 is not None else profile1
        profile4 = profile4 if profile4 is not None else profile2
        z_arr = jnp.atleast_1d(z)
        k_us, k_vs = jnp.atleast_1d(k_u), jnp.atleast_1d(k_v)
        ku, kv = k_us[:, None], k_vs[None, :]
        return hm.mass_integral((ku, ku, kv, kv), z_arr, (profile1, profile2, profile3, profile4), bias_order=0)

    # ------------------------------------------------------------------
    # 2-halo term
    # ------------------------------------------------------------------

    def _Pbar_kernel(self, hm, k, kp, z_arr):
        """
        Angle-averaged isotropized linear power spectrum
        :math:`\\bar P(k,k') = \\langle P_{\\mathrm{lin}}(|{\\bf k}+{\\bf k}'|)\\rangle_\\theta`
        entering the "22" diagram of the 2-halo trispectrum term.

        ``k``, ``kp`` : (Nk,), (Nkp,) independent arrays. Returns an
        (Nk, Nkp, Nz) array, not squeezed -- this is only ever used as an
        internal building block of ``tk_2h``.
        """
        _, _, ch2, sh2, w_pos = _theta_half_quadrature(self.n_theta)
        _, _, _, _, pkr_p, pkr_m = _kr_pkr_half(hm, k, kp, z_arr, ch2[None, None, :], sh2[None, None, :])
        w_b = (0.5 * w_pos)[None, None, :, None]
        return jnp.sum((pkr_p + pkr_m) * w_b, axis=2)

    @jax.jit
    def tk_2h(self, halo_model, k_u, k_v, z, profile1, profile2=None, profile3=None, profile4=None):
        """
        2-halo trispectrum term (sum of the "22" and "13" diagrams).

        .. math::

            T_{2h}^{(22)}(k_u,k_v,z) = \\bar P(k_u,k_v)\\, \\Big[\\,
                I_2^1\\!\\left(k_u \\,|\\, u_1, k_v \\,|\\, v_1\\right)\\,
                I_2^1\\!\\left(k_u \\,|\\, u_2, k_v \\,|\\, v_2\\right)
                + (v_1 \\leftrightarrow v_2) \\Big]

        where :math:`I_2^1` is the linearly-biased (:math:`\\beta=1`)
        pair-profile mass integral :math:`I_\\mu^\\beta`, and
        :math:`\\bar P` is the relative-angle average
        of :math:`P_{\\mathrm{lin}}(|{\\bf k}_u+{\\bf k}_v|)`.

        .. math::

            \\begin{aligned}
                T_{2h}^{(13)}(k_u,k_v,z) &= P_{\\mathrm{lin}}(k_u)\\, \\Big[
                    I_1^1\\!\\left(k_u \\,|\\, u_1\\right)\\,
                    I_3^1\\!\\left(k_u \\,|\\, u_2, k_v \\,|\\, v_1, k_v \\,|\\, v_2\\right)
                    + (u_1 \\leftrightarrow u_2) \\Big] \\\\
                &\\quad + P_{\\mathrm{lin}}(k_v)\\, \\Big[
                    I_1^1\\!\\left(k_v \\,|\\, v_1\\right)\\,
                    I_3^1\\!\\left(k_v \\,|\\, v_2, k_u \\,|\\, u_1, k_u \\,|\\, u_2\\right)
                    + (v_1 \\leftrightarrow v_2) \\Big]
            \\end{aligned}

        where :math:`I_1^1`, :math:`I_3^1` are the linearly-biased (:math:`\\beta=1`)
        single- and triple-profile mass integrals :math:`I_\\mu^\\beta`.

        Parameters
        ----------
        halo_model : HaloModel
        k_u, k_v : float or jnp.ndarray
            Independent wavenumber grids of the parallelogram
            configuration, in :math:`\\mathrm{Mpc}^{-1}`. Need not be the
            same length -- the two are broadcast into an (N_u, N_v) grid,
            one trispectrum value per combination.
        z : float or jnp.ndarray
            Redshift grid.
        profile1 : HaloProfile
            First profile at wavenumber ``k_u``.
        profile2, profile3, profile4 : HaloProfile or None, default None
            Second profile at ``k_u``, and the two profiles at ``k_v``,
            respectively. If None, profile2 and profile3 default to
            profile1, and profile4 defaults to (the resolved) profile2.

        Returns
        -------
        array
            2-halo trispectrum in :math:`\\mathrm{Mpc}^9`, with shape
            :math:`(N_u, N_v, N_z)`, where singleton dimensions are
            squeezed before return.
        """
        hm = halo_model
        profile2 = profile2 if profile2 is not None else profile1
        profile3 = profile3 if profile3 is not None else profile1
        profile4 = profile4 if profile4 is not None else profile2
        z_arr = jnp.atleast_1d(z)
        k_us, k_vs = jnp.atleast_1d(k_u), jnp.atleast_1d(k_v)
        nu, nv, nz = len(k_us), len(k_vs), len(z_arr)

        ku, kv = k_us[:, None], k_vs[None, :]

        def i_uv(ks, ps):
            return jnp.reshape(hm.mass_integral(ks, z_arr, ps, bias_order=1), (nu, nv, nz))

        # "22" diagram: two halos, each hosting a pair of legs.
        Pbar = self._Pbar_kernel(hm, k_us, k_vs, z_arr)  # (Nu, Nv, Nz)
        pair_a = i_uv((ku, kv), (profile1, profile3)) * i_uv((ku, kv), (profile2, profile4))
        pair_b = i_uv((ku, kv), (profile1, profile4)) * i_uv((ku, kv), (profile2, profile3))
        tk_22 = Pbar * (pair_a + pair_b)  # (Nu, Nv, Nz)

        # "13" diagram: one leg alone in a halo, the other three together.
        P_u = jnp.reshape(hm.cosmology.pk(k_us, z_arr, linear=True), (nu, 1, nz))
        P_v = jnp.reshape(hm.cosmology.pk(k_vs, z_arr, linear=True), (1, nv, nz))

        I1u = jnp.reshape(hm.mass_integral(k_us, z_arr, profile1, bias_order=1), (nu, 1, nz))
        I2u = jnp.reshape(hm.mass_integral(k_us, z_arr, profile2, bias_order=1), (nu, 1, nz))
        I3v = jnp.reshape(hm.mass_integral(k_vs, z_arr, profile3, bias_order=1), (1, nv, nz))
        I4v = jnp.reshape(hm.mass_integral(k_vs, z_arr, profile4, bias_order=1), (1, nv, nz))

        K_u2 = i_uv((ku, kv, kv), (profile2, profile3, profile4))
        K_u1 = i_uv((ku, kv, kv), (profile1, profile3, profile4))
        K_v4 = i_uv((kv, ku, ku), (profile4, profile1, profile2))
        K_v3 = i_uv((kv, ku, ku), (profile3, profile1, profile2))

        tk_13 = P_u * (I1u * K_u2 + I2u * K_u1) + P_v * (I3v * K_v4 + I4v * K_v3)  # (Nu, Nv, Nz)

        return jnp.squeeze(tk_22 + tk_13)

    # ------------------------------------------------------------------
    # 3-halo term
    # ------------------------------------------------------------------

    def _P3_kernel(self, hm, k, kp, z_arr):
        """
        Angle-averaged :math:`P_3(k,k') = \\langle P_{\\mathrm{lin}}(|{\\bf
        k}+{\\bf k}'|)\\, F_2(k,k',\\theta)\\rangle_\\theta` entering the
        tree-level bispectrum-type kernel of the 3-halo trispectrum term,
        built from the SPT kernels evaluated between leg ``k`` and the
        vector sum ``kr = |k + kp|``.

        ``k``, ``kp`` : (Nk,), (Nkp,) independent arrays. Returns an
        (Nk, Nkp, Nz) array, not squeezed -- this is only ever used as an
        internal building block of ``tk_3h``.
        """
        c_pos, _, ch2, sh2, w_pos = _theta_half_quadrature(self.n_theta)
        c_b, ch2_b, sh2_b = c_pos[None, None, :], ch2[None, None, :], sh2[None, None, :]
        k_b, kp_b, _, _, pkr_p, pkr_m = _kr_pkr_half(hm, k, kp, z_arr, ch2_b, sh2_b)
        f2_p, f2_m = _f2_pm(kp_b / k_b, c_b, ch2_b, sh2_b)
        w_b = (0.5 * w_pos)[None, None, :, None]
        return jnp.sum((pkr_p * f2_p[..., None] + pkr_m * f2_m[..., None]) * w_b, axis=2)

    def _Bpt_kernel(self, hm, k, kp, z_arr):
        """
        Tree-level, angle-averaged bispectrum-type kernel entering the
        3-halo trispectrum term, following Eq. 30 of Takada & Hu (2013):

        .. math::

            B^{\\mathrm{PT}}(k,k') = \\frac{12}{7} P_{\\mathrm{lin}}(k)
            P_{\\mathrm{lin}}(k') + 2\\big[P_{\\mathrm{lin}}(k)\\, P_3(k,k')
            + P_{\\mathrm{lin}}(k')\\, P_3(k',k)\\big]

        ``k``, ``kp`` : (Nk,), (Nkp,) independent arrays. Returns an
        (Nk, Nkp, Nz) array, not squeezed -- this is only ever used as an
        internal building block of ``tk_3h``.
        """
        nk, nkp, nz = len(k), len(kp), len(z_arr)
        P_k = jnp.reshape(hm.cosmology.pk(k, z_arr, linear=True), (nk, 1, nz))
        P_kp = jnp.reshape(hm.cosmology.pk(kp, z_arr, linear=True), (1, nkp, nz))
        P3_kkp = self._P3_kernel(hm, k, kp, z_arr)
        P3_kpk = jnp.swapaxes(self._P3_kernel(hm, kp, k, z_arr), 0, 1)
        return 12.0 / 7.0 * P_k * P_kp + 2.0 * (P_k * P3_kkp + P_kp * P3_kpk)

    @jax.jit
    def tk_3h(self, halo_model, k_u, k_v, z, profile1, profile2=None, profile3=None, profile4=None):
        """
        3-halo trispectrum term.

        .. math::

            T_{3h}(k_u,k_v,z) = B^{\\mathrm{PT}}(k_u,k_v)\\, \\Big[\\,
                I_1^1\\!\\left(k_u \\,|\\, u_1\\right)\\, I_1^1\\!\\left(k_v \\,|\\, v_1\\right)\\,
                I_2^1\\!\\left(k_u \\,|\\, u_2, k_v \\,|\\, v_2\\right)
                + (v_1 \\leftrightarrow v_2) + (u_1 \\leftrightarrow u_2) \\Big]

        where :math:`B^{\\mathrm{PT}}`
        is the tree-level bispectrum-type kernel, and :math:`I_1^1`,
        :math:`I_2^1` are the linearly-biased (:math:`\\beta=1`) single- and
        pair-profile mass integrals :math:`I_\\mu^\\beta`.

        Parameters
        ----------
        halo_model : HaloModel
        k_u, k_v : float or jnp.ndarray
            Independent wavenumber grids of the parallelogram
            configuration, in :math:`\\mathrm{Mpc}^{-1}`. Need not be the
            same length -- the two are broadcast into an (N_u, N_v) grid,
            one trispectrum value per combination.
        z : float or jnp.ndarray
            Redshift grid.
        profile1 : HaloProfile
            First profile at wavenumber ``k_u``.
        profile2, profile3, profile4 : HaloProfile or None, default None
            Second profile at ``k_u``, and the two profiles at ``k_v``,
            respectively. If None, profile2 and profile3 default to
            profile1, and profile4 defaults to (the resolved) profile2.

        Returns
        -------
        array
            3-halo trispectrum in :math:`\\mathrm{Mpc}^9`, with shape
            :math:`(N_u, N_v, N_z)`, where singleton dimensions are
            squeezed before return.
        """
        hm = halo_model
        profile2 = profile2 if profile2 is not None else profile1
        profile3 = profile3 if profile3 is not None else profile1
        profile4 = profile4 if profile4 is not None else profile2
        z_arr = jnp.atleast_1d(z)
        k_us, k_vs = jnp.atleast_1d(k_u), jnp.atleast_1d(k_v)
        nu, nv, nz = len(k_us), len(k_vs), len(z_arr)

        Bpt = self._Bpt_kernel(hm, k_us, k_vs, z_arr)  # (Nu, Nv, Nz)

        ku, kv = k_us[:, None], k_vs[None, :]

        def pair_uv(pa, pb):
            return jnp.reshape(hm.mass_integral((ku, kv), z_arr, (pa, pb), bias_order=1), (nu, nv, nz))

        I1u = jnp.reshape(hm.mass_integral(k_us, z_arr, profile1, bias_order=1), (nu, 1, nz))
        I2u = jnp.reshape(hm.mass_integral(k_us, z_arr, profile2, bias_order=1), (nu, 1, nz))
        I3v = jnp.reshape(hm.mass_integral(k_vs, z_arr, profile3, bias_order=1), (1, nv, nz))
        I4v = jnp.reshape(hm.mass_integral(k_vs, z_arr, profile4, bias_order=1), (1, nv, nz))

        J24 = pair_uv(profile2, profile4)
        J23 = pair_uv(profile2, profile3)
        J14 = pair_uv(profile1, profile4)
        J13 = pair_uv(profile1, profile3)

        tk3h = Bpt * (
            I1u * I3v * J24
            + I1u * I4v * J23
            + I3v * I2u * J14
            + I4v * I2u * J13
        )

        return jnp.squeeze(tk3h)

    # ------------------------------------------------------------------
    # 4-halo term
    # ------------------------------------------------------------------

    def _P4_kernel(self, hm, k, kp, z_arr):
        """
        Angle-averaged P4A(k,kp), P4X(k,kp) kernels ("1122" diagram) entering
        the tree-level 4h trispectrum, built from the SPT kernels evaluated
        between leg ``k`` and the vector sum ``kr = |k + kp|``, following
        Eq. 30 of Takada & Hu (2013).

        ``k``, ``kp`` : (Nk,), (Nkp,) independent arrays — the two leg
        magnitudes for this ordering. Returns ``(P4A, P4X)``, each of shape
        (Nk, Nkp, Nz), not squeezed -- this is only ever used as an
        internal building block of ``tk_4h``.
        """
        c_pos, _, ch2, sh2, w_pos = _theta_half_quadrature(self.n_theta)
        c_b, ch2_b, sh2_b = c_pos[None, None, :], ch2[None, None, :], sh2[None, None, :]
        k_b, kp_b, _, _, pkr_p, pkr_m = _kr_pkr_half(hm, k, kp, z_arr, ch2_b, sh2_b)
        f2k_p, f2k_m = _f2_pm(kp_b / k_b, c_b, ch2_b, sh2_b)
        f2p_p, f2p_m = _f2_pm(k_b / kp_b, c_b, ch2_b, sh2_b)
        w_b = (0.5 * w_pos)[None, None, :, None]
        P4A = jnp.sum((pkr_p * (f2k_p ** 2)[..., None] + pkr_m * (f2k_m ** 2)[..., None]) * w_b, axis=2)
        P4X = jnp.sum((pkr_p * (f2k_p * f2p_p)[..., None] + pkr_m * (f2k_m * f2p_m)[..., None]) * w_b, axis=2)
        return P4A, P4X

    @jax.jit
    def tk_4h(self, halo_model, k_u, k_v, z, profile1, profile2=None, profile3=None, profile4=None):
        """
        4-halo (tree-level) trispectrum term.

        .. math::

            T_{4h}(k_u, k_v, z) = T^{\\mathrm{PT}}(k_u,-k_u,k_v,-k_v)\\,
            I_1^1\\!\\left(k_u \\,|\\, u_1\\right)\\, I_1^1\\!\\left(k_u \\,|\\, u_2\\right)\\,
            I_1^1\\!\\left(k_v \\,|\\, v_1\\right)\\, I_1^1\\!\\left(k_v \\,|\\, v_2\\right)

        where :math:`I_1^1` is the linearly-biased (:math:`\\beta=1`)
        single-profile mass integral :math:`I_\\mu^\\beta` and the
        tree-level trispectrum :math:`T^{\\mathrm{PT}}` for the
        parallelogram configuration is
        angle-averaged over the relative
        orientation of the :math:`k_u` and :math:`k_v` pairs.

        Parameters
        ----------
        halo_model : HaloModel
        k_u, k_v : float or jnp.ndarray
            Independent wavenumber grids of the parallelogram
            configuration, in :math:`\\mathrm{Mpc}^{-1}`. Need not be the
            same length -- the two are broadcast into an (N_u, N_v) grid,
            one trispectrum value per combination.
        z : float or jnp.ndarray
            Redshift grid.
        profile1 : HaloProfile
            First profile at wavenumber ``k_u``.
        profile2, profile3, profile4 : HaloProfile or None, default None
            Second profile at ``k_u``, and the two profiles at ``k_v``,
            respectively. If None, profile2 and profile3 default to
            profile1, and profile4 defaults to (the resolved) profile2.

        Returns
        -------
        array
            4-halo trispectrum in :math:`\\mathrm{Mpc}^9`, with shape
            :math:`(N_u, N_v, N_z)`, where singleton dimensions are
            squeezed before return.
        """
        hm = halo_model
        profile2 = profile2 if profile2 is not None else profile1
        profile3 = profile3 if profile3 is not None else profile1
        profile4 = profile4 if profile4 is not None else profile2
        z_arr = jnp.atleast_1d(z)

        k_us, k_vs = jnp.atleast_1d(k_u), jnp.atleast_1d(k_v)
        nu, nv, nz = len(k_us), len(k_vs), len(z_arr)

        # "1113" and "1122" cancel by ~1e4 when the two legs are very different.
        # _tree_level_trispectrum sums that cancellation inside the angle average.
        T_pt = _tree_level_trispectrum(hm, k_us, k_vs, z_arr, self.n_theta)

        I1 = jnp.reshape(hm.mass_integral(k_us, z_arr, profile1, bias_order=1), (nu, 1, nz))
        I2 = jnp.reshape(hm.mass_integral(k_us, z_arr, profile2, bias_order=1), (nu, 1, nz))
        I3 = jnp.reshape(hm.mass_integral(k_vs, z_arr, profile3, bias_order=1), (1, nv, nz))
        I4 = jnp.reshape(hm.mass_integral(k_vs, z_arr, profile4, bias_order=1), (1, nv, nz))

        return jnp.squeeze(T_pt * I1 * I2 * I3 * I4)

    # ------------------------------------------------------------------
    # Combined 1-halo + 2-halo + 3-halo + 4-halo term
    # ------------------------------------------------------------------

    @jax.jit
    def tk_tot(self, halo_model, k_u, k_v, z, profile1, profile2=None, profile3=None, profile4=None):
        """
        Combine the 1-halo, 2-halo, 3-halo and 4-halo terms into the total
        halo-model trispectrum.

        .. math::

            T(k_u, k_v, z) = T_{1h} + T_{2h} + T_{3h} + T_{4h}

        A term excluded via :attr:`include_1h`/:attr:`include_2h`/
        :attr:`include_3h`/:attr:`include_4h` is simply left out of the sum.

        Parameters
        ----------
        halo_model : HaloModel
        k_u, k_v : float or jnp.ndarray
            Independent wavenumber grids of the parallelogram
            configuration, in :math:`\\mathrm{Mpc}^{-1}`. Need not be the
            same length -- the two are broadcast into an (N_u, N_v) grid,
            one trispectrum value per combination.
        z : float or jnp.ndarray
            Redshift grid.
        profile1 : HaloProfile
            First profile at wavenumber ``k_u``.
        profile2, profile3, profile4 : HaloProfile or None, default None
            Second profile at ``k_u``, and the two profiles at ``k_v``,
            respectively. If None, profile2 and profile3 default to
            profile1, and profile4 defaults to (the resolved) profile2.

        Returns
        -------
        array
            Combined trispectrum in :math:`\\mathrm{Mpc}^9`, with shape
            :math:`(N_u, N_v, N_z)`, where singleton dimensions are
            squeezed before return.
        """
        t1h = self.tk_1h(halo_model, k_u, k_v, z, profile1, profile2, profile3, profile4) if self.include_1h else 0.0
        t2h = self.tk_2h(halo_model, k_u, k_v, z, profile1, profile2, profile3, profile4) if self.include_2h else 0.0
        t3h = self.tk_3h(halo_model, k_u, k_v, z, profile1, profile2, profile3, profile4) if self.include_3h else 0.0
        t4h = self.tk_4h(halo_model, k_u, k_v, z, profile1, profile2, profile3, profile4) if self.include_4h else 0.0
        return t1h + t2h + t3h + t4h


jax.tree_util.register_pytree_node(
    Tk,
    lambda obj: obj._tree_flatten(),
    lambda aux_data, children: Tk._tree_unflatten(aux_data, children)
)
