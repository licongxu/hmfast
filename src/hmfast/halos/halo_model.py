"""
Core halo model implementation using JAX for differentiability.
"""

import jax
import jax.numpy as jnp
import jax.scipy as jscipy
from typing import Dict, Any, Callable
from functools import partial

from hmfast.halos.massfunc import T08HaloMassFunction, TW10SubHaloMassFunction
from hmfast.halos.bias import T10HaloBias
from hmfast.halos.concentration import D08Concentration, B13Concentration
from hmfast.halos.massdef import MassDefinition
from hmfast.halos.profiles.profiles_2pt import _fourier_2pt
from hmfast.cosmology import CosmoPowerCosmology
from hmfast.utils import gauss_legendre_nodes_weights


class HaloModel:
    """
    Differentiable halo model.

    Provides halo-model predictions for arbitrary tracers using a configurable
    cosmology, halo mass function, halo bias model, concentration relation,
    and subhalo mass function.

    Attributes
    ----------
    cosmology : Cosmology
        Cosmology object supplying background, growth, and matter power spectra quantities.
        Defaults to ``CosmoPowerCosmology()``.
    mass_def : MassDefinition
        Native spherical-overdensity mass definition used throughout the halo model.
        Defaults to 200c, ``MassDefinition(delta=200, reference="critical")``.
    halo_mass_function : HaloMassFunction
        Halo mass function model used to compute :math:`dn / d\\ln M`.
        Defaults to ``T08HaloMassFunction()``.
    halo_bias : HaloBias
        Halo bias model used for large-scale halo bias predictions.
        Defaults to ``T10HaloBias()``.
    subhalo_mass_function : SubHaloMassFunction
        Subhalo mass function model used in observables with satellite or subhalo contributions.
        Defaults to ``TW10SubHaloMassFunction()``.
    concentration : Concentration
        Halo concentration relation used to map halo mass and redshift to concentration.
        Defaults to ``D08Concentration()``.
    hm_consistency : bool
        Flag controlling whether halo-model consistency counterterms are applied.
        Defaults to ``True``.
    m_range : tuple
        ``(m_min, m_max)`` in :math:`M_\\odot` spanning all mass integrals.
        Defaults to ``(1e10, 5e15)``.
    n_m : int
        Number of Gauss-Legendre mass-integral nodes (static: changing it
        triggers recompilation; sweeping ``m_range`` alone does not).
        Defaults to ``100``.
    """

    def __init__(self,
                 cosmology=None,
                 *,
                 mass_def=None,
                 halo_mass_function=None,
                 halo_bias=None,
                 subhalo_mass_function=None,
                 concentration=None,
                 hm_consistency=True,
                 m_range=(1e10, 5e15), n_m=100):
        """Initialize the halo model."""

        # None-sentinel: avoids building these (some expensive, some cache-holding) at import time.
        cosmology = cosmology if cosmology is not None else CosmoPowerCosmology()
        mass_def = mass_def if mass_def is not None else MassDefinition(delta=200, reference="critical")
        halo_mass_function = halo_mass_function if halo_mass_function is not None else T08HaloMassFunction()
        halo_bias = halo_bias if halo_bias is not None else T10HaloBias()
        subhalo_mass_function = subhalo_mass_function if subhalo_mass_function is not None else TW10SubHaloMassFunction()
        concentration = concentration if concentration is not None else D08Concentration()

        self.cosmology = cosmology

        self.halo_mass_function = halo_mass_function
        self.halo_bias = halo_bias
        self.subhalo_mass_function = subhalo_mass_function
        self.concentration = concentration

        self.mass_def = mass_def
        self.hm_consistency = hm_consistency
        self.m_range = (jnp.asarray(m_range[0]), jnp.asarray(m_range[1]))
        self.n_m = int(n_m)


    def _tree_flatten(self):
        # Cosmology and m_range are JAX arrays / pytrees — children (dynamic: sweeping
        # them does not retrace). Everything else, including n_m, is static aux_data.
        children = (self.cosmology, self.m_range)
        aux_data = (self.halo_mass_function, self.halo_bias, self.subhalo_mass_function, self.concentration,
            self.mass_def, self.hm_consistency, self.n_m
        )
        return (children, aux_data)

    @classmethod
    def _tree_unflatten(cls, aux_data, children):
        cosmology, m_range = children
        obj = cls.__new__(cls)
        obj.cosmology = cosmology
        obj.m_range = m_range
        (obj.halo_mass_function, obj.halo_bias, obj.subhalo_mass_function,
         obj.concentration, obj.mass_def, obj.hm_consistency, obj.n_m) = aux_data
        return obj

    def update(self, *, cosmology=None, halo_mass_function=None, halo_bias=None, subhalo_mass_function=None, concentration=None, mass_def=None,
               hm_consistency=None, m_range=None, n_m=None):
        """
        Return a new HaloModel instance with updated components.

        Parameters
        ----------
        cosmology, halo_mass_function, halo_bias, subhalo_mass_function, concentration, mass_def, hm_consistency, m_range, n_m : optional
            Replacement values for the corresponding class attributes. Any argument left as ``None`` keeps its current value.

        Returns
        -------
        HaloModel
            New halo-model instance with updated attributes.
        """
        # Flatten current state
        children, aux_data = self._tree_flatten()
        # Unpack
        cosmo_child, m_range0 = children
        (
            halo_mass_function0, halo_bias0, subhalo_mass_function0, concentration0,
            mass_def0, hm_consistency0, n_m0
        ) = aux_data

        # Update only provided components
        new_cosmo = cosmology if cosmology is not None else cosmo_child
        new_m_range = (jnp.asarray(m_range[0]), jnp.asarray(m_range[1])) if m_range is not None else m_range0
        new_n_m = int(n_m) if n_m is not None else n_m0
        new_halo_mass_function = halo_mass_function if halo_mass_function is not None else halo_mass_function0
        new_halo_bias = halo_bias if halo_bias is not None else halo_bias0
        new_subhalo_mass_function = subhalo_mass_function if subhalo_mass_function is not None else subhalo_mass_function0
        new_concentration = concentration if concentration is not None else concentration0
        new_mass_def = mass_def if mass_def is not None else mass_def0
        new_hm_consistency = hm_consistency if hm_consistency is not None else hm_consistency0

        new_aux_data = (
            new_halo_mass_function, new_halo_bias, new_subhalo_mass_function, new_concentration,
            new_mass_def, new_hm_consistency, new_n_m
        )
        # Use _tree_unflatten to create the new instance efficiently
        return self._tree_unflatten(new_aux_data, (new_cosmo, new_m_range))
       
    @jax.jit
    def _counter_terms(self, z):
        """
        Compute :math:`n_{\\min}`, :math:`b_{1,\\min}`, and :math:`b_{2,\\min}` counter terms for halo model consistency.

        Parameters
        ----------
        z : array-like
            Redshift(s).

        Returns
        -------
        n_min : array
            Minimum number density.
        b1_min : array
            Minimum linear bias.
        b2_min : array
            Minimum quadratic bias.
        """

        logm, gl_w = gauss_legendre_nodes_weights(jnp.log(self.m_range[0]), jnp.log(self.m_range[1]), self.n_m)
        m = jnp.exp(logm)
        z = jnp.atleast_1d(z)
        # Same density as the matter profile, so the 2-halo term recovers P_lin on large scales.
        rho_mean_0 = self.cosmology.rho_x(0.0, "matter")
        m_over_rho_mean = ((m * 1e-12) / (rho_mean_0 * 1e-12))[:, None]  # (Nm, 1)
    
    
        # Public HMF and bias interfaces use physical masses.
        dn_dlnm = jnp.reshape(self.halo_mass_function.dndlnm(self.cosmology, m, z, self.mass_def), (len(m), len(z)))
        b1 = jnp.reshape(self.halo_bias.bias(self.cosmology, m, z, self.mass_def, order=1), (len(m), len(z)))
        b2 = jnp.reshape(self.halo_bias.bias(self.cosmology, m, z, self.mass_def, order=2), (len(m), len(z)))
    
        # Compute integrals I0, I1, I2 via Gauss-Legendre quadrature in ln(M)
        I0 = jnp.sum(dn_dlnm * m_over_rho_mean * gl_w[:, None], axis=0)  # (Nz,)
        I1 = jnp.sum(b1 * dn_dlnm * m_over_rho_mean * gl_w[:, None], axis=0)
        I2 = jnp.sum(b2 * dn_dlnm * m_over_rho_mean * gl_w[:, None], axis=0)
    
        # Apply formulas (scaled by 1e-12 so reverse-mode AD never divides by m_min^2 ~ 1e20)
        rho_over_m_min = (rho_mean_0 * 1e-12) / (self.m_range[0] * 1e-12)
        n_min = (1.0 - I0) * rho_over_m_min
        b1_min = (1.0 - I1) * rho_over_m_min / n_min
        b2_min = -I2 * rho_over_m_min / n_min
    
        return n_min, b1_min, b2_min


    def _mass_grid_weights(self, z, *, need_b1=False, need_b2=False):
        """Shared mass grid, quadrature weights, and optional consistency counterterms for ``z``.

        Computes ``dndlnm`` once and only evaluates ``b1`` / ``b2`` and counterterms when needed.
        """
        z = jnp.atleast_1d(z)
        logm, gl_w = gauss_legendre_nodes_weights(jnp.log(self.m_range[0]), jnp.log(self.m_range[1]), self.n_m)
        m = jnp.exp(logm)
        m_u = jnp.concatenate([jnp.atleast_1d(self.m_range[0]), m])
        n_m, n_z = len(m), len(z)

        dn_dlnm = jnp.reshape(self.halo_mass_function.dndlnm(self.cosmology, m, z, self.mass_def), (n_m, n_z))
        w0 = dn_dlnm * gl_w[:, None]
        b1 = jnp.reshape(self.halo_bias.bias(self.cosmology, m, z, self.mass_def, order=1), (n_m, n_z)) if need_b1 else None
        b2 = jnp.reshape(self.halo_bias.bias(self.cosmology, m, z, self.mass_def, order=2), (n_m, n_z)) if need_b2 else None
        w1 = w0 * b1 if need_b1 else None
        w2 = w0 * b2 if need_b2 else None

        if self.hm_consistency:
            rho_mean_0 = self.cosmology.rho_x(0.0, "matter")
            m_over_rho = ((m * 1e-12) / (rho_mean_0 * 1e-12))[:, None]
            rho_over_m_min = (rho_mean_0 * 1e-12) / (self.m_range[0] * 1e-12)
            I0 = jnp.sum(w0 * m_over_rho, axis=0)
            n_min = (1.0 - I0) * rho_over_m_min
            c0 = n_min
            c1 = (1.0 - jnp.sum(w1 * m_over_rho, axis=0)) * rho_over_m_min if need_b1 else None
            c2 = -jnp.sum(w2 * m_over_rho, axis=0) * rho_over_m_min if need_b2 else None
        else:
            c0 = c1 = c2 = None

        return m_u, w0, w1, w2, c0, c1, c2

    @partial(jax.jit, static_argnames=("bias_order",))
    def mass_integral(self, k, z, profiles, *, bias_order=0):
        """
        Generalised halo-model mass integral :math:`I_\\mu^\\beta`.

        .. math::

            I_\\mu^\\beta(k_1, \\ldots, k_\\mu, z) = \\int \\frac{dn}{d\\ln M}\\,
            b_\\beta(M, z) \\prod_{i=1}^{\\mu} u_i(k_i \\mid M, z)\\, d\\ln M

        where :math:`b_\\beta` is the :math:`\\beta`-th order halo bias
        (:math:`b_0 = 1`, :math:`b_1` linear, :math:`b_2` quadratic) and
        :math:`u_i` is the Fourier-space profile of the :math:`i`-th leg. This
        is the building block of every halo-model term in :class:`~hmfast.stats.Pk`,
        :class:`~hmfast.stats.Bk` and :class:`~hmfast.stats.Tk`; e.g.
        :math:`P_{2h} = P_{\\mathrm{lin}} I_1^1 I_1^1` and :math:`P_{1h} = I_2^0`.

        For two legs sharing a single ``k`` (:math:`\\mu=2`), the product
        :math:`u_1 u_2` is replaced by the 1-halo second moment, which for
        HOD x HOD and CIB x CIB pairs includes the central/satellite pair
        counting. All other cases, including every :math:`\\mu \\ge 3`, use the
        plain product of first moments.

        When :attr:`hm_consistency` is set, the unresolved haloes below
        :attr:`m_range` are represented by a point mass at the lower mass
        limit :math:`M_{\\min}`, contributing
        :math:`n_{\\min}\\, b_{\\beta,\\min} \\prod_i u_i(k_i \\mid M_{\\min}, z)`.

        The result carries the units of the product of the profiles; for
        :class:`~hmfast.halos.profiles.NFWMatterProfile`,
        :math:`I_1^0, I_1^1 \\to 1` and :math:`I_1^2 \\to 0` as :math:`k \\to 0`.

        Parameters
        ----------
        k : array-like or tuple of array-like
            Wavenumbers in :math:`\\mathrm{Mpc}^{-1}`. A single array is shared
            by all legs. A tuple gives one array per leg; the arrays are
            broadcast against each other, so equal shapes pair the legs
            elementwise and e.g. ``(k_u[:, None], k_v[None, :])`` gives every
            :math:`(k_u, k_v)` combination.
        z : float or jnp.ndarray
            Redshift grid.
        profiles : HaloProfile or tuple of HaloProfile
            One profile per leg; any :math:`\\mu \\ge 1` (static).
        bias_order : int, default 0
            Bias order :math:`\\beta \\in \\{0, 1, 2\\}` (static).

        Returns
        -------
        array
            Integral with shape ``broadcast(k shapes) + (N_z,)``, where singleton
            dimensions are squeezed.

        Raises
        ------
        ValueError
            If ``profiles`` is empty, ``k`` and ``profiles`` differ in length,
            or ``bias_order`` is not 0, 1 or 2.
        """
        profiles = tuple(profiles) if isinstance(profiles, (tuple, list)) else (profiles,)
        shared_k = not isinstance(k, tuple)
        ks = (k,) * len(profiles) if shared_k else k
        if len(profiles) == 0:
            raise ValueError("mass_integral needs at least one profile.")
        if len(ks) != len(profiles):
            raise ValueError(f"Got {len(profiles)} profiles but {len(ks)} wavenumber arrays.")
        if bias_order not in (0, 1, 2):
            raise ValueError(f"bias_order must be 0, 1 or 2, got {bias_order}.")

        z = jnp.atleast_1d(z)
        m_u, w0, w1, w2, c0, c1, c2 = self._mass_grid_weights(
            z, need_b1=(bias_order == 1), need_b2=(bias_order == 2)
        )
        n_m, n_z = self.n_m, len(z)
        total_weights = (w0, w1, w2)[bias_order]

        if shared_k and len(profiles) == 2:
            k_arr = jnp.atleast_1d(k)
            u = jnp.reshape(_fourier_2pt(self, profiles[0], profiles[1], k_arr.ravel(), m_u, z), k_arr.shape + (n_m + 1, n_z))
        else:
            u = 1.0
            for profile, k_i in zip(profiles, ks):
                k_i = jnp.atleast_1d(k_i)
                u = u * jnp.reshape(profile.fourier(self, k_i.ravel(), m_u, z), k_i.shape + (n_m + 1, n_z))
        u_min, u = u[..., 0, :], u[..., 1:, :]

        integral = jnp.sum(u * total_weights, axis=-2)  # (..., Nz)
        if self.hm_consistency:
            c_min = (c0, c1, c2)[bias_order]
            integral = integral + c_min * u_min

        return jnp.squeeze(integral)


jax.tree_util.register_pytree_node(
    HaloModel,
    lambda obj: obj._tree_flatten(),
    lambda aux_data, children: HaloModel._tree_unflatten(aux_data, children)
)
