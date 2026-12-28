"""Strain energy of the cracked ply, degradation and onset (Sections 3.1 and 3.2)."""

import ufl


RESIDUAL_STIFFNESS = 1e-6  # k in Eq. (14)


def omega(phi, a1):
    """Cohesive degradation function, Eq. (20)."""
    intact = (1 - phi)**2
    return intact / (intact + a1 * phi * (1 - phi / 2))


def degradation(phi, a1):
    return RESIDUAL_STIFFNESS + (1 - RESIDUAL_STIFFNESS) * omega(phi, a1)


def degradations(fibre, opening, sliding, a1):
    """Weights (w_f, w_n, w_L, w_T) of Eq. (14)."""
    f = omega(fibre, a1[0])
    intact = (f, omega(opening, a1[1]), omega(sliding, a1[2]) * f, omega(sliding, a1[3]))
    return tuple(RESIDUAL_STIFFNESS + (1 - RESIDUAL_STIFFNESS) * value for value in intact)


def normal_branch(elastic, ff, tt, wf, wn):
    """Factors (a, b) of Eq. (16): a weight acts only where its normal stress is tensile."""
    ff_weak = ff + wn * elastic.nu21 * tt
    ff_full = ff + elastic.nu21 * tt
    tt_weak = tt + wf * elastic.nu12 * ff
    tt_full = tt + elastic.nu12 * ff
    both_tensile = ufl.And(ufl.ge(ff_weak, 0), ufl.ge(tt_weak, 0))
    fibre_tensile = ufl.And(ufl.ge(ff_full, 0), ufl.lt(tt_weak, 0))
    transverse_tensile = ufl.And(ufl.lt(ff_weak, 0), ufl.ge(tt_full, 0))
    a = ufl.conditional(both_tensile, wf, ufl.conditional(fibre_tensile, wf, 1))
    b = ufl.conditional(both_tensile, wn, ufl.conditional(
        fibre_tensile, 1, ufl.conditional(transverse_tensile, wn, 1),
    ))
    return a, b


def crack_plane_stress(elastic, strain, weights=None):
    """Stresses of Eqs. (16) and (17) for (eps_11, eps_22, gamma_12, gamma_13, gamma_23)."""
    ff, tt, ft, fn, tn = strain
    if weights is None:
        wf, wl, wt = 1, 1, 1
        a, b = 1, 1
    else:
        wf, wn, wl, wt = weights
        a, b = normal_branch(elastic, ff, tt, wf, wn)
    denominator = 1 - a * b * elastic.nu12 * elastic.nu21
    return ufl.as_vector((
        a * elastic.E1 * (ff + b * elastic.nu21 * tt) / denominator,
        b * elastic.E2 * (tt + a * elastic.nu12 * ff) / denominator,
        wl * elastic.G12 * ft,
        wf * elastic.G12 * fn,
        wt * elastic.G23 * tn,
    ))


def engineering_strain(tensor_strain):
    ff, tt, ft, fn, tn = tensor_strain
    return ufl.as_vector((ff, tt, 2 * ft, 2 * fn, 2 * tn))


def strain_energy(elastic, strain, weights=None):
    """Eq. (18)."""
    engineering = engineering_strain(strain)
    return ufl.dot(crack_plane_stress(elastic, engineering, weights), engineering) / 2


def onset_functionals(elastic, strain, thresholds):
    """Left-hand sides of the onset conditions, Eq. (22), for the fields f, n and s."""
    ff, tt, ft, fn, tn = crack_plane_stress(elastic, engineering_strain(strain))
    return (
        (ufl.max_value(ff, 0)**2 / (2 * elastic.E1) + (ft**2 + fn**2) / (2 * elastic.G12))
        / thresholds[0],
        ufl.max_value(tt, 0)**2 / (2 * elastic.E2 * thresholds[1]),
        ft**2 / (2 * elastic.G12 * thresholds[2]) + tn**2 / (2 * elastic.G23 * thresholds[3]),
    )
