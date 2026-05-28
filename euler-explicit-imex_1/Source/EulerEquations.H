#ifndef EULER_EQUATIONS_H_
#define EULER_EQUATIONS_H_

#include "Constants.H"

#include <AMReX_GpuQualifiers.H>
#include <cmath>

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real clamp_rho(Real rho) {
    return rho < RhoMin ? RhoMin : rho;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real kinetic_energy(Real rho, Real mx, Real my) {
    const Real rho_safe = clamp_rho(rho);
    return Real(0.5) * (mx * mx + my * my) / rho_safe;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real pressure(Real rho, Real mx, Real my, Real E) {
    const Real rho_safe = clamp_rho(rho);
    const Real p = (GammaGas - Real(1.0))
                 * (E - Epsilon * kinetic_energy(rho_safe, mx, my));
    return p < PMin ? PMin : p;
}


AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real sound_speed(Real rho, Real mx, Real my, Real E) {
    const Real rho_safe = clamp_rho(rho);
    const Real p = pressure(rho_safe, mx, my, E);
    return std::sqrt(GammaGas * p / (Epsilon * rho_safe));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void primitive_to_conserved(Real rho, Real u, Real v, Real p,
                            Real& rho_out, Real& mx_out, Real& my_out, Real& E_out) {
    rho_out = clamp_rho(rho);
    mx_out  = rho_out * u;
    my_out  = rho_out * v;
    E_out   = p / (GammaGas - Real(1.0))
            + Real(0.5) * Epsilon * rho_out * (u * u + v * v);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void conserved_to_primitive(Real rho, Real mx, Real my, Real E,
                            Real& rho_out, Real& u_out, Real& v_out, Real& p_out) {
    rho_out = clamp_rho(rho);
    u_out   = mx / rho_out;
    v_out   = my / rho_out;
    p_out   = pressure(rho_out, mx, my, E);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void physical_flux(Real rho, Real mx, Real my, Real E,
                   Real& Frho, Real& Fmx, Real& Fmy, Real& FE,
                   int dir) {
    const Real rho_safe = clamp_rho(rho);
    const Real p = pressure(rho_safe, mx, my, E);
    const Real p_eps = p / Epsilon;
    if (dir == 0) {
        const Real u = mx / rho_safe;
        Frho = mx;
        Fmx  = mx * u + p_eps;
        Fmy  = my * u;
        FE   = (E + p) * u;
    } else {
        const Real v = my / rho_safe;
        Frho = my;
        Fmx  = mx * v;
        Fmy  = my * v + p_eps;
        FE   = (E + p) * v;
    }
}

#endif