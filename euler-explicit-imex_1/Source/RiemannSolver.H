#ifndef RIEMANN_SOLVER_H_
#define RIEMANN_SOLVER_H_

#include "EulerEquations.H"

#include <AMReX_GpuQualifiers.H>
#include <algorithm>
#include <cmath>

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void directional_primitive(Real rho, Real mx, Real my, Real E, int dir,
                           Real& rho_out, Real& un_out, Real& ut_out, Real& p_out) {
    rho_out = clamp_rho(rho);
    if (dir == 0) {
        un_out = mx / rho_out;
        ut_out = my / rho_out;
    } else {
        un_out = my / rho_out;
        ut_out = mx / rho_out;
    }
    p_out = pressure(rho_out, mx, my, E);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void directional_conserved(Real rho, Real un, Real ut, Real E, int dir,
                           Real& rho_out, Real& mx_out, Real& my_out, Real& E_out) {
    rho_out = rho;
    if (dir == 0) {
        mx_out = rho * un;
        my_out = rho * ut;
    } else {
        mx_out = rho * ut;
        my_out = rho * un;
    }
    E_out = E;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void hllc_flux_impl(Real rhoL, Real mxL, Real myL, Real EL,
                    Real rhoR, Real mxR, Real myR, Real ER,
                    Real fp,
                    Real& Frho, Real& Fmx, Real& Fmy, Real& FE,
                    int dir) {
    Real rL, unL, utL, pL;
    Real rR, unR, utR, pR;
    directional_primitive(rhoL, mxL, myL, EL, dir, rL, unL, utL, pL);
    directional_primitive(rhoR, mxR, myR, ER, dir, rR, unR, utR, pR);

    Real FLrho, FLmx, FLmy, FLE;
    Real FRrho, FRmx, FRmy, FRE;
    physical_flux(rhoL, mxL, myL, EL, FLrho, FLmx, FLmy, FLE, dir);
    physical_flux(rhoR, mxR, myR, ER, FRrho, FRmx, FRmy, FRE, dir);

    const Real cL = std::sqrt(GammaGas * pL / (Epsilon * rL));
    const Real cR = std::sqrt(GammaGas * pR / (Epsilon * rR));
    const Real SL = std::min(unL - cL, unR - cR);
    const Real SR = std::max(unL + cL, unR + cR);

    if (Real(0.0) <= SL) {
        Frho = FLrho;
        Fmx = FLmx;
        Fmy = FLmy;
        FE = FLE;
        return;
    }
    if (Real(0.0) >= SR) {
        Frho = FRrho;
        Fmx = FRmx;
        Fmy = FRmy;
        FE = FRE;
        return;
    }

    const Real num = fp * (pR - pL) / Epsilon + rL * unL * (SL - unL) - rR * unR * (SR - unR);
    Real den = rL * (SL - unL) - rR * (SR - unR);
    if (std::abs(den) < Small) {
        den = den >= Real(0.0) ? Small : -Small;
    }
    const Real SM = num / den;

    if (Real(0.0) <= SM) {
        const Real rhoStar = rL * (SL - unL) / (SL - SM);
        Real UsRho, UsMx, UsMy, UsE;
        directional_conserved(
            rhoStar,
            SM,
            utL,
            rhoStar * (EL / rL + (SM - unL) * (Epsilon * SM + pL / (rL * (SL - unL)))),
            dir,
            UsRho, UsMx, UsMy, UsE
        );
        Frho = FLrho + SL * (UsRho - rhoL);
        Fmx = FLmx + SL * (UsMx - mxL);
        Fmy = FLmy + SL * (UsMy - myL);
        FE = FLE + SL * (UsE - EL);
        return;
    }

    const Real rhoStar = rR * (SR - unR) / (SR - SM);
    Real UsRho, UsMx, UsMy, UsE;
    directional_conserved(
        rhoStar,
        SM,
        utR,
        rhoStar * (ER / rR + (SM - unR) * (Epsilon * SM + pR / (rR * (SR - unR)))),
        dir,
        UsRho, UsMx, UsMy, UsE
    );
    Frho = FRrho + SR * (UsRho - rhoR);
    Fmx = FRmx + SR * (UsMx - mxR);
    Fmy = FRmy + SR * (UsMy - myR);
    FE = FRE + SR * (UsE - ER);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void hllc_flux(Real rhoL, Real mxL, Real myL, Real EL,
               Real rhoR, Real mxR, Real myR, Real ER,
               Real& Frho, Real& Fmx, Real& Fmy, Real& FE,
               int dir) {
    hllc_flux_impl(rhoL, mxL, myL, EL, rhoR, mxR, myR, ER,
                   Real(1.0), Frho, Fmx, Fmy, FE, dir);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void hllc_low_mach_flux(Real rhoL, Real mxL, Real myL, Real EL,
                        Real rhoR, Real mxR, Real myR, Real ER,
                        Real& Frho, Real& Fmx, Real& Fmy, Real& FE,
                        int dir) {
    Real rL, unL, utL, pL;
    Real rR, unR, utR, pR;
    directional_primitive(rhoL, mxL, myL, EL, dir, rL, unL, utL, pL);
    directional_primitive(rhoR, mxR, myR, ER, dir, rR, unR, utR, pR);

    const Real cL = std::sqrt(GammaGas * pL / (Epsilon * rL));
    const Real cR = std::sqrt(GammaGas * pR / (Epsilon * rR));
    const Real ML = std::abs(unL) / std::max(cL, Small);
    const Real MR = std::abs(unR) / std::max(cR, Small);
    const Real mach = std::max(ML, MR);
    const Real fp = std::min(mach, Real(1.0));

    hllc_flux_impl(rhoL, mxL, myL, EL, rhoR, mxR, myR, ER,
                   fp, Frho, Fmx, Fmy, FE, dir);
}

#endif