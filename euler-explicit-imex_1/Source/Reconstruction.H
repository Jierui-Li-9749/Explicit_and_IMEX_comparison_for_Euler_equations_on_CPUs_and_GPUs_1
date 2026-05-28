#ifndef RECONSTRUCTION_H_
#define RECONSTRUCTION_H_

#include "Constants.H"

#include <AMReX_GpuQualifiers.H>
#include <algorithm>

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real signum(Real a) {
    return (a > Real(0.0)) - (a < Real(0.0));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real minmod(Real a, Real b) {
    if (a * b <= Real(0.0)) return Real(0.0);
    return signum(a) * std::min(std::abs(a), std::abs(b));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real vanleer(Real a, Real b) {
    if (a * b <= Real(0.0)) return Real(0.0);
    return Real(2.0) * a * b / (a + b);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real mc_limiter(Real a, Real b) {
    return minmod(Real(0.5) * (a + b), minmod(Real(2.0) * a, Real(2.0) * b));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real limit_slope(Real dl, Real dr, int limiter) {
    if (limiter == 0) return minmod(dl, dr);
    if (limiter == 1) return vanleer(dl, dr);
    return mc_limiter(dl, dr);
}

#endif
