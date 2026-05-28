#ifndef bc_nullfill_H_
#define bc_nullfill_H_

#include <AMReX_BCRec.H>
#include <AMReX_Geometry.H>
#include <AMReX_FArrayBox.H>

inline void nullfill (amrex::Box const& bx,
                      amrex::FArrayBox& data,
                      const int          dcomp,
                      const int          numcomp,
                      amrex::Geometry const& geom,
                      const amrex::Real      /*time*/,
                      const amrex::Vector<amrex::BCRec>& /*bcr*/,
                      const int          /*bcomp*/,
                      const int          /*scomp*/)
{
    const amrex::Box& domain = geom.Domain();
    const auto domain_lo = amrex::lbound(domain);
    const auto domain_hi = amrex::ubound(domain);
    const auto& a = data.array();
    const auto lo = amrex::lbound(bx);
    const auto hi = amrex::ubound(bx);

    for (int n = dcomp; n < dcomp + numcomp; ++n) {
        for (int k = lo.z; k <= hi.z; ++k) {
            for (int j = lo.y; j <= hi.y; ++j) {
                for (int i = lo.x; i <= hi.x; ++i) {
                    int ii = i, jj = j, kk = k;
                    if (i < domain_lo.x) ii = domain_lo.x;
                    else if (i > domain_hi.x) ii = domain_hi.x;
#if AMREX_SPACEDIM >= 2
                    if (j < domain_lo.y) jj = domain_lo.y;
                    else if (j > domain_hi.y) jj = domain_hi.y;
#endif
#if AMREX_SPACEDIM == 3
                    if (k < domain_lo.z) kk = domain_lo.z;
                    else if (k > domain_hi.z) kk = domain_hi.z;
#endif
                    if (ii != i || jj != j || kk != k) {
                        a(i, j, k, n) = a(ii, jj, kk, n);
                    }
                }
            }
        }
    }
}

#endif
