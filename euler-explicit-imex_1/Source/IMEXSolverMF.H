#ifndef IMEXSolverMF_H_
#define IMEXSolverMF_H_

#include "Constants.H"
#include "EulerEquations.H"

#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Vector.H>

#include <algorithm>
#include <cmath>
#include <vector>

namespace euler_imex_mf {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void rusanov_adv_scalar(Real rhoL, Real momL, Real EL,
                        Real rhoR, Real momR, Real ER,
                        Real& Frho, Real& Fmom, Real& FE)
{
    const Real rL = rhoL < RhoMin ? RhoMin : rhoL;
    const Real rR = rhoR < RhoMin ? RhoMin : rhoR;
    const Real uL = momL / rL;
    const Real uR = momR / rR;
    const Real kL = Real(0.5) * Epsilon * momL * momL / rL;
    const Real kR = Real(0.5) * Epsilon * momR * momR / rR;
    const Real FLrho = momL,         FRrho = momR;
    const Real FLmom = momL * uL,    FRmom = momR * uR;
    const Real FLE   = kL   * uL,    FRE   = kR   * uR;
    Real smax = amrex::max(amrex::Math::abs(uL), amrex::Math::abs(uR));
    if (AcousticDampFactor > Real(0.0)) {
        const Real pL = (GammaGas - Real(1.0)) * (EL - kL);
        const Real pR = (GammaGas - Real(1.0)) * (ER - kR);
        const Real pLs = pL < PMin ? PMin : pL;
        const Real pRs = pR < PMin ? PMin : pR;
        const Real cL = std::sqrt(GammaGas * pLs / (Epsilon * rL));
        const Real cR = std::sqrt(GammaGas * pRs / (Epsilon * rR));
        smax += AcousticDampFactor * amrex::max(cL, cR);
    }
    if (smax < Small) smax = Small;
    Frho = Real(0.5) * (FLrho + FRrho) - Real(0.5) * smax * (rhoR - rhoL);
    Fmom = Real(0.5) * (FLmom + FRmom) - Real(0.5) * smax * (momR - momL);
    FE   = Real(0.5) * (FLE   + FRE  ) - Real(0.5) * smax * (ER - EL) ;
}

inline void
fill_transmissive_ghost (amrex::MultiFab& mf, const amrex::Geometry& geom)
{
    using namespace amrex;
    mf.FillBoundary(geom.periodicity());

    const Box& domain = geom.Domain();
    const auto domlo = amrex::lbound(domain);
    const auto domhi = amrex::ubound(domain);
    const int  ng    = mf.nGrow();

    for (MFIter mfi(mf, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& vbx = mfi.validbox();
        Box gbx = vbx;
        gbx.grow(ng);

        auto const a = mf.array(mfi);
        const int ncomp = mf.nComp();

        if (! geom.isPeriodic(0)) {
            ParallelFor(gbx, ncomp,
            [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
            {
                int ii = i;
                if (i < domlo.x) ii = domlo.x;
                else if (i > domhi.x) ii = domhi.x;
                if (ii != i) a(i,j,k,n) = a(ii,j,k,n);
            });
        }
#if (AMREX_SPACEDIM >= 2)
        if (! geom.isPeriodic(1)) {
            ParallelFor(gbx, ncomp,
            [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
            {
                int jj = j;
                if (j < domlo.y) jj = domlo.y;
                else if (j > domhi.y) jj = domhi.y;
                if (jj != j) a(i,j,k,n) = a(i,jj,k,n);
            });
        }
#endif
    }
}

inline void
imex_first_order_step_mf (amrex::MultiFab&        Sborder,
                          amrex::MultiFab&        p_stored,
                          const amrex::Geometry&  geom,
                          amrex::Real             dt,
                          bool                    use_mk_closure)
{
    using namespace amrex;

    const Real dx    = geom.CellSize(0);
    const Real dtdx  = dt / dx;
    const Real hdtdx = Real(0.5) * dtdx;
    const Real sigma = hdtdx * hdtdx / Epsilon;
    const Real gm1   = GammaGas - Real(1.0);

    const BoxArray&            ba = Sborder.boxArray();
    const DistributionMapping& dm = Sborder.DistributionMap();
    const int                  ng = 2;

    MultiFab rho_new(ba, dm, 1, ng);
    MultiFab Fe_q   (ba, dm, 1, ng);
    MultiFab Fe_E   (ba, dm, 1, ng);
    MultiFab q_pic  (ba, dm, 1, ng);
    MultiFab k_pic  (ba, dm, 1, ng);
    MultiFab p_mf   (ba, dm, 1, ng);

    BoxArray ba_x = amrex::convert(ba, IntVect::TheDimensionVector(0));
    // 'h_cell' stores cell-centered enthalpy h_i^n = gamma*p_i^n / ((gamma-1)*rho_i^{n+1}),
    // following Boscheri-Pareschi JCP 434 eq.(57). The face-averaged form used previously
    // was equivalent on smooth flow but broke the discrete preservation of constant
    // velocity and pressure across contact discontinuities at large rho-ratios + high p.
    MultiFab h_cell(ba, dm, 1, ng);
    // (keep ba_x defined to preserve includes; htilde no longer needed)
    (void)ba_x;

    MultiFab rhs_mf(ba, dm, 1, 0);
    MultiFab Ap_mf (ba, dm, 1, 0);
    MultiFab w_mf  (ba, dm, 1, ng);
    MultiFab r_mf  (ba, dm, 1, 0);

    fill_transmissive_ghost(Sborder, geom);

    for (MFIter mfi(rho_new, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        auto const U  = Sborder.const_array(mfi);
        auto const rn = rho_new.array(mfi);
        auto const fq = Fe_q.array(mfi);
        auto const fE = Fe_E.array(mfi);

        ParallelFor(bx,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real Frho_m, Fmom_m, FE_m;
            Real Frho_p, Fmom_p, FE_p;
            rusanov_adv_scalar(U(i-1,j,k,URHO), U(i-1,j,k,UMX), U(i-1,j,k,UEDEN),
                               U(i  ,j,k,URHO), U(i  ,j,k,UMX), U(i  ,j,k,UEDEN),
                               Frho_m, Fmom_m, FE_m);
            rusanov_adv_scalar(U(i  ,j,k,URHO), U(i  ,j,k,UMX), U(i  ,j,k,UEDEN),
                               U(i+1,j,k,URHO), U(i+1,j,k,UMX), U(i+1,j,k,UEDEN),
                               Frho_p, Fmom_p, FE_p);

            Real rho_pred = U(i,j,k,URHO) - dtdx * (Frho_p - Frho_m);
            if (rho_pred < RhoMin) rho_pred = RhoMin;
            rn(i,j,k) = rho_pred;
            fq(i,j,k) = U(i,j,k,UMX)   - dtdx * (Fmom_p - Fmom_m);
            fE(i,j,k) = U(i,j,k,UEDEN) - dtdx * (FE_p   - FE_m  );
        });
    }

    MultiFab::Copy(q_pic, Fe_q, 0, 0, 1, 0);

    for (MFIter mfi(k_pic, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        auto const q  = q_pic.const_array(mfi);
        auto const rn = rho_new.const_array(mfi);
        auto const k  = k_pic.array(mfi);
        ParallelFor(bx,
        [=] AMREX_GPU_DEVICE (int i, int j, int kk) noexcept
        {
            const Real rho_safe = amrex::max(rn(i,j,kk), RhoMin);
            k(i,j,kk) = Real(0.5) * Epsilon * q(i,j,kk) * q(i,j,kk) / rho_safe;
        });
    }

    MultiFab::Copy(p_mf, p_stored, 0, 0, 1, 0);
    for (MFIter mfi(p_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        auto const p = p_mf.array(mfi);
        ParallelFor(bx,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (p(i,j,k) < PMin) p(i,j,k) = PMin;
        });
    }

    constexpr int PICARD_STEPS = 2;
    constexpr int GMRES_MAX    = 80;
    const Real    GMRES_TOL    = Real(1.0e-10);

    Vector<MultiFab> V(GMRES_MAX + 1);
    for (auto& v : V) v.define(ba, dm, 1, ng);

    for (int pic = 0; pic < PICARD_STEPS; ++pic)
    {
        fill_transmissive_ghost(rho_new, geom);
        fill_transmissive_ghost(p_mf, geom);

        for (MFIter mfi(h_cell, TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.tilebox();
            auto const rn = rho_new.const_array(mfi);
            auto const pp = p_mf.const_array(mfi);
            auto const hc = h_cell.array(mfi);

            ParallelFor(bx,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                const Real r_new = amrex::max(rn(i,j,k), RhoMin);
                // paper 434 eq.(57): h_i^n = gamma * p_i^n / ((gamma-1) * rho_i^{n+1})
                Real h = GammaGas * pp(i,j,k) / (gm1 * r_new);
                if (h < Real(0.0)) h = Real(0.0);
                hc(i,j,k) = h;
            });
        }

        fill_transmissive_ghost(Fe_q, geom);
        fill_transmissive_ghost(h_cell, geom);

        const bool MK = use_mk_closure;
        for (MFIter mfi(rhs_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.tilebox();
            auto const fq  = Fe_q.const_array(mfi);
            auto const fE  = Fe_E.const_array(mfi);
            auto const hc  = h_cell.const_array(mfi);
            auto const rn  = rho_new.const_array(mfi);
            auto const qp  = q_pic.const_array(mfi);
            auto const kp  = k_pic.const_array(mfi);
            auto const rhs = rhs_mf.array(mfi);

            ParallelFor(bx,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                const Real h_p = hc(i+1,j,k);
                const Real h_m = hc(i-1,j,k);
                const Real rho_inv = Real(1.0) / amrex::max(rn(i,j,k), RhoMin);

                Real r;
                if (MK) {
                    r = fE(i,j,k) - Real(0.5) * Epsilon * qp(i,j,k) * fq(i,j,k) * rho_inv;
                } else {
                    r = fE(i,j,k) - kp(i,j,k);
                }
                // paper 434 eq.(58): E^{n+1}_i = E*_i - hdtdx*(h_{i+1} q_{i+1} - h_{i-1} q_{i-1})
                // The implicit q substitution moves the p-dependent part into the matrix.
                r -= hdtdx * (h_p * fq(i+1,j,k) - h_m * fq(i-1,j,k));
                rhs(i,j,k) = r;
            });
        }

        auto matvec_mf = [&] (MultiFab& p_in, MultiFab& Ap_out)
        {
            fill_transmissive_ghost(p_in, geom);

            const bool MKloc = use_mk_closure;
            for (MFIter mfi(Ap_out, TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                const Box& bx = mfi.tilebox();
                auto const pin = p_in.const_array(mfi);
                auto const out = Ap_out.array(mfi);
                auto const hc  = h_cell.const_array(mfi);
                auto const qp  = q_pic.const_array(mfi);
                auto const rn  = rho_new.const_array(mfi);

                ParallelFor(bx,
                [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    const Real h_p = hc(i+1,j,k);
                    const Real h_m = hc(i-1,j,k);
                    // paper 434: substituting q^{n+1}_{i+-1} from eq.(40) into eq.(58):
                    //   E^{n+1}_i = E*_i - hdtdx*(h_{i+1}q*_{i+1} - h_{i-1}q*_{i-1})
                    //             + sigma*(h_{i+1}(p_{i+2}-p_i) - h_{i-1}(p_i-p_{i-2}))
                    // moving p-terms to LHS T*p = b:
                    //   T*p_i = p_i/(g-1) + sigma*(h_{i+1}+h_{i-1})*p_i
                    //                     - sigma*h_{i+1}*p_{i+2}
                    //                     + sigma*h_{i-1}*p_{i-2}
                    Real ap = (Real(1.0)/gm1 + sigma*(h_p + h_m)) * pin(i,j,k)
                            - sigma * h_p * pin(i+2,j,k)
                            - sigma * h_m * pin(i-2,j,k);
                    if (MKloc) {
                        const Real beta = Real(0.5) * hdtdx * qp(i,j,k)
                                        / amrex::max(rn(i,j,k), RhoMin);
                        ap -= beta * (pin(i+1,j,k) - pin(i-1,j,k));
                    }
                    out(i,j,k) = ap;
                });
            }
        };

        matvec_mf(p_mf, Ap_mf);
        MultiFab::Copy(r_mf, rhs_mf, 0, 0, 1, 0);
        MultiFab::Subtract(r_mf, Ap_mf, 0, 0, 1, 0);

        const Real beta_init = r_mf.norm2(0);
        const Real bnorm     = amrex::max(rhs_mf.norm2(0), Real(1.0));

        if (beta_init <= GMRES_TOL * bnorm) {
            for (MFIter mfi(p_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                const Box& bx = mfi.tilebox();
                auto const p = p_mf.array(mfi);
                ParallelFor(bx,
                [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    if (p(i,j,k) < PMin) p(i,j,k) = PMin;
                });
            }
        } else {
            MultiFab::Copy(V[0], r_mf, 0, 0, 1, 0);
            V[0].mult(Real(1.0) / beta_init, 0, 1, 0);

            std::vector<std::vector<Real>> H(GMRES_MAX + 1,
                                             std::vector<Real>(GMRES_MAX, Real(0.0)));
            std::vector<Real> cs(GMRES_MAX, Real(0.0));
            std::vector<Real> sn(GMRES_MAX, Real(0.0));
            std::vector<Real> g (GMRES_MAX + 1, Real(0.0));
            g[0] = beta_init;

            int used = 0;
            for (int j = 0; j < GMRES_MAX; ++j)
            {
                used = j + 1;

                matvec_mf(V[j], w_mf);

                for (int i = 0; i <= j; ++i) {
                    H[i][j] = MultiFab::Dot(w_mf, 0, V[i], 0, 1, 0);
                    MultiFab::Saxpy(w_mf, -H[i][j], V[i], 0, 0, 1, 0);
                }
                H[j+1][j] = w_mf.norm2(0);

                if (H[j+1][j] > Real(1.0e-14)) {
                    MultiFab::Copy(V[j+1], w_mf, 0, 0, 1, 0);
                    V[j+1].mult(Real(1.0) / H[j+1][j], 0, 1, 0);
                }

                for (int i = 0; i < j; ++i) {
                    const Real h1 = H[i][j];
                    const Real h2 = H[i+1][j];
                    H[i][j]   =  cs[i] * h1 + sn[i] * h2;
                    H[i+1][j] = -sn[i] * h1 + cs[i] * h2;
                }
                const Real h1 = H[j][j];
                const Real h2 = H[j+1][j];
                const Real rr = std::hypot(h1, h2);
                cs[j] = (rr < Real(1.0e-14)) ? Real(1.0) : h1 / rr;
                sn[j] = (rr < Real(1.0e-14)) ? Real(0.0) : h2 / rr;
                H[j][j]   = cs[j] * h1 + sn[j] * h2;
                H[j+1][j] = Real(0.0);
                g[j+1] = -sn[j] * g[j];
                g[j]   =  cs[j] * g[j];

                if (std::abs(g[j+1]) <= GMRES_TOL * bnorm) break;
            }

            std::vector<Real> y(used, Real(0.0));
            for (int i = used - 1; i >= 0; --i) {
                Real rhs_y = g[i];
                for (int kk = i + 1; kk < used; ++kk) rhs_y -= H[i][kk] * y[kk];
                Real diag = H[i][i];
                if (std::abs(diag) < Real(1.0e-14))
                    diag = (diag >= Real(0.0)) ? Real(1.0e-14) : -Real(1.0e-14);
                y[i] = rhs_y / diag;
            }

            for (int j = 0; j < used; ++j) {
                MultiFab::Saxpy(p_mf, y[j], V[j], 0, 0, 1, 0);
            }

            for (MFIter mfi(p_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                const Box& bx = mfi.tilebox();
                auto const p = p_mf.array(mfi);
                ParallelFor(bx,
                [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    if (p(i,j,k) < PMin) p(i,j,k) = PMin;
                });
            }
        }

        fill_transmissive_ghost(p_mf, geom);

        for (MFIter mfi(q_pic, TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.tilebox();
            auto const fq = Fe_q.const_array(mfi);
            auto const pp = p_mf.const_array(mfi);
            auto const rn = rho_new.const_array(mfi);
            auto const q  = q_pic.array(mfi);
            auto const k  = k_pic.array(mfi);

            ParallelFor(bx,
            [=] AMREX_GPU_DEVICE (int i, int j, int kk) noexcept
            {
                const Real rho_safe = amrex::max(rn(i,j,kk), RhoMin);
                const Real q_new = fq(i,j,kk) - hdtdx / Epsilon
                                 * (pp(i+1,j,kk) - pp(i-1,j,kk));
                q(i,j,kk) = q_new;
                k(i,j,kk) = Real(0.5) * Epsilon * q_new * q_new / rho_safe;
            });
        }
    }

    for (MFIter mfi(Sborder, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        auto const U  = Sborder.array(mfi);
        auto const rn = rho_new.const_array(mfi);
        auto const q  = q_pic.const_array(mfi);
        auto const k  = k_pic.const_array(mfi);
        auto const pp = p_mf.const_array(mfi);
        auto const ps = p_stored.array(mfi);

        ParallelFor(bx,
        [=] AMREX_GPU_DEVICE (int i, int j, int kk) noexcept
        {
            Real rho_out = rn(i,j,kk);
            if (rho_out < RhoMin) rho_out = RhoMin;

            const Real q_out = q(i,j,kk);
            const Real k_geom = Real(0.5) * Epsilon * q_out * q_out / rho_out;
            Real E_out = pp(i,j,kk) / gm1 + k(i,j,kk);

            const Real e_min = k_geom + PMin / gm1;
            if (E_out < e_min) E_out = e_min;

            U(i,j,kk,URHO)  = rho_out;
            U(i,j,kk,UMX)   = q_out;
            if (NUM_STATE > UMY) U(i,j,kk,UMY) = Real(0.0);
            U(i,j,kk,UEDEN) = E_out;

            const Real p_out = gm1 * (E_out - Epsilon * Real(0.5)
                                      * q_out * q_out / rho_out);
            ps(i,j,kk) = (p_out < PMin) ? PMin : p_out;
        });
    }
}

}

#endif