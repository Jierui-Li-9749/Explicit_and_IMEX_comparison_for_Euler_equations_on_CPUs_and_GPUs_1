#include "AmrLevelAdv.H"

#include "Constants.H"
#include "EulerEquations.H"
#include "Reconstruction.H"
#include "RiemannSolver.H"
#include "ExactRiemann.H"
#include "IMEXSolverMF.H"
#include "bc_nullfill.H"
#include "tagging_K.H"

#include <AMReX_VisMF.H>
#include <AMReX_TagBox.H>
#include <AMReX_ParmParse.H>
#include <AMReX_FillPatchUtil.H>
#include <AMReX_Math.H>
#include <AMReX_BCUtil.H>

#include <cmath>
#include <string>

using namespace amrex;
Real Epsilon = Real(1.0);
Real AcousticDampFactor = Real(0.0);

int        AmrLevelAdv::verbose   = 0;
Real       AmrLevelAdv::cfl       = 0.4;
int        AmrLevelAdv::do_reflux = 0;
int        AmrLevelAdv::NUM_GROW  = 2;
SolverType AmrLevelAdv::s_scheme  = SolverType::SiImexDk;

AmrLevelAdv::AmrLevelAdv () = default;

AmrLevelAdv::AmrLevelAdv (Amr&                       papa,
                          int                        lev,
                          const Geometry&            level_geom,
                          const BoxArray&            bl,
                          const DistributionMapping& dm,
                          Real                       time)
    : AmrLevel(papa, lev, level_geom, bl, dm, time)
{
    if (level > 0 && do_reflux) {
        flux_reg = std::make_unique<FluxRegister>(grids, dmap, crse_ratio,
                                                  level, NUM_STATE);
    }
}

AmrLevelAdv::~AmrLevelAdv () = default;

void AmrLevelAdv::variableSetUp ()
{
    BL_ASSERT(desc_lst.size() == 0);

    read_params();

    const int storedGhostZones = 0;

    desc_lst.addDescriptor(Phi_Type, IndexType::TheCellType(),
                           StateDescriptor::Point, storedGhostZones,
                           NUM_STATE, &pc_interp);

    int lo_bc[AMREX_SPACEDIM];
    int hi_bc[AMREX_SPACEDIM];
    for (int i = 0; i < AMREX_SPACEDIM; ++i)
        lo_bc[i] = hi_bc[i] = BCType::foextrap;

    BCRec bc(lo_bc, hi_bc);
    StateDescriptor::BndryFunc bndryfunc(nullfill);
    bndryfunc.setRunOnGPU(true);

    desc_lst.setComponent(Phi_Type, URHO,  "density",    bc, bndryfunc);
    desc_lst.setComponent(Phi_Type, UMX,   "momentum_x", bc, bndryfunc);
    desc_lst.setComponent(Phi_Type, UMY,   "momentum_y", bc, bndryfunc);
    desc_lst.setComponent(Phi_Type, UEDEN, "energy",     bc, bndryfunc);
}

void AmrLevelAdv::variableCleanUp ()
{
    desc_lst.clear();
}

void AmrLevelAdv::read_params ()
{
    static bool done = false;
    if (done) return;
    done = true;

    ParmParse pp("adv");
    pp.query("v",         verbose);
    pp.query("cfl",       cfl);
    pp.query("do_reflux", do_reflux);

    std::string scheme = "si_imex_dk";
    pp.query("scheme", scheme);
    if      (scheme == "godunov")        s_scheme = SolverType::Godunov;
    else if (scheme == "muscl_hllc")     s_scheme = SolverType::MusclHllc;
    else if (scheme == "muscl_hllc_lm")  s_scheme = SolverType::MusclHllcLowMach;
    else if (scheme == "si_imex_dk")     s_scheme = SolverType::SiImexDk;
    else if (scheme == "si_imex_mk")     s_scheme = SolverType::SiImexMk;
    else amrex::Abort("Unknown adv.scheme");

    Geometry const* gg = AMReX::top()->getDefaultGeometry();
    if (! gg->IsCartesian()) amrex::Abort("Please set geom.coord_sys = 0");

    get_tagging_params();
}

void AmrLevelAdv::initData ()
{
    if (verbose) Print() << "Initializing level " << level << "\n";

    const auto dx      = geom.CellSizeArray();
    const auto prob_lo = geom.ProbLoArray();

    MultiFab& S_new = get_new_data(Phi_Type);

    ParmParse pp("prob");
    std::string case_name = "low_mach";
    pp.query("case", case_name);

    Real rhoL = 1.0, uL = 0.0, pL = 1.0;
    Real rhoR = 0.125, uR = 0.0, pR = 0.1;
    Real x0   = 0.5;
    Real mach = 0.01;
    pp.query("rhoL", rhoL); pp.query("uL", uL); pp.query("pL", pL);
    pp.query("rhoR", rhoR); pp.query("uR", uR); pp.query("pR", pR);
    pp.query("x0",   x0);
    pp.query("mach", mach);
    pp.query("epsilon", Epsilon);
    pp.query("acoustic_damping_factor", AcousticDampFactor);

    const Real domain_xlo = geom.ProbLo(0);
    const Real domain_xhi = geom.ProbHi(0);
    const Real domain_len = domain_xhi - domain_xlo;
    constexpr Real PI = Real(3.14159265358979323846);

    for (MFIter mfi(S_new); mfi.isValid(); ++mfi) {
        const Box& box = mfi.validbox();
        const Array4<Real>& a = S_new.array(mfi);

        if (case_name == "low_mach") {
            const Real c0 = std::sqrt(GammaGas);
            const Real u0 = mach * c0;
            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                const Real x = prob_lo[0] + (i + Real(0.5)) * dx[0];
                const Real xi = (x - domain_xlo) / domain_len;
                const Real rho = Real(1.0) + Real(0.2) * std::sin(Real(2.0)*PI*xi);
                const Real u   = u0;
                const Real v   = Real(0.0);
                const Real p   = Real(1.0);
                a(i,j,k,URHO)  = rho;
                a(i,j,k,UMX)   = rho * u;
                a(i,j,k,UMY)   = rho * v;
                a(i,j,k,UEDEN) = p / (GammaGas - Real(1.0))
                               + Real(0.5) * Epsilon * rho * (u*u + v*v);
            });
        } else if (case_name == "smooth_sin4") {
            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                const Real x = prob_lo[0] + (i + Real(0.5)) * dx[0];
                const Real s = std::sin(PI * x);
                const Real rho = Real(2.0) + s*s*s*s;
                const Real u = Real(1.0);
                const Real v = Real(0.0);
                const Real p = Real(1.0);
                a(i,j,k,URHO)  = rho;
                a(i,j,k,UMX)   = rho * u;
                a(i,j,k,UMY)   = rho * v;
                a(i,j,k,UEDEN) = p / (GammaGas - Real(1.0))
                               + Real(0.5) * Epsilon * rho * (u*u + v*v);
            });
        } else if (case_name == "shock_tube_eps") {
            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                const Real x = prob_lo[0] + (i + Real(0.5)) * dx[0];
                const Real rho = Real(1.0);
                const Real u = Real(0.0);
                const Real v = Real(0.0);
                const Real p = (x < x0) ? (Real(1.0) + mach) : Real(1.0);
                a(i,j,k,URHO)  = rho;
                a(i,j,k,UMX)   = rho * u;
                a(i,j,k,UMY)   = rho * v;
                a(i,j,k,UEDEN) = p / (GammaGas - Real(1.0))
                               + Real(0.5) * Epsilon * rho * (u*u + v*v);
            });
        } else if (case_name == "colliding_pulses") {
            Real M_ref    = Real(1.0) / Real(11.0);
            Real rho0_bar = Real(0.955);
            Real rho1_bar = Real(2.0);
            Real p0_bar   = Real(1.0);
            Real p1_bar   = Real(2.0) * GammaGas;
            Real u0_bar   = Real(2.0) * std::sqrt(GammaGas);
            Real rho_ref  = Real(1.0);
            Real u_ref    = Real(1.0);
            pp.query("M_ref",   M_ref);
            pp.query("rho0",    rho0_bar);
            pp.query("rho1",    rho1_bar);
            pp.query("p0",      p0_bar);
            pp.query("p1",      p1_bar);
            pp.query("u0",      u0_bar);
            pp.query("rho_ref", rho_ref);
            pp.query("u_ref",   u_ref);

            const Real u_scaled = u_ref * u0_bar;
            const Real p_ref    = rho_ref * rho0_bar * u_scaled * u_scaled;

            const Real rho0_d = rho_ref * rho0_bar;
            const Real rho1_d = rho_ref * rho1_bar;
            const Real p0_d   = p_ref   * p0_bar;
            const Real p1_d   = p_ref   * p1_bar;
            const Real u0_d   = u_ref   * u0_bar;

            const Real L_pulse = domain_len * Real(0.5);
            const Real half_Mref_rho1 = Real(0.5) * M_ref * rho1_d;
            const Real half_Mref_p1   = Real(0.5) * M_ref * p1_d;
            const Real half_u0        = Real(0.5) * u0_d;

            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                const Real x = prob_lo[0] + (i + Real(0.5)) * dx[0];
                const Real cos_term = Real(1.0) - std::cos(Real(2.0) * Real(M_PI) * x / L_pulse);
                const Real sgnx = (x > Real(0.0)) ? Real(1.0)
                                  : (x < Real(0.0) ? Real(-1.0) : Real(0.0));
                const Real rho = rho0_d + half_Mref_rho1 * cos_term;
                const Real u   = -half_u0 * sgnx * cos_term;
                const Real v   = Real(0.0);
                const Real p   = p0_d   + half_Mref_p1   * cos_term;
                a(i,j,k,URHO)  = rho;
                a(i,j,k,UMX)   = rho * u;
                a(i,j,k,UMY)   = rho * v;
                a(i,j,k,UEDEN) = p / (GammaGas - Real(1.0))
                               + Real(0.5) * Epsilon * rho * (u*u + v*v);
            });
        } else {
            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                const Real x = prob_lo[0] + (i + Real(0.5)) * dx[0];
                const bool left = (x < x0);
                const Real rho = left ? rhoL : rhoR;
                const Real u   = left ? uL   : uR;
                const Real p   = left ? pL   : pR;
                const Real v   = Real(0.0);
                a(i,j,k,URHO)  = rho;
                a(i,j,k,UMX)   = rho * u;
                a(i,j,k,UMY)   = rho * v;
                a(i,j,k,UEDEN) = p / (GammaGas - Real(1.0))
                               + Real(0.5) * Epsilon * rho * (u*u + v*v);
            });
        }
    }

    p_stored_mf = std::make_unique<MultiFab>(grids, dmap, 1, 0);
    for (MFIter mfi(*p_stored_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        auto const U  = S_new.const_array(mfi);
        auto const ps = p_stored_mf->array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const Real rho = U(i,j,k,URHO);
            const Real mx  = U(i,j,k,UMX);
            const Real my  = U(i,j,k,UMY);
            const Real E   = U(i,j,k,UEDEN);
            ps(i,j,k) = pressure(rho, mx, my, E);
        });
    }
}

Real AmrLevelAdv::estTimeStep (Real /*dt_old*/)
{
    Real dt_est = 1.0e+20;
    const auto dx = geom.CellSizeArray();
    const MultiFab& S_new = get_new_data(Phi_Type);

    Real smax = 0.0;
    static int s_imex_step = 0;
    constexpr int IMEX_ACOUSTIC_WARMUP = 5;
    const bool imex_warmup = (s_imex_step < IMEX_ACOUSTIC_WARMUP);

    for (MFIter mfi(S_new); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        const auto& a = S_new.const_array(mfi);
        const Dim3 lo = lbound(bx);
        const Dim3 hi = ubound(bx);
        for (int k = lo.z; k <= hi.z; ++k)
        for (int j = lo.y; j <= hi.y; ++j)
        for (int i = lo.x; i <= hi.x; ++i) {
            const Real rho = std::max(a(i,j,k,URHO), RhoMin);
            const Real u   = std::abs(a(i,j,k,UMX) / rho);
            const Real v   = std::abs(a(i,j,k,UMY) / rho);
            const Real E   = a(i,j,k,UEDEN);
            const Real ke  = Real(0.5) * Epsilon * (u*u + v*v) * rho;
            Real p = (GammaGas - Real(1.0)) * (E - ke);
            p = std::max(p, PMin);
            const Real c = std::sqrt(GammaGas * p / (Epsilon * rho));
            const bool use_imex_cfl = (s_scheme == SolverType::SiImexDk
                                       || s_scheme == SolverType::SiImexMk);
            if (use_imex_cfl) {
                if (imex_warmup) {
                    smax = std::max({smax, u + c, v + c});
                } else {
                    smax = std::max({smax, u, v});
                }
            } else {
                smax = std::max({smax, u + c, v + c});
            }
        }
    }
    ParallelDescriptor::ReduceRealMax(smax);
    smax = std::max(smax, Small);

    const bool use_imex_cfl_outer = (s_scheme == SolverType::SiImexDk
                                     || s_scheme == SolverType::SiImexMk);
    if (use_imex_cfl_outer) ++s_imex_step;

#if (AMREX_SPACEDIM == 1)
    dt_est = cfl * dx[0] / smax;
#else
    dt_est = cfl * std::min(dx[0], dx[1]) / smax;
#endif

    if (verbose)
        Print() << "estTimeStep level " << level << ": dt = " << dt_est << "\n";

    return dt_est;
}

Real AmrLevelAdv::initialTimeStep () { return estTimeStep(0.0); }

void AmrLevelAdv::computeInitialDt (int finest_level, int /*sub_cycle*/,
                                    Vector<int>& n_cycle,
                                    const Vector<IntVect>& /*ref_ratio*/,
                                    Vector<Real>& dt_level,
                                    Real stop_time)
{
    if (level > 0) return;
    Real dt_0 = 1.0e+100;
    int n_factor = 1;
    for (int i = 0; i <= finest_level; ++i) {
        AmrLevelAdv& lev = dynamic_cast<AmrLevelAdv&>(parent->getLevel(i));
        dt_level[i] = lev.initialTimeStep();
        n_factor *= n_cycle[i];
        dt_0 = std::min(dt_0, n_factor * dt_level[i]);
    }
    const Real eps = 0.001 * dt_0;
    Real cur_time = state[Phi_Type].curTime();
    if (stop_time >= 0.0 && (cur_time + dt_0) > (stop_time - eps))
        dt_0 = stop_time - cur_time;
    n_factor = 1;
    for (int i = 0; i <= finest_level; ++i) {
        n_factor *= n_cycle[i];
        dt_level[i] = dt_0 / n_factor;
    }
}

void AmrLevelAdv::computeNewDt (int finest_level, int /*sub_cycle*/,
                                Vector<int>& n_cycle,
                                const Vector<IntVect>& /*ref_ratio*/,
                                Vector<Real>& dt_min, Vector<Real>& dt_level,
                                Real stop_time, int post_regrid_flag)
{
    if (level > 0) return;
    for (int i = 0; i <= finest_level; ++i) {
        AmrLevelAdv& lev = dynamic_cast<AmrLevelAdv&>(parent->getLevel(i));
        dt_min[i] = lev.estTimeStep(dt_level[i]);
    }

    if (post_regrid_flag == 1) {
        for (int i = 0; i <= finest_level; ++i)
            dt_min[i] = std::min(dt_min[i], dt_level[i]);
    } else {
        static Real change_max = 1.1;
        for (int i = 0; i <= finest_level; ++i)
            dt_min[i] = std::min(dt_min[i], change_max * dt_level[i]);
    }
    Real dt_0 = 1.0e+100;
    int n_factor = 1;
    for (int i = 0; i <= finest_level; ++i) {
        n_factor *= n_cycle[i];
        dt_0 = std::min(dt_0, n_factor * dt_min[i]);
    }
    const Real eps = 0.001 * dt_0;
    Real cur_time = state[Phi_Type].curTime();
    if (stop_time >= 0.0 && (cur_time + dt_0) > (stop_time - eps))
        dt_0 = stop_time - cur_time;
    n_factor = 1;
    for (int i = 0; i <= finest_level; ++i) {
        n_factor *= n_cycle[i];
        dt_level[i] = dt_0 / n_factor;
    }
}

Real AmrLevelAdv::advance (Real time, Real dt, int /*it*/, int /*ncyc*/)
{
    for (int k = 0; k < (int)desc_lst.size(); ++k) {
        state[k].allocOldData();
        state[k].swapTimeLevels(dt);
    }

    MultiFab& S_new = get_new_data(Phi_Type);
    MultiFab Sborder(grids, dmap, NUM_STATE, NUM_GROW);
    FillPatcherFill(Sborder, 0, NUM_STATE, NUM_GROW, time, Phi_Type, 0);

    MultiFab fluxes[AMREX_SPACEDIM];
    for (int j = 0; j < AMREX_SPACEDIM; ++j) {
        BoxArray ba = S_new.boxArray();
        ba.surroundingNodes(j);
        fluxes[j].define(ba, dmap, NUM_STATE, 0);
        fluxes[j].setVal(0.0);
    }

    switch (s_scheme) {
        case SolverType::Godunov:
            advance_godunov(Sborder, fluxes, dt); break;
        case SolverType::MusclHllc:
            advance_muscl_hllc(Sborder, fluxes, dt, false); break;
        case SolverType::MusclHllcLowMach:
            advance_muscl_hllc(Sborder, fluxes, dt, true); break;
        case SolverType::SiImexDk:
            advance_si_imex(Sborder, fluxes, dt, false); break;
        case SolverType::SiImexMk:
            advance_si_imex(Sborder, fluxes, dt, true); break;
    }

    MultiFab::Copy(S_new, Sborder, 0, 0, NUM_STATE, 0);
    return dt;
}

void AmrLevelAdv::advance_godunov (MultiFab& Sborder,
                                   MultiFab fluxes[],
                                   Real      dt)
{
    static bool first_call = true;
    if (first_call) {
        amrex::Print() << "\n========================================\n"
                       << "  Solver: Godunov (explicit, native MultiFab)\n"
                       << "  Riemann: HLLC\n"
                       << "========================================\n\n";
        first_call = false;
    }

    const auto dx = geom.CellSizeArray();

    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        BoxArray ba = Sborder.boxArray();
        ba.surroundingNodes(dir);
        MultiFab Fdir(ba, dmap, NUM_STATE, 0);

        for (MFIter mfi(Fdir); mfi.isValid(); ++mfi) {
            const Box& bx = mfi.validbox();
            auto const& a = Sborder.const_array(mfi);
            auto const& f = Fdir.array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                const int im = (dir == 0) ? i - 1 : i;
                const int jm = (dir == 1) ? j - 1 : j;
                const Real rL  = a(im,jm,k,URHO);
                const Real mxL = a(im,jm,k,UMX);
                const Real myL = a(im,jm,k,UMY);
                const Real EL  = a(im,jm,k,UEDEN);
                const Real rR  = a(i,j,k,URHO);
                const Real mxR = a(i,j,k,UMX);
                const Real myR = a(i,j,k,UMY);
                const Real ER  = a(i,j,k,UEDEN);

                Real Fr, Fmx, Fmy, FE;
                hllc_flux(rL, mxL, myL, EL, rR, mxR, myR, ER,
                          Fr, Fmx, Fmy, FE, dir);
                f(i,j,k,URHO)  = Fr;
                f(i,j,k,UMX)   = Fmx;
                f(i,j,k,UMY)   = Fmy;
                f(i,j,k,UEDEN) = FE;
            });
        }

        for (MFIter mfi(Sborder); mfi.isValid(); ++mfi) {
            const Box& vbx = mfi.validbox();
            auto const& a = Sborder.array(mfi);
            auto const& f = Fdir.const_array(mfi);
            const Real cdir = dt / dx[dir];
            ParallelFor(vbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                const int ip = (dir == 0) ? i + 1 : i;
                const int jp = (dir == 1) ? j + 1 : j;
                for (int n = 0; n < NUM_STATE; ++n)
                    a(i,j,k,n) -= cdir * (f(ip,jp,k,n) - f(i,j,k,n));
            });
        }

        MultiFab::Add(fluxes[dir], Fdir, 0, 0, NUM_STATE, 0);
        Sborder.FillBoundary(geom.periodicity());
    }

    for (MFIter mfi(Sborder); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        auto const& a = Sborder.array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            if (a(i,j,k,URHO) < RhoMin) a(i,j,k,URHO) = RhoMin;
            const Real rho = a(i,j,k,URHO);
            const Real mx  = a(i,j,k,UMX);
            const Real my  = a(i,j,k,UMY);
            const Real ke  = 0.5 * Epsilon * (mx*mx + my*my) / rho;
            const Real emin = ke + PMin / (GammaGas - 1.0);
            if (a(i,j,k,UEDEN) < emin) a(i,j,k,UEDEN) = emin;
        });
    }
}

void AmrLevelAdv::advance_muscl_hllc (MultiFab& Sborder,
                                      MultiFab fluxes[],
                                      Real      dt,
                                      bool      /*low_mach*/)
{
    advance_godunov(Sborder, fluxes, dt);
}

void AmrLevelAdv::advance_si_imex (MultiFab& Sborder,
                                   MultiFab fluxes[],
                                   Real      dt,
                                   bool      use_mk_closure)
{
    static bool first_call = true;
    if (first_call) {
        amrex::Print() << "\n========================================\n"
                       << "  Solver: IMEX-" << (use_mk_closure ? "MK" : "DK")
                       << " (native MultiFab + GMRES)\n"
                       << "========================================\n\n";
        first_call = false;
    }

    if (!p_stored_mf) {
        p_stored_mf = std::make_unique<MultiFab>(grids, dmap, 1, 0);
        for (MFIter mfi(*p_stored_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.tilebox();
            auto const U  = Sborder.const_array(mfi);
            auto const ps = p_stored_mf->array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                const Real rho = U(i,j,k,URHO);
                const Real mx  = U(i,j,k,UMX);
                const Real my  = U(i,j,k,UMY);
                const Real E   = U(i,j,k,UEDEN);
                ps(i,j,k) = pressure(rho, mx, my, E);
            });
        }
    }

    euler_imex_mf::imex_first_order_step_mf(Sborder, *p_stored_mf,
                                            geom, dt, use_mk_closure);
    amrex::ignore_unused(fluxes);
}

void AmrLevelAdv::writePlotFile (const std::string& dir,
                                 std::ostream&      os,
                                 VisMF::How         how)
{ AmrLevel::writePlotFile(dir, os, how); }

void AmrLevelAdv::restart (Amr& papa, std::istream& is, bool bReadSpecial)
{
    AmrLevel::restart(papa, is, bReadSpecial);
    if (level > 0 && do_reflux)
        flux_reg = std::make_unique<FluxRegister>(grids, dmap, crse_ratio,
                                                  level, NUM_STATE);
}

void AmrLevelAdv::checkPoint (const std::string& dir, std::ostream& os,
                              VisMF::How how, bool dump_old)
{ AmrLevel::checkPoint(dir, os, how, dump_old); }

void AmrLevelAdv::init (AmrLevel& old)
{
    auto* oldlev = (AmrLevelAdv*) &old;
    Real dt_new   = parent->dtLevel(level);
    Real cur_time = oldlev->state[Phi_Type].curTime();
    Real prev_time= oldlev->state[Phi_Type].prevTime();
    Real dt_old   = cur_time - prev_time;
    setTimeLevel(cur_time, dt_old, dt_new);
    MultiFab& S_new = get_new_data(Phi_Type);
    FillPatch(old, S_new, 0, cur_time, Phi_Type, 0, NUM_STATE);
}

void AmrLevelAdv::init ()
{
    Real dt        = parent->dtLevel(level);
    Real cur_time  = parent->getLevel(level - 1).get_state_data(Phi_Type).curTime();
    Real prev_time = parent->getLevel(level - 1).get_state_data(Phi_Type).prevTime();
    Real dt_old    = (cur_time - prev_time) / (Real)parent->MaxRefRatio(level - 1);
    setTimeLevel(cur_time, dt_old, dt);
    MultiFab& S_new = get_new_data(Phi_Type);
    FillCoarsePatch(S_new, 0, cur_time, Phi_Type, 0, NUM_STATE);
}

void AmrLevelAdv::post_timestep (int /*it*/) {}
void AmrLevelAdv::post_regrid (int /*lbase*/, int /*new_finest*/) {}
void AmrLevelAdv::post_restart () {}
void AmrLevelAdv::post_init (Real /*stop_time*/) {}

void AmrLevelAdv::errorEst (TagBoxArray& /*tags*/, int /*clearval*/, int /*tagval*/,
                            Real /*time*/, int /*n_error_buf*/, int /*ngrow*/) {}

void AmrLevelAdv::avgDown () {}
void AmrLevelAdv::avgDown (int /*si*/) {}
void AmrLevelAdv::reflux () {}
FluxRegister& AmrLevelAdv::getFluxReg () { return *flux_reg; }
FluxRegister& AmrLevelAdv::getFluxReg (int lev) {
    return dynamic_cast<AmrLevelAdv&>(parent->getLevel(lev)).getFluxReg();
}