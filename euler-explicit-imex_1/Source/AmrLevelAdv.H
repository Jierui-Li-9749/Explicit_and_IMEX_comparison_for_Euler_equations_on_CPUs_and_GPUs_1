#ifndef AmrLevelAdv_H_
#define AmrLevelAdv_H_

#include <AMReX_AmrLevel.H>
#include <AMReX_FluxRegister.H>

#include "Constants.H"

#include <memory>

class AmrLevelAdv : public amrex::AmrLevel
{
public:
    AmrLevelAdv ();

    AmrLevelAdv (amrex::Amr&                       papa,
                 int                               lev,
                 const amrex::Geometry&            level_geom,
                 const amrex::BoxArray&            bl,
                 const amrex::DistributionMapping& dm,
                 amrex::Real                       time);

    ~AmrLevelAdv () override;

    void initData () override;

    amrex::Real advance (amrex::Real time,
                         amrex::Real dt,
                         int         iteration,
                         int         ncycle) override;

    amrex::Real estTimeStep (amrex::Real dt_old);

    amrex::Real initialTimeStep ();

    void computeInitialDt (int                              finest_level,
                           int                              sub_cycle,
                           amrex::Vector<int>&              n_cycle,
                           const amrex::Vector<amrex::IntVect>& ref_ratio,
                           amrex::Vector<amrex::Real>&      dt_level,
                           amrex::Real                      stop_time) override;

    void computeNewDt (int                              finest_level,
                       int                              sub_cycle,
                       amrex::Vector<int>&              n_cycle,
                       const amrex::Vector<amrex::IntVect>& ref_ratio,
                       amrex::Vector<amrex::Real>&      dt_min,
                       amrex::Vector<amrex::Real>&      dt_level,
                       amrex::Real                      stop_time,
                       int                              post_regrid_flag) override;

    void post_timestep (int iteration) override;
    void post_regrid (int lbase, int new_finest) override;
    void post_restart () override;
    void post_init (amrex::Real stop_time) override;

    void errorEst (amrex::TagBoxArray& tags,
                   int                 clearval,
                   int                 tagval,
                   amrex::Real         time,
                   int                 n_error_buf,
                   int                 ngrow) override;

    static void variableSetUp ();
    static void variableCleanUp ();

    void writePlotFile (const std::string& dir,
                        std::ostream&      os,
                        amrex::VisMF::How  how) override;

    void restart (amrex::Amr&   papa,
                  std::istream& is,
                  bool          bReadSpecial) override;

    void checkPoint (const std::string& dir,
                     std::ostream&      os,
                     amrex::VisMF::How  how,
                     bool               dump_old) override;

    void init (amrex::AmrLevel& old) override;
    void init () override;

    static int        verbose;
    static amrex::Real cfl;
    static int        do_reflux;
    static int        NUM_GROW;

    static SolverType s_scheme;

private:
    void avgDown ();
    void avgDown (int state_indx);
    void reflux ();

    static void read_params ();

    amrex::FluxRegister& getFluxReg ();
    amrex::FluxRegister& getFluxReg (int lev);

    void advance_godunov         (amrex::MultiFab& Sborder,
                                  amrex::MultiFab fluxes[],
                                  amrex::Real      dt);

    void advance_muscl_hllc      (amrex::MultiFab& Sborder,
                                  amrex::MultiFab fluxes[],
                                  amrex::Real      dt,
                                  bool             low_mach);

    void advance_si_imex         (amrex::MultiFab& Sborder,
                                  amrex::MultiFab fluxes[],
                                  amrex::Real      dt,
                                  bool             use_mk_closure);

    std::unique_ptr<amrex::FluxRegister> flux_reg;

    std::unique_ptr<amrex::MultiFab> p_stored_mf;
};

#endif