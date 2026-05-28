#include <AMReX.H>
#include <AMReX_Amr.H>
#include <AMReX_ParmParse.H>
#include <AMReX_AmrLevel.H>
#include <AMReX_LevelBld.H>

#include "AmrLevelAdv.H"


class LevelBldAdv : public amrex::LevelBld
{
    void variableSetUp () override   { AmrLevelAdv::variableSetUp(); }
    void variableCleanUp () override { AmrLevelAdv::variableCleanUp(); }

    amrex::AmrLevel* operator() () override {
        return new AmrLevelAdv;
    }

    amrex::AmrLevel* operator() (amrex::Amr&                        papa,
                                 int                                lev,
                                 const amrex::Geometry&             level_geom,
                                 const amrex::BoxArray&             ba,
                                 const amrex::DistributionMapping&  dm,
                                 amrex::Real                        time) override {
        return new AmrLevelAdv(papa, lev, level_geom, ba, dm, time);
    }
};

LevelBldAdv g_level_bld;

amrex::LevelBld* getLevelBld () { return &g_level_bld; }

int main (int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    {
        amrex::Real strt_time = 0.0;
        amrex::Real stop_time = 1.0;
        int max_step = -1;

        {
            amrex::ParmParse pp;
            pp.query("max_step",  max_step);
            pp.query("stop_time", stop_time);
            pp.query("strt_time", strt_time);
        }

        amrex::Amr amr(getLevelBld());
        amr.init(strt_time, stop_time);

        while (amr.okToContinue() && amr.cumTime() < stop_time &&
               (max_step < 0 || amr.levelSteps(0) < max_step))
        {
            amr.coarseTimeStep(stop_time);
        }

        if (amr.stepOfLastPlotFile() < amr.levelSteps(0))
            amr.writePlotFile();
        if (amr.stepOfLastCheckPoint() < amr.levelSteps(0))
            amr.checkPoint();
    }
    amrex::Finalize();
    return 0;
}