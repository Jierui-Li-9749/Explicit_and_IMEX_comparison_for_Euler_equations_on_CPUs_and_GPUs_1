#ifndef CONSTANTS_H_
#define CONSTANTS_H_

#include <AMReX_REAL.H>

using amrex::Real;

constexpr Real GammaGas = 1.4;     
constexpr Real RhoMin   = 1.0e-12; 
constexpr Real PMin     = 1.0e-12; 
constexpr Real Small    = 1.0e-14; 

extern Real Epsilon;
extern Real AcousticDampFactor;

constexpr int URHO  = 0;
constexpr int UMX   = 1;
constexpr int UMY   = 2;
constexpr int UEDEN = 3;
constexpr int NUM_STATE = 4;

constexpr int Phi_Type = 0;

enum class SolverType {
    Godunov,       
    MusclHllc,
    MusclHllcLowMach,
    SiImexDk,
    SiImexMk
};

#endif