// This file is used to do some amr implement, but in this imex project, we do not use it.
#ifndef tagging_K_H_
#define tagging_K_H_

#include <AMReX_TagBox.H>
#include <AMReX_Array4.H>

inline void state_error (int /*i*/, int /*j*/, int /*k*/,
                         amrex::Array4<char> const& /*tag*/,
                         amrex::Array4<const amrex::Real> const& /*phi*/,
                         amrex::Real /*phierr*/,
                         char /*tagval*/) {}

inline void grad_error (int /*i*/, int /*j*/, int /*k*/,
                        amrex::Array4<char> const& /*tag*/,
                        amrex::Array4<const amrex::Real> const& /*phi*/,
                        amrex::Real /*phigrad*/,
                        char /*tagval*/) {}

inline void get_tagging_params () {}

#endif