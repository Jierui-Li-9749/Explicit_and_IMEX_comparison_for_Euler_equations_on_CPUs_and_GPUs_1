#ifndef ExactRiemann_H_
#define ExactRiemann_H_

#include "Constants.H"
#include <cmath>

namespace exact_riemann {

struct PrimState {
    Real rho;
    Real u;
    Real p;
};

constexpr Real RIEMANN_TOL       = 1.0e-10;
constexpr int  RIEMANN_MAX_ITERS = 100;

inline Real sound_speed (const PrimState& W) {
    return std::sqrt(GammaGas * W.p / W.rho);
}

inline void prefun (Real p, const PrimState& W, Real& f, Real& fd) {
    const Real rho = W.rho;
    const Real pk  = W.p;
    const Real ak  = sound_speed(W);
    if (p > pk) {
        const Real A = Real(2.0) / ((GammaGas + Real(1.0)) * rho);
        const Real B = (GammaGas - Real(1.0)) / (GammaGas + Real(1.0)) * pk;
        const Real q = std::sqrt(A / (p + B));
        f  = (p - pk) * q;
        fd = q * (Real(1.0) - Real(0.5) * (p - pk) / (p + B));
    } else {
        const Real pratio = p / pk;
        f = (Real(2.0) * ak / (GammaGas - Real(1.0)))
          * (std::pow(pratio, (GammaGas - Real(1.0)) / (Real(2.0) * GammaGas)) - Real(1.0));
        fd = (Real(1.0) / (rho * ak))
           * std::pow(pratio, -(GammaGas + Real(1.0)) / (Real(2.0) * GammaGas));
    }
}

inline Real guess_pstar (const PrimState& WL, const PrimState& WR) {
    const Real aL = sound_speed(WL);
    const Real aR = sound_speed(WR);
    return std::max(Real(1.0e-12),
                    Real(0.5) * (WL.p + WR.p)
                  - Real(0.125) * (WR.u - WL.u) * (WL.rho + WR.rho) * (aL + aR));
}

inline void solve_star_region (const PrimState& WL,
                               const PrimState& WR,
                               Real&            pstar,
                               Real&            ustar)
{
    pstar = guess_pstar(WL, WR);
    for (int it = 0; it < RIEMANN_MAX_ITERS; ++it) {
        Real fL, fdL, fR, fdR;
        prefun(pstar, WL, fL, fdL);
        prefun(pstar, WR, fR, fdR);
        const Real pold = pstar;
        const Real pnew = pstar - (fL + fR + WR.u - WL.u) / (fdL + fdR);
        pstar = std::max(Real(1.0e-12), pnew);
        if (Real(2.0) * std::abs(pstar - pold) / (pstar + pold) < RIEMANN_TOL)
            break;
    }
    Real fL, fdL, fR, fdR;
    prefun(pstar, WL, fL, fdL);
    prefun(pstar, WR, fR, fdR);
    ustar = Real(0.5) * (WL.u + WR.u + fR - fL);
}

inline PrimState sample_solution (Real             S,
                                  const PrimState& WL,
                                  const PrimState& WR,
                                  Real             pstar,
                                  Real             ustar)
{
    PrimState W{};
    const Real aL = sound_speed(WL);
    const Real aR = sound_speed(WR);

    if (S <= ustar) {
        if (pstar > WL.p) {
            const Real qL = std::sqrt(Real(1.0) +
                (GammaGas + Real(1.0)) / (Real(2.0) * GammaGas)
                * (pstar / WL.p - Real(1.0)));
            const Real SL = WL.u - aL * qL;
            if (S <= SL) return WL;
            W.u = ustar; W.p = pstar;
            W.rho = WL.rho * ((pstar / WL.p)
                  + (GammaGas - Real(1.0)) / (GammaGas + Real(1.0)))
                  / (((GammaGas - Real(1.0)) / (GammaGas + Real(1.0)))
                     * (pstar / WL.p) + Real(1.0));
            return W;
        }
        const Real SHL = WL.u - aL;
        const Real aStarL = aL * std::pow(pstar / WL.p,
            (GammaGas - Real(1.0)) / (Real(2.0) * GammaGas));
        const Real STL = ustar - aStarL;
        if (S <= SHL) return WL;
        if (S > STL) {
            W.u = ustar; W.p = pstar;
            W.rho = WL.rho * std::pow(pstar / WL.p, Real(1.0) / GammaGas);
            return W;
        }
        W.u   = (Real(2.0) / (GammaGas + Real(1.0)))
              * (aL + Real(0.5) * (GammaGas - Real(1.0)) * WL.u + S);
        const Real c = (Real(2.0) / (GammaGas + Real(1.0)))
                     * (aL + Real(0.5) * (GammaGas - Real(1.0)) * (WL.u - S));
        W.rho = WL.rho * std::pow(c / aL, Real(2.0) / (GammaGas - Real(1.0)));
        W.p   = WL.p   * std::pow(c / aL, Real(2.0) * GammaGas / (GammaGas - Real(1.0)));
        return W;
    }

    if (pstar > WR.p) {
        const Real qR = std::sqrt(Real(1.0) +
            (GammaGas + Real(1.0)) / (Real(2.0) * GammaGas)
            * (pstar / WR.p - Real(1.0)));
        const Real SR = WR.u + aR * qR;
        if (S >= SR) return WR;
        W.u = ustar; W.p = pstar;
        W.rho = WR.rho * ((pstar / WR.p)
              + (GammaGas - Real(1.0)) / (GammaGas + Real(1.0)))
              / (((GammaGas - Real(1.0)) / (GammaGas + Real(1.0)))
                 * (pstar / WR.p) + Real(1.0));
        return W;
    }
    const Real SHR = WR.u + aR;
    const Real aStarR = aR * std::pow(pstar / WR.p,
        (GammaGas - Real(1.0)) / (Real(2.0) * GammaGas));
    const Real STR = ustar + aStarR;
    if (S >= SHR) return WR;
    if (S <= STR) {
        W.u = ustar; W.p = pstar;
        W.rho = WR.rho * std::pow(pstar / WR.p, Real(1.0) / GammaGas);
        return W;
    }
    W.u   = (Real(2.0) / (GammaGas + Real(1.0)))
          * (-aR + Real(0.5) * (GammaGas - Real(1.0)) * WR.u + S);
    const Real c = (Real(2.0) / (GammaGas + Real(1.0)))
                 * (aR - Real(0.5) * (GammaGas - Real(1.0)) * (WR.u - S));
    W.rho = WR.rho * std::pow(c / aR, Real(2.0) / (GammaGas - Real(1.0)));
    W.p   = WR.p   * std::pow(c / aR, Real(2.0) * GammaGas / (GammaGas - Real(1.0)));
    return W;
}

} 

#endif