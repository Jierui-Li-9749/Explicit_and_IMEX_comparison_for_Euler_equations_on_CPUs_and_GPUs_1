import os
import glob
import warnings
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

warnings.filterwarnings("ignore")
import yt
yt.set_log_level("error")

GAMMA = 1.4

COLLPULSE_EPSILON = GAMMA * (1.0 / 11.0) ** 2

ROOT       = os.path.dirname(os.path.abspath(__file__))
EXEC_DIR   = os.path.dirname(ROOT)
OUTPUT_DIR = os.path.join(EXEC_DIR, "output_1d")
RIEMANN_DIR = os.path.join(OUTPUT_DIR, "riemann")
CONV_DIR_OUT = os.path.join(OUTPUT_DIR, "convergence")
SHOCK_DIR_OUT = os.path.join(OUTPUT_DIR, "shock_tube")
CONTACT_DIR_OUT = os.path.join(OUTPUT_DIR, "contact")
COLLPULSE_DIR_OUT = os.path.join(OUTPUT_DIR, "colliding_pulses")

RESULT_DIR = os.path.join(ROOT, "result", "1d_scheme")
FIG_BASE   = os.path.join(RESULT_DIR, "figures")
DATA_DIR   = os.path.join(RESULT_DIR, "data")
TABLE_DIR  = os.path.join(DATA_DIR, "convergence")
os.makedirs(FIG_BASE, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)


TESTS = {
    "sod":   {"label": "Sod Shock Tube",
              "rhoL": 1.0,    "uL": 0.0,   "pL": 1.0,
              "rhoR": 0.125,  "uR": 0.0,   "pR": 0.1,
              "x0": 0.5, "t": 0.25},
    "lax":   {"label": "Lax Shock Tube",
              "rhoL": 0.445,  "uL": 0.698, "pL": 3.528,
              "rhoR": 0.5,    "uR": 0.0,   "pR": 0.571,
              "x0": 0.5, "t": 0.14},
    "toro3": {"label": "Toro 3 (Left Blast)",
              "rhoL": 1.0,    "uL": 0.0,   "pL": 1000.0,
              "rhoR": 1.0,    "uR": 0.0,   "pR": 0.01,
              "x0": 0.5, "t": 0.012},
    "toro4": {"label": "Toro 4 (Right Blast)",
              "rhoL": 1.0,    "uL": 0.0,   "pL": 0.01,
              "rhoR": 1.0,    "uR": 0.0,   "pR": 100.0,
              "x0": 0.5, "t": 0.035},
}

CONTACT_TESTS = {
    "contact_p1": {
        "label":   r"Contact, $p=1$ (Mach $\sim 0.85$)",
        "rhoL": 1.0, "uL": 1.0, "pL": 1.0,
        "rhoR": 0.1, "uR": 1.0, "pR": 1.0,
        "x0": 0.5, "t": 0.4},
    "contact_p1e3": {
        "label":   r"Contact, $p=10^{3}$ (Mach $\sim 0.027$)",
        "rhoL": 1.0, "uL": 1.0, "pL": 1.0e3,
        "rhoR": 0.1, "uR": 1.0, "pR": 1.0e3,
        "x0": 0.5, "t": 0.4},
    "contact_p1e5": {
        "label":   r"Contact, $p=10^{5}$ (Mach $\sim 2.7\times 10^{-3}$)",
        "rhoL": 1.0, "uL": 1.0, "pL": 1.0e5,
        "rhoR": 0.1, "uR": 1.0, "pR": 1.0e5,
        "x0": 0.5, "t": 0.4},
}

COLLPULSE_TESTS = {
    "colliding_pulses_early": {"label": r"Colliding Pulses, $t=0.378$"},
    "colliding_pulses_late":  {"label": r"Colliding Pulses, $t=0.841$"},
}

SCHEMES         = [("Godunov-HLLC", "godunov1"), ("IMEX-DK-1", "imex_dk1"), ("IMEX-MK-1", "imex_mk1")]
IMEX_SCHEMES    = [("IMEX-DK-1", "imex_dk1"), ("IMEX-MK-1", "imex_mk1")]
RESOLUTIONS     = [100, 200, 400]
EPS_LIST        = ["0.01", "0.0001"]
CONTACT_LIST    = ["p1", "p1e3", "p1e5"]
COLLPULSE_LIST  = ["early", "late"]


plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "font.size": 12,
    "axes.labelsize": 13,
    "legend.fontsize": 10.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "legend.frameon": True,
    "legend.framealpha": 1.0,
    "legend.edgecolor": "0.2",
})

C_GODUNOV = "#ff7f0e"
C_DK1     = "#1f4fb8"
C_MK1     = "#d23030"

STYLE = {
    "Exact":         dict(color="black",   ls="-",    lw=1.4, zorder=1),
    "Godunov-HLLC":  dict(color=C_GODUNOV, ls="none", marker="o", ms=4.0, mfc="none", mec=C_GODUNOV, mew=0.9, zorder=4),
    "IMEX-DK-1":  dict(color=C_DK1,     ls="none", marker="s", ms=4.0, mfc="none", mec=C_DK1,     mew=0.9, zorder=3),
    "IMEX-MK-1":  dict(color=C_MK1,     ls="none", marker="^", ms=4.5, mfc="none", mec=C_MK1,     mew=0.9, zorder=2),
}

CP_STYLE = {
    "Godunov-HLLC":  dict(color=C_GODUNOV, ls="-",    lw=1.4, zorder=2),
    "IMEX-DK-1":  dict(color=C_DK1,     ls="none", marker="s", ms=4.0, mfc="none", mec=C_DK1, mew=0.9, zorder=3),
    "IMEX-MK-1":  dict(color=C_MK1,     ls="none", marker="^", ms=4.5, mfc="none", mec=C_MK1, mew=0.9, zorder=4),
}
CP_MARKEVERY = {"IMEX-DK-1": (0, 12), "IMEX-MK-1": (6, 12)}

CONV_STYLE = {
    "Godunov-HLLC":  dict(color=C_GODUNOV, marker="o", ms=7, lw=1.6, ls="--", mfc=C_GODUNOV, mec="black", mew=0.7),
    "IMEX-DK-1":  dict(color=C_DK1,     marker="s", ms=7, lw=1.6, ls="-.", mfc=C_DK1,     mec="black", mew=0.7),
    "IMEX-MK-1":  dict(color=C_MK1,     marker="^", ms=8, lw=1.6, ls=":",  mfc=C_MK1,     mec="black", mew=0.7),
}

RIEMANN_ZOOM = {
    "sod": {
        "rho": (0.88, 0.94),
        "u":   (0.91, 0.95),
        "p":   (0.88, 0.94),
        "e":   (0.91, 0.95),
    },
    "lax": {
        "rho": (0.72, 0.81),
        "u":   (0.83, 0.87),
        "p":   (0.82, 0.86),
        "e":   (0.83, 0.88),
    },
    "toro3": {
        "rho": (0.72, 0.78),
        "u":   (0.74, 0.79),
        "p":   (0.74, 0.80),
        "e":   (0.66, 0.72),
    },
    "toro4": {
        "rho": (0.21, 0.27),
        "u":   (0.55, 0.70),
        "p":   (0.21, 0.27),
        "e":   (0.27, 0.35),
    },
}

RIEMANN_INSET_LOC = {
    "sod":   {"rho": "lower left",  "u": "center",       "p": "center",       "e": "center"},
    "lax":   {"rho": "center",      "u": "center",       "p": "center",       "e": "center"},
    "toro3": {"rho": "lower center","u": "lower center", "p": "upper right",  "e": "lower left"},
    "toro4": {"rho": "lower right", "u": "upper right",  "p": "upper right",  "e": "lower right"},
}

RIEMANN_BBOX = {
    "sod": {
        "u": (0.15, 0, 1, 1),
        "p": (0.15, 0, 1, 1),
    },
    "toro3": {
        "rho": (0, 0.15, 1, 1),
        "u":   (0, 0.15, 1, 1),
        "p":   (-0.10, -0.10, 1, 1),
        "e":   (0.10, 0.10, 1, 1),
    },
    "toro4": {
        "rho": (-0.15, 0.10, 1, 1),
        "u":   (-0.30, -0.20, 1, 1),
        "p":   (-0.30, -0.20, 1, 1),
        "e":   (-0.15, 0.10, 1, 1),
    },
}

RIEMANN_INSET_SIZE = {
    "sod": {
        "e": ("16%", "14%"),
    },
}

RIEMANN_ZOOM_YLIM = {
    "sod": {
        "rho": (0.18, 0.34),
        "u":   (0.78, 0.97),
        "p":   (0.20, 0.34),
        "e":   (2.78, 3.05),
    },
    "lax": {
        "rho": (1.18, 1.33),
        "u":   (1.30, 1.58),
        "p":   (2.25, 2.60),
        "e":   (3.0, 5.5),
    },
    "toro3": {
        "rho": (4.5, 6.2),
        "u":   (17.0, 20.5),
        "p":   (300, 520),
        "e":   (1650, 2100),
    },
    "toro4": {
        "rho": (4.5, 6.2),
        "u":   (-6.35, -5.85),
        "p":   (30, 55),
        "e":   (175, 215),
    },
}

CONTACT_ZOOM   = (0.83, 0.88)
SMOOTH_ZOOM    = (-0.60, -0.40)
CP_PRESS_ZOOM  = {"early": (-1.0, 1.0),    "late":  (-13.5, -11.0)}
CP_VEL_ZOOM    = {"early": (-7.5, -6.0),   "late":  (-15.0, -12.0)}


def style_axis(ax):
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(which="both", direction="in", top=True, right=True)
    for sp in ax.spines.values():
        sp.set_linewidth(0.9)


def add_zoom_manual(ax, curves, x1, x2,
                    loc="upper right", width="22%", height="20%",
                    mark_loc=(2, 4), pad=0.06, zoom_marker_scale=1.6,
                    zoom_lw_scale=1.4, bbox=(0, 0, 1, 1), ylim=None):
    if ylim is not None:
        y1, y2 = ylim
    else:
        ys = []
        for x, y, _ in curves:
            x = np.asarray(x); y = np.asarray(y)
            m = (x >= x1) & (x <= x2)
            if m.any():
                ys.append(y[m])
        if not ys:
            return None
        yall = np.concatenate(ys)
        y1, y2 = float(np.min(yall)), float(np.max(yall))
        dyr = y2 - y1 if y2 > y1 else 1.0
        y1 -= pad * dyr; y2 += pad * dyr

    axins = inset_axes(ax, width=width, height=height, loc=loc,
                       bbox_to_anchor=bbox,
                       bbox_transform=ax.transAxes,
                       borderpad=0.6)
    for x, y, kw in curves:
        kw2 = dict(kw)
        if "ms" in kw2:
            kw2["ms"] = kw2["ms"] * zoom_marker_scale
        if "mew" in kw2:
            kw2["mew"] = max(kw2["mew"] * 1.4, 1.1)
        if "lw" in kw2:
            kw2["lw"] = kw2["lw"] * zoom_lw_scale
        axins.plot(x, y, **kw2)
    axins.set_xlim(x1, x2); axins.set_ylim(y1, y2)
    axins.set_xticklabels([]); axins.set_yticklabels([])
    axins.tick_params(which="both", direction="in", length=2)
    for sp in axins.spines.values():
        sp.set_linewidth(0.7)
    mark_inset(ax, axins, loc1=mark_loc[0], loc2=mark_loc[1],
               fc="none", ec="0.4", lw=0.7)
    return axins


def read_amrex_plotfile(plotfile, eps=1.0):
    ds = yt.load(plotfile)
    ray = ds.ortho_ray(0, (0, 0))
    srt = np.argsort(ray["x"])
    x   = np.array(ray["x"][srt])
    rho = np.array(ray["density"][srt])
    mx  = np.array(ray["momentum_x"][srt])
    E   = np.array(ray["energy"][srt])
    u   = mx / rho
    p   = (GAMMA - 1.0) * (E - 0.5 * eps * rho * u * u)
    t   = float(ds.current_time)
    return x, rho, u, p, E, t


def find_final_plot(outdir):
    plts = sorted(glob.glob(os.path.join(outdir, "plt[0-9]*")))
    plts = [p for p in plts if "old" not in p]
    return plts[-1] if plts else None


def exact_riemann(x, t, rhoL, uL, pL, rhoR, uR, pR, x0=0.5, gamma=1.4):
    cL = np.sqrt(gamma * pL / rhoL)
    cR = np.sqrt(gamma * pR / rhoR)

    def fK(p, pK, rhoK, cK):
        if p > pK:
            AK = 2.0 / ((gamma + 1.0) * rhoK)
            BK = (gamma - 1.0) / (gamma + 1.0) * pK
            return (p - pK) * np.sqrt(AK / (p + BK))
        return 2.0 * cK / (gamma - 1.0) * ((p / pK) ** ((gamma - 1.0) / (2.0 * gamma)) - 1.0)

    def dfK(p, pK, rhoK, cK):
        if p > pK:
            AK = 2.0 / ((gamma + 1.0) * rhoK)
            BK = (gamma - 1.0) / (gamma + 1.0) * pK
            return np.sqrt(AK / (p + BK)) * (1.0 - (p - pK) / (2.0 * (p + BK)))
        return 1.0 / (rhoK * cK) * (p / pK) ** (-(gamma + 1.0) / (2.0 * gamma))

    p_g = max(0.5 * (pL + pR), 1e-8)
    for _ in range(200):
        f  = fK(p_g, pL, rhoL, cL) + fK(p_g, pR, rhoR, cR) + (uR - uL)
        df = dfK(p_g, pL, rhoL, cL) + dfK(p_g, pR, rhoR, cR)
        dp = -f / df
        p_n = p_g + dp
        if p_n <= 0:
            p_n = 0.5 * p_g
        if abs(p_n - p_g) / abs(p_n) < 1e-10:
            p_g = p_n; break
        p_g = p_n
    p_star = p_g
    u_star = 0.5 * (uL + uR) + 0.5 * (fK(p_star, pR, rhoR, cR) - fK(p_star, pL, rhoL, cL))

    rho = np.zeros_like(x); u = np.zeros_like(x); p = np.zeros_like(x)
    s = (x - x0) / max(t, 1e-30)

    for i, si in enumerate(s):
        if si < u_star:
            if p_star > pL:
                rhoL_s = rhoL * ((p_star/pL + (gamma-1)/(gamma+1)) /
                                 ((gamma-1)/(gamma+1) * p_star/pL + 1))
                SL = uL - cL * np.sqrt((gamma+1)/(2*gamma) * p_star/pL + (gamma-1)/(2*gamma))
                if si < SL: rho[i], u[i], p[i] = rhoL, uL, pL
                else:        rho[i], u[i], p[i] = rhoL_s, u_star, p_star
            else:
                cL_s = cL * (p_star/pL) ** ((gamma-1)/(2*gamma))
                SHL = uL - cL; STL = u_star - cL_s
                if si < SHL: rho[i], u[i], p[i] = rhoL, uL, pL
                elif si > STL:
                    rho[i] = rhoL * (p_star/pL) ** (1/gamma)
                    u[i], p[i] = u_star, p_star
                else:
                    u_f = 2/(gamma+1) * (cL + (gamma-1)/2 * uL + si)
                    c_f = 2/(gamma+1) * (cL + (gamma-1)/2 * (uL - si))
                    rho[i] = rhoL * (c_f/cL) ** (2/(gamma-1))
                    u[i] = u_f
                    p[i] = pL * (c_f/cL) ** (2*gamma/(gamma-1))
        else:
            if p_star > pR:
                rhoR_s = rhoR * ((p_star/pR + (gamma-1)/(gamma+1)) /
                                 ((gamma-1)/(gamma+1) * p_star/pR + 1))
                SR = uR + cR * np.sqrt((gamma+1)/(2*gamma) * p_star/pR + (gamma-1)/(2*gamma))
                if si > SR: rho[i], u[i], p[i] = rhoR, uR, pR
                else:        rho[i], u[i], p[i] = rhoR_s, u_star, p_star
            else:
                cR_s = cR * (p_star/pR) ** ((gamma-1)/(2*gamma))
                SHR = uR + cR; STR = u_star + cR_s
                if si > SHR: rho[i], u[i], p[i] = rhoR, uR, pR
                elif si < STR:
                    rho[i] = rhoR * (p_star/pR) ** (1/gamma)
                    u[i], p[i] = u_star, p_star
                else:
                    u_f = 2/(gamma+1) * (-cR + (gamma-1)/2 * uR + si)
                    c_f = 2/(gamma+1) * (cR - (gamma-1)/2 * (uR - si))
                    rho[i] = rhoR * (c_f/cR) ** (2/(gamma-1))
                    u[i] = u_f
                    p[i] = pR * (c_f/cR) ** (2*gamma/(gamma-1))
    return rho, u, p


def plot_riemann(test_name, scheme_set, save_name):
    test = TESTS[test_name]
    figdir = os.path.join(FIG_BASE, test_name); os.makedirs(figdir, exist_ok=True)

    x_e = np.linspace(0.001, 0.999, 2000)
    rho_e, u_e, p_e = exact_riemann(
        x_e, test["t"], test["rhoL"], test["uL"], test["pL"],
        test["rhoR"], test["uR"], test["pR"], test["x0"], GAMMA)
    e_e = p_e / (rho_e * (GAMMA - 1.0))

    sims = {}
    for label, suffix in scheme_set:
        outdir = os.path.join(RIEMANN_DIR, f"{test_name}_{suffix}")
        plt_path = find_final_plot(outdir)
        if plt_path is None:
            print(f"  [skip] {test_name}/{label}"); continue
        x, rho, u, p, E, t = read_amrex_plotfile(plt_path)
        e = p / (rho * (GAMMA - 1.0))
        sims[label] = (x, rho, u, p, e)

    if not sims:
        print(f"  [skip {test_name}]"); return

    fields = [("rho", r"$\rho$", rho_e),
              ("u",   r"$u$",    u_e),
              ("p",   r"$p$",    p_e),
              ("e",   r"$e$",    e_e)]
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.2), constrained_layout=True)
    axes = axes.ravel()
    for ax, (fname, ylabel, exact_arr) in zip(axes, fields):
        ax.plot(x_e, exact_arr, label="Exact", **STYLE["Exact"])
        curves = [(x_e, exact_arr, dict(STYLE["Exact"]))]
        for label, _ in scheme_set:
            if label not in sims: continue
            x, rho, u, p, e = sims[label]
            yvals = {"rho": rho, "u": u, "p": p, "e": e}[fname]
            ax.plot(x, yvals, label=label, **STYLE[label])
            curves.append((x, yvals, dict(STYLE[label])))
        ax.set_xlabel("x"); ax.set_ylabel(ylabel)
        style_axis(ax)

        zoom_range = RIEMANN_ZOOM.get(test_name, {}).get(fname)
        inset_loc  = RIEMANN_INSET_LOC.get(test_name, {}).get(fname, "upper right")
        zoom_ylim  = RIEMANN_ZOOM_YLIM.get(test_name, {}).get(fname)
        zoom_bbox  = RIEMANN_BBOX.get(test_name, {}).get(fname, (0, 0, 1, 1))
        zoom_size  = RIEMANN_INSET_SIZE.get(test_name, {}).get(fname, ("22%", "20%"))
        if zoom_range is not None:
            add_zoom_manual(ax, curves, zoom_range[0], zoom_range[1],
                            loc=inset_loc, ylim=zoom_ylim, bbox=zoom_bbox,
                            width=zoom_size[0], height=zoom_size[1])
    axes[0].legend(loc="best")
    out = os.path.join(figdir, save_name)
    fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"  ✓ {out}")


def smooth_sin4_exact(x, t):
    return 2.0 + np.sin(np.pi * (x - t))**4


def compute_density_errors(x_num, rho_num, t):
    rho_exact = smooth_sin4_exact(x_num, t)
    err = rho_num - rho_exact
    n = len(x_num)
    L1   = np.sum(np.abs(err)) / n
    L2   = np.sqrt(np.sum(err**2) / n)
    Linf = np.max(np.abs(err))
    return L1, L2, Linf


def plot_smooth_sin4_profile(scheme_set, save_name):
    figdir = os.path.join(FIG_BASE, "smooth_sin4"); os.makedirs(figdir, exist_ok=True)

    sims = {}
    for label, suffix in scheme_set:
        outdir = os.path.join(CONV_DIR_OUT, f"smooth_sin4_400_{suffix}")
        plt_path = find_final_plot(outdir)
        if plt_path is None:
            print(f"  [skip] smooth_sin4/{label}"); continue
        x, rho, u, p, E, t = read_amrex_plotfile(plt_path)
        sims[label] = (x, rho, t)

    if not sims:
        print("  [skip smooth_sin4 profile]"); return

    fig, ax = plt.subplots(1, 1, figsize=(7.4, 4.3), constrained_layout=True)
    t_used = next(iter(sims.values()))[2]
    x_e = np.linspace(-1, 1, 2000)
    rho_e = smooth_sin4_exact(x_e, t_used)
    ax.plot(x_e, rho_e, label="Exact", **STYLE["Exact"])
    curves = [(x_e, rho_e, dict(STYLE["Exact"]))]
    for label, _ in scheme_set:
        if label not in sims: continue
        x, rho, _ = sims[label]
        ax.plot(x, rho, label=label, **STYLE[label])
        curves.append((x, rho, dict(STYLE[label])))

    ax.set_xlabel("x"); ax.set_ylabel(r"$\rho$"); ax.set_xlim(-1, 1)
    style_axis(ax); ax.legend(loc="center")
    add_zoom_manual(ax, curves, SMOOTH_ZOOM[0], SMOOTH_ZOOM[1],
                    loc="upper center",
                    bbox=(0, 0, 1, 1))
    out = os.path.join(figdir, save_name)
    fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"  ✓ {out}")


def smooth_sin4_convergence():
    figdir = os.path.join(FIG_BASE, "smooth_sin4"); os.makedirs(figdir, exist_ok=True)

    errors = {label: {"N": [], "L1": [], "L2": [], "Linf": []}
              for label, _ in SCHEMES}

    for N in RESOLUTIONS:
        for label, suffix in SCHEMES:
            outdir = os.path.join(CONV_DIR_OUT, f"smooth_sin4_{N}_{suffix}")
            plt_path = find_final_plot(outdir)
            if plt_path is None:
                print(f"  [skip] N={N}/{label}"); continue
            x, rho, u, p, E, t = read_amrex_plotfile(plt_path)
            L1, L2, Linf = compute_density_errors(x, rho, t)
            errors[label]["N"].append(N)
            errors[label]["L1"].append(L1)
            errors[label]["L2"].append(L2)
            errors[label]["Linf"].append(Linf)

    table_path = os.path.join(TABLE_DIR, "smooth_sin4_convergence.txt")
    with open(table_path, "w") as f:
        f.write("Table: Toro-Titarev smooth advection convergence (sin^4, t=2.0)\n")
        f.write("Domain [-1,1] periodic, u=p=1, rho=2+sin^4(pi*x)\n\n")
        f.write(f"{'Method':<14}{'N':>6}{'L1(rho)':>14}{'order':>8}"
                f"{'L2(rho)':>14}{'order':>8}{'Linf(rho)':>14}{'order':>8}\n")
        f.write("-" * 86 + "\n")
        for label, _ in SCHEMES:
            data = errors[label]
            for i, N in enumerate(data["N"]):
                row = f"{label:<14}{N:>6}"
                for k in ("L1", "L2", "Linf"):
                    val = data[k][i]
                    if i == 0:
                        order_str = "  -- "
                    else:
                        prev_val = data[k][i-1]
                        prev_N = data["N"][i-1]
                        if val > 0 and prev_val > 0:
                            order = np.log(prev_val / val) / np.log(N / prev_N)
                            order_str = f"{order:>5.2f}"
                        else:
                            order_str = "  -- "
                    row += f"{val:>14.4e}{order_str:>8}"
                f.write(row + "\n")
            f.write("\n")
    print(f"  ✓ {table_path}")
    with open(table_path) as f:
        print(); print(f.read())

    if any(errors[label]["N"] for label, _ in SCHEMES):
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), constrained_layout=True)
        panels = [("L1", r"$L_1(\rho)$"), ("L2", r"$L_2(\rho)$"), ("Linf", r"$L_\infty(\rho)$")]

        for ax, (key, ylabel) in zip(axes, panels):
            for label, _ in SCHEMES:
                if not errors[label]["N"]: continue
                Ns = np.array(errors[label]["N"], dtype=float)
                vals = np.array(errors[label][key], dtype=float)
                ax.loglog(Ns, vals, label=label, **CONV_STYLE[label])

            if errors[SCHEMES[0][0]]["N"]:
                Ns_ref = np.array(errors[SCHEMES[0][0]]["N"], dtype=float)
                v0 = errors[SCHEMES[0][0]][key][0]
                ax.loglog(Ns_ref, v0 * (Ns_ref[0] / Ns_ref),
                          ls=":", color="0.4", lw=1.2, label=r"$O(h)$")

            ax.set_xlabel(r"$N_x$"); ax.set_ylabel(ylabel)
            ax.tick_params(which="both", direction="in", top=True, right=True)
            for sp in ax.spines.values(): sp.set_linewidth(0.9)
        axes[0].legend(loc="best")
        out = os.path.join(figdir, "smooth_sin4_convergence.png")
        fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)
        print(f"  ✓ {out}")


def plot_shock_tube(eps, scheme_set, save_name):
    figdir = os.path.join(FIG_BASE, "shock_tube", f"eps_{eps}"); os.makedirs(figdir, exist_ok=True)
    eps_val = float(eps)

    sims = {}
    for label, suffix in scheme_set:
        outdir = os.path.join(SHOCK_DIR_OUT, f"eps_{eps}_{suffix}")
        plt_path = find_final_plot(outdir)
        if plt_path is None:
            print(f"  [skip] eps={eps}/{label}"); continue
        x, rho, u, p, E, t = read_amrex_plotfile(plt_path, eps=eps_val)
        sims[label] = (x, rho, u, p, t)

    if not sims:
        print(f"  [skip eps={eps}]"); return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)

    ax = axes[0]
    for label, _ in scheme_set:
        if label not in sims: continue
        x, rho, u, p, t = sims[label]
        ax.plot(x, p, label=label, **STYLE[label])
    ax.set_xlabel("x"); ax.set_ylabel(r"$p$")
    ax.ticklabel_format(useOffset=False, style="plain", axis="y")
    style_axis(ax)
    ax.legend(loc="best")

    ax = axes[1]
    for label, _ in scheme_set:
        if label not in sims: continue
        x, rho, u, p, t = sims[label]
        ax.plot(x, rho * u, label=label, **STYLE[label])
    ax.set_xlabel("x"); ax.set_ylabel(r"$q$")
    ax.ticklabel_format(useOffset=False, style="plain", axis="y")
    style_axis(ax)

    out = os.path.join(figdir, save_name)
    fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"  ✓ {out}")


def shock_tube_summary():
    out_path = os.path.join(TABLE_DIR, "shock_tube_summary.txt")
    with open(out_path, "w") as f:
        f.write("Table: Boscheri 5.3 shock tube performance summary\n")
        f.write("(Initial: rho=1, u=0; pL=1+eps, pR=1; N=500, CFL=0.4)\n\n")
        f.write(f"{'eps':<10}{'Scheme':<14}{'t_final':>10}{'Steps':>8}"
                f"{'min(p)':>16}{'max(p)':>16}{'p_jump':>16}\n")
        f.write("-" * 90 + "\n")

        for eps in EPS_LIST:
            god_steps = None
            for label, suffix in SCHEMES:
                outdir = os.path.join(SHOCK_DIR_OUT, f"eps_{eps}_{suffix}")
                plt_path = find_final_plot(outdir)
                if plt_path is None: continue
                x, rho, u, p, E, t = read_amrex_plotfile(plt_path, eps=float(eps))
                steps = int(os.path.basename(plt_path).replace("plt", ""))
                pmin, pmax = p.min(), p.max()
                jump = pmax - pmin
                if label == "Godunov-HLLC":
                    god_steps = steps
                f.write(f"{eps:<10}{label:<14}{t:>10.4f}{steps:>8d}"
                        f"{pmin:>16.6e}{pmax:>16.6e}{jump:>16.4e}\n")
            f.write("\n")

        f.write("Speedup (vs Godunov-HLLC):\n\n")
        for eps in EPS_LIST:
            god_steps = None
            for label, suffix in SCHEMES:
                outdir = os.path.join(SHOCK_DIR_OUT, f"eps_{eps}_{suffix}")
                plt_path = find_final_plot(outdir)
                if plt_path is None: continue
                steps = int(os.path.basename(plt_path).replace("plt", ""))
                if label == "Godunov-HLLC":
                    god_steps = steps
                elif god_steps:
                    sp = god_steps / steps
                    f.write(f"  eps={eps}: {label} -> {sp:.1f}x faster\n")
            f.write("\n")

    print(f"  ✓ {out_path}")
    with open(out_path) as f:
        print(); print(f.read())


def plot_contact_rho_panel(scheme_set, save_name="contact_rho_all.png"):
    figdir = os.path.join(FIG_BASE, "contact"); os.makedirs(figdir, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), constrained_layout=True)

    for ax, p_label in zip(axes, CONTACT_LIST):
        test_name = f"contact_{p_label}"
        test = CONTACT_TESTS[test_name]

        x_e = np.linspace(0.001, 0.999, 2000)
        rho_e, _, _ = exact_riemann(
            x_e, test["t"], test["rhoL"], test["uL"], test["pL"],
            test["rhoR"], test["uR"], test["pR"], test["x0"], GAMMA)

        ax.plot(x_e, rho_e, label="Exact", **STYLE["Exact"])
        curves = [(x_e, rho_e, dict(STYLE["Exact"]))]

        for label, suffix in scheme_set:
            outdir = os.path.join(CONTACT_DIR_OUT, f"{test_name}_{suffix}")
            plt_path = find_final_plot(outdir)
            if plt_path is None:
                print(f"  [skip] {test_name}/{label}"); continue
            x, rho, _, _, _, _ = read_amrex_plotfile(plt_path)
            ax.plot(x, rho, label=label, **STYLE[label])
            curves.append((x, rho, dict(STYLE[label])))

        if   p_label == "p1":   panel_title = r"$p=1$"
        elif p_label == "p1e3": panel_title = r"$p=10^{3}$"
        elif p_label == "p1e5": panel_title = r"$p=10^{5}$"
        else:                   panel_title = ""
        ax.set_title(panel_title, fontsize=13)
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$\rho$")
        style_axis(ax)
        add_zoom_manual(ax, curves, CONTACT_ZOOM[0], CONTACT_ZOOM[1],
                        loc="center", ylim=(0.95, 1.005))

    axes[0].legend(loc="lower left")

    out = os.path.join(figdir, save_name)
    fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"  ✓ {out}")


def contact_summary():
    out_path = os.path.join(TABLE_DIR, "contact_summary.txt")
    with open(out_path, "w") as f:
        f.write("Table: Contact-discontinuity pressure sweep\n")
        f.write("(Initial: rhoL=1, rhoR=0.1, u=1 uniform, p uniform; "
                "N=400, CFL=0.4, t_end=0.4)\n")
        f.write("Contact width = number of cells where rho between 0.95*rhoR and 0.95*rhoL.\n\n")
        f.write(f"{'pressure':<12}{'Scheme':<14}{'t_final':>10}{'Steps':>8}"
                f"{'contact_width':>16}{'min(p)':>14}{'max(p)':>14}\n")
        f.write("-" * 88 + "\n")

        for p_label in CONTACT_LIST:
            test_name = f"contact_{p_label}"
            test = CONTACT_TESTS[test_name]
            god_steps = None
            for label, suffix in SCHEMES:
                outdir = os.path.join(CONTACT_DIR_OUT, f"{test_name}_{suffix}")
                plt_path = find_final_plot(outdir)
                if plt_path is None: continue
                x, rho, u, p, E, t = read_amrex_plotfile(plt_path)
                steps = int(os.path.basename(plt_path).replace("plt", ""))
                lo = 0.95 * test["rhoR"]
                hi = 0.95 * test["rhoL"]
                width = int(np.sum((rho > lo) & (rho < hi)))
                pmin, pmax = float(p.min()), float(p.max())
                if label == "Godunov-HLLC":
                    god_steps = steps
                f.write(f"{p_label:<12}{label:<14}{t:>10.4f}{steps:>8d}"
                        f"{width:>16d}{pmin:>14.6e}{pmax:>14.6e}\n")
            f.write("\n")

        f.write("Speedup (vs Godunov-HLLC):\n\n")
        for p_label in CONTACT_LIST:
            test_name = f"contact_{p_label}"
            god_steps = None
            for label, suffix in SCHEMES:
                outdir = os.path.join(CONTACT_DIR_OUT, f"{test_name}_{suffix}")
                plt_path = find_final_plot(outdir)
                if plt_path is None: continue
                steps = int(os.path.basename(plt_path).replace("plt", ""))
                if label == "Godunov-HLLC":
                    god_steps = steps
                elif god_steps:
                    sp = god_steps / steps
                    f.write(f"  {p_label}: {label} -> {sp:.1f}x faster\n")
            f.write("\n")

    print(f"  ✓ {out_path}")
    with open(out_path) as f:
        print(); print(f.read())


def plot_colliding_pulses(stage, scheme_set, save_name):
    figdir = os.path.join(FIG_BASE, "colliding_pulses"); os.makedirs(figdir, exist_ok=True)
    test_name = f"colliding_pulses_{stage}"
    label_test = COLLPULSE_TESTS[test_name]["label"]

    gamma_gas = 1.4
    rho_ref   = 1.0
    u_ref     = 1.0
    rho0_bar  = 0.955
    u0_bar    = 2.0 * np.sqrt(gamma_gas)
    p_ref     = rho_ref * rho0_bar * (u_ref * u0_bar)**2

    sims = {}
    for label, suffix in scheme_set:
        outdir = os.path.join(COLLPULSE_DIR_OUT, f"{stage}_{suffix}")
        plt_path = find_final_plot(outdir)
        if plt_path is None:
            print(f"  [skip] {test_name}/{label}"); continue
        x, rho, u, p, E, t = read_amrex_plotfile(plt_path, eps=COLLPULSE_EPSILON)
        sims[label] = (x, rho, u, p, t)

    if not sims:
        print(f"  [skip {test_name}]"); return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)

    def _plot_with_cp_style(ax, x, y, label):
        kwargs = dict(CP_STYLE[label])
        if label in CP_MARKEVERY:
            kwargs["markevery"] = CP_MARKEVERY[label]
        ax.plot(x, y, label=label, **kwargs)

    ax = axes[0]
    for label, _ in scheme_set:
        if label not in sims: continue
        x, rho, _, _, _ = sims[label]
        _plot_with_cp_style(ax, x, rho / rho_ref, label)
    ax.set_xlabel("x"); ax.set_ylabel(r"$\rho/\rho^0_{\mathrm{ref}}$"); style_axis(ax)
    ax.legend(loc="best")
    ax.set_title(label_test, fontsize=12)

    ax = axes[1]
    for label, _ in scheme_set:
        if label not in sims: continue
        x, _, u, _, _ = sims[label]
        _plot_with_cp_style(ax, x, u / u_ref, label)
    ax.set_xlabel("x"); ax.set_ylabel(r"$u/u^0_{\mathrm{ref}}$"); style_axis(ax)

    ax = axes[2]
    for label, _ in scheme_set:
        if label not in sims: continue
        x, _, _, p, _ = sims[label]
        _plot_with_cp_style(ax, x, p / p_ref, label)
    ax.set_xlabel("x"); ax.set_ylabel(r"$p/p^0_{\mathrm{ref}}$"); style_axis(ax)

    out = os.path.join(figdir, save_name)
    fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"  ✓ {out}")


def plot_colliding_pulses_paper_style(scheme_set, save_prefix):
    figdir = os.path.join(FIG_BASE, "colliding_pulses"); os.makedirs(figdir, exist_ok=True)

    gamma_gas = 1.4
    rho_ref   = 1.0
    u_ref     = 1.0
    rho0_bar  = 0.955
    u0_bar    = 2.0 * np.sqrt(gamma_gas)
    p_ref     = rho_ref * rho0_bar * (u_ref * u0_bar)**2

    M_ref     = 1.0 / 11.0
    rho0_d    = rho_ref * rho0_bar
    p0_d      = p_ref * 1.0
    p1_d      = p_ref * 2.0 * gamma_gas
    u0_d      = u_ref * u0_bar

    def initial_p_u(x_arr):
        L_pulse  = 22.0
        cos_term = 1.0 - np.cos(2.0 * np.pi * x_arr / L_pulse)
        sgnx     = np.sign(x_arr)
        p_init   = p0_d + 0.5 * M_ref * p1_d * cos_term
        u_init   = -0.5 * u0_d * sgnx * cos_term
        return p_init, u_init

    stages = [("early", r"(a) $t = 0.378$"),
              ("late",  r"(b) $t = 0.841$")]

    data = {}
    for stage, _ in stages:
        sims = {}
        for label, suffix in scheme_set:
            outdir = os.path.join(COLLPULSE_DIR_OUT, f"{stage}_{suffix}")
            plt_path = find_final_plot(outdir)
            if plt_path is None:
                print(f"  [skip] colliding_pulses_{stage}/{label}"); continue
            x, rho, u, p, E, t = read_amrex_plotfile(plt_path, eps=COLLPULSE_EPSILON)
            sims[label] = (x, rho, u, p)
        data[stage] = sims

    if not any(data.values()):
        print("  [skip colliding_pulses paper-style]"); return

    x_ref = None
    for stage in data:
        for label in data[stage]:
            x_ref = data[stage][label][0]
            break
        if x_ref is not None: break
    p_init, u_init = initial_p_u(x_ref) if x_ref is not None else (None, None)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    for ax, (stage, sub_label) in zip(axes, stages):
        sims = data[stage]
        curves = []
        for label, _ in scheme_set:
            if label not in sims: continue
            x, _, _, p = sims[label]
            kwargs = dict(CP_STYLE[label])
            if label in CP_MARKEVERY:
                kwargs["markevery"] = CP_MARKEVERY[label]
            ax.plot(x, p / p_ref, label=label, **kwargs)
            curves.append((x, p / p_ref, dict(CP_STYLE[label])))
        if p_init is not None:
            ax.plot(x_ref, p_init / p_ref, "k--", linewidth=1.0,
                    label="Initial", alpha=0.7)
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$p/p^0_{\mathrm{ref}}$")
        ax.set_title(sub_label, fontsize=12)
        style_axis(ax)
        z = CP_PRESS_ZOOM.get(stage)
        if z is not None and curves:
            inset_loc = "upper left" if stage == "early" else "upper center"
            add_zoom_manual(ax, curves, z[0], z[1], loc=inset_loc)
    axes[0].legend(loc="upper right")
    out_p = os.path.join(figdir, f"{save_prefix}_pressure.png")
    fig.savefig(out_p, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"  ✓ {out_p}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    for ax, (stage, sub_label) in zip(axes, stages):
        sims = data[stage]
        curves = []
        for label, _ in scheme_set:
            if label not in sims: continue
            x, _, u, _ = sims[label]
            kwargs = dict(CP_STYLE[label])
            if label in CP_MARKEVERY:
                kwargs["markevery"] = CP_MARKEVERY[label]
            ax.plot(x, u / u_ref, label=label, **kwargs)
            curves.append((x, u / u_ref, dict(CP_STYLE[label])))
        if u_init is not None:
            ax.plot(x_ref, u_init / u_ref, "k--", linewidth=1.0,
                    label="Initial", alpha=0.7)
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$u/u^0_{\mathrm{ref}}$")
        ax.set_title(sub_label, fontsize=12)
        style_axis(ax)
        z = CP_VEL_ZOOM.get(stage)
        if z is not None and curves:
            if stage == "early":
                add_zoom_manual(ax, curves, z[0], z[1], loc="upper right",
                                width="18%", height="16%",
                                bbox=(-0.23, 0, 1, 1))
            else:
                add_zoom_manual(ax, curves, z[0], z[1], loc="center",
                                width="18%", height="16%",
                                bbox=(-0.20, -0.05, 1, 1))
    axes[0].legend(loc="lower left")
    out_u = os.path.join(figdir, f"{save_prefix}_velocity.png")
    fig.savefig(out_u, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"  ✓ {out_u}")


def riemann_summary():
    out_path = os.path.join(TABLE_DIR, "riemann_summary.txt")
    with open(out_path, "w") as f:
        f.write("Table: Riemann tests time-step summary\n")
        f.write("(Domain [0,1], N=400, CFL=0.4, transmissive BCs)\n\n")
        f.write(f"{'Test':<10}{'Scheme':<14}{'t_final':>10}{'Steps':>10}\n")
        f.write("-" * 44 + "\n")

        for test_name in ["sod", "lax", "toro3", "toro4"]:
            for label, suffix in SCHEMES:
                outdir = os.path.join(RIEMANN_DIR, f"{test_name}_{suffix}")
                plt_path = find_final_plot(outdir)
                if plt_path is None: continue
                _, _, _, _, _, t = read_amrex_plotfile(plt_path)
                steps = int(os.path.basename(plt_path).replace("plt", ""))
                f.write(f"{test_name:<10}{label:<14}{t:>10.4f}{steps:>10d}\n")
            f.write("\n")

        f.write("Speedup (vs Godunov-HLLC):\n\n")
        for test_name in ["sod", "lax", "toro3", "toro4"]:
            god_steps = None
            for label, suffix in SCHEMES:
                outdir = os.path.join(RIEMANN_DIR, f"{test_name}_{suffix}")
                plt_path = find_final_plot(outdir)
                if plt_path is None: continue
                steps = int(os.path.basename(plt_path).replace("plt", ""))
                if label == "Godunov-HLLC":
                    god_steps = steps
                elif god_steps:
                    sp = god_steps / steps
                    f.write(f"  {test_name}: {label} -> {sp:.2f}x\n")
            f.write("\n")

    print(f"  ✓ {out_path}")
    with open(out_path) as f:
        print(); print(f.read())


def colliding_pulses_summary():
    out_path = os.path.join(TABLE_DIR, "colliding_pulses_summary.txt")
    with open(out_path, "w") as f:
        f.write("Table: Colliding-pulses time-step summary\n")
        f.write("(Iampietro et al. 2020; M_ref=1/11, domain [-22,22] periodic, "
                "N=400, CFL=0.4)\n\n")
        f.write(f"{'Stage':<10}{'Scheme':<14}{'t_final':>10}{'Steps':>10}\n")
        f.write("-" * 44 + "\n")

        for stage in COLLPULSE_LIST:
            for label, suffix in SCHEMES:
                outdir = os.path.join(COLLPULSE_DIR_OUT, f"{stage}_{suffix}")
                plt_path = find_final_plot(outdir)
                if plt_path is None: continue
                _, _, _, _, _, t = read_amrex_plotfile(plt_path)
                steps = int(os.path.basename(plt_path).replace("plt", ""))
                f.write(f"{stage:<10}{label:<14}{t:>10.4f}{steps:>10d}\n")
            f.write("\n")

        f.write("Speedup (vs Godunov-HLLC):\n\n")
        for stage in COLLPULSE_LIST:
            god_steps = None
            for label, suffix in SCHEMES:
                outdir = os.path.join(COLLPULSE_DIR_OUT, f"{stage}_{suffix}")
                plt_path = find_final_plot(outdir)
                if plt_path is None: continue
                steps = int(os.path.basename(plt_path).replace("plt", ""))
                if label == "Godunov-HLLC":
                    god_steps = steps
                elif god_steps:
                    sp = god_steps / steps
                    f.write(f"  {stage}: {label} -> {sp:.2f}x\n")
            f.write("\n")

    print(f"  ✓ {out_path}")
    with open(out_path) as f:
        print(); print(f.read())


def main():
    import sys
    only = sys.argv[1] if len(sys.argv) > 1 else "all"

    print("Generating 1D scheme comparison plots ...")
    print(f"  reading from: {OUTPUT_DIR}")
    print(f"  writing to:   {RESULT_DIR}")
    print(f"  mode: {only}\n")

    if only in ("all", "riemann"):
        print("=== Riemann tests ===")
        for test_name in ["sod", "lax", "toro3", "toro4"]:
            print(f"--- {test_name} ---")
            plot_riemann(test_name, SCHEMES, f"{test_name}_all_solvers.png")
        riemann_summary()

    if only in ("all", "smooth"):
        print("\n=== Toro-Titarev smooth sin^4 convergence ===")
        plot_smooth_sin4_profile(SCHEMES, "smooth_sin4_profile.png")
        smooth_sin4_convergence()

    if only in ("all", "shock_tube"):
        print("\n=== Boscheri 5.3 shock tube ===")
        for eps in EPS_LIST:
            print(f"--- eps={eps} ---")
            plot_shock_tube(eps, SCHEMES, f"shock_tube_eps_{eps}_all_solvers.png")
        shock_tube_summary()

    if only in ("all", "contact"):
        print("\n=== Contact discontinuity, pressure sweep ===")
        plot_contact_rho_panel(SCHEMES, "contact_rho_all.png")
        contact_summary()

    if only in ("all", "colliding_pulses"):
        print("\n=== Colliding pulses (Iampietro et al. 2020) ===")
        for stage in COLLPULSE_LIST:
            test_name = f"colliding_pulses_{stage}"
            print(f"--- {test_name} ---")
            plot_colliding_pulses(stage, SCHEMES,
                                  f"{test_name}_all_solvers.png")
        print("--- paper-style (p and u, normalised) ---")
        plot_colliding_pulses_paper_style(SCHEMES, "colliding_pulses")
        colliding_pulses_summary()

    print("\nDone.")


if __name__ == "__main__":
    main()