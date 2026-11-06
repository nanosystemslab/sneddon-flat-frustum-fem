"""
Contact stress under the punch (both geometries, FEM + Sneddon), log y-axis.
Generates comparison_contact_stress_log_fig1.pdf (manuscript Figure 7) and the
base-size comparison_contact_stress_log.pdf in results_comparison/.

Run after: python flat_punch.py && python frustum.py
"""
import sys
import numpy as np
import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Optional: personal figure-styling module. Falls back to matplotlib
# defaults if `figure_style` is not importable (set FIGURE_STYLE_DIR to its parent folder).
try:
    if os.environ.get("FIGURE_STYLE_DIR"):          # the folder that holds figure_style/
        sys.path.append(os.environ["FIGURE_STYLE_DIR"])
    from figure_style.style import apply_style, save_figure, get_colors, TOL_COLORS, FONT_LABEL  # noqa: E402
except ImportError:
    TOL_COLORS = ['#0077BB', '#EE7733', '#009988', '#CC3311', '#33BBEE',
                  '#EE3377', '#BBBBBB', '#000000']
    FONT_LABEL = 22

    def apply_style(use_tex=False):
        pass

    def get_colors(n=None):
        if n is None:
            return list(TOL_COLORS)
        return [TOL_COLORS[i % len(TOL_COLORS)] for i in range(n)]

    def save_figure(fig, filename, dpi=300):
        fig.savefig(filename, dpi=dpi, bbox_inches='tight')
        plt.close(fig)

apply_style(use_tex=True)
plt.rcParams["text.latex.preamble"] = (
    r"\usepackage{bm}"
    r"\renewcommand{\seriesdefault}{b}"
    r"\boldmath"
)
plt.rcParams["legend.fontsize"] = FONT_LABEL * 0.9
plt.rcParams["lines.linewidth"] = 2.4
plt.rcParams["lines.markersize"] = 12
plt.rcParams["legend.handlelength"] = 3
plt.rcParams["legend.markerscale"] = 2.0

# ============================================================================
# Load results
# ============================================================================
flat_dir = "results_flat_punch"
frust_dir = "results_frustum"
output_dir = "results_comparison"
os.makedirs(output_dir, exist_ok=True)

with open(os.path.join(flat_dir, "simulation_parameters.json")) as f:
    fp_params = json.load(f)
with open(os.path.join(frust_dir, "simulation_parameters.json")) as f:
    fr_params = json.load(f)

fp_data = np.load(os.path.join(flat_dir, "interface_profile.npz"))
fr_data = np.load(os.path.join(frust_dir, "interface_profile.npz"))

fp_r = fp_data["r_profile"]
fp_szz = fp_data["sigma_zz_profile"]
fr_r = fr_data["r_profile"]
fr_szz = fr_data["sigma_zz_profile"]

R_punch_sim = fp_params["geometry"]["R_punch_mm"]

# Scale to actual punch radius
R_punch_actual = 0.010728  # mm (radius = 21.456 um diameter / 2)
alpha_scale = R_punch_actual / R_punch_sim
R_punch = R_punch_actual
fp_r *= alpha_scale
fr_r *= alpha_scale
# stresses unchanged (linear elasticity scale invariance)

fp_D = fp_params["fem_results"]["indentation_depth_interface_median_mm"] * alpha_scale
fr_D = fr_params["fem_results"]["indentation_depth_interface_median_mm"] * alpha_scale

E_steel = fp_params["materials"]["steel"]["E_MPa"]
nu_steel = fp_params["materials"]["steel"]["nu"]
mu_analytical = E_steel / (2.0 * (1.0 + nu_steel))

# ============================================================================
# Sneddon analytical stress (flat punch, eqs 6.1-6.3)
# ============================================================================
r_under = np.linspace(0, R_punch * 0.999, 600)

def flat_sneddon_stress(r, D, a, mu, eta):
    r_safe = np.minimum(np.asarray(r, dtype=float), a - 1e-10)
    return -(2.0 * mu * D) / (np.pi * (1.0 - eta)) / np.sqrt(a**2 - r_safe**2)

fp_sned_stress = flat_sneddon_stress(r_under, fp_D, R_punch, mu_analytical, nu_steel)
fr_sned_stress = flat_sneddon_stress(r_under, fr_D, R_punch, mu_analytical, nu_steel)

# ============================================================================
# Plot: log |sigma_zz|
# ============================================================================
c = get_colors(4)

fig, ax = plt.subplots(figsize=(10, 7))

N_DISPLAY = 300

def _subsample(r, *arrs, n=N_DISPLAY):
    if len(r) <= n:
        return (r, *arrs)
    order = np.argsort(r)
    pick = np.linspace(0, len(r) - 1, n).astype(int)
    return (r[order][pick], *(a[order][pick] for a in arrs))

mask_fp = fp_r < R_punch
fp_r_d, fp_szz_d = _subsample(fp_r[mask_fp], fp_szz[mask_fp])
ax.plot(fp_r_d, np.abs(fp_szz_d), '*',
        markersize=12, alpha=0.6, color=c[0], label='FP FEM')
ax.plot(r_under, np.abs(fp_sned_stress), '-', marker='^',
        markevery=60, markersize=12,
        linewidth=4, color=c[2], alpha=0.85, label='FP Sneddon')

mask_fr = fr_r < R_punch
fr_r_d, fr_szz_d = _subsample(fr_r[mask_fr], fr_szz[mask_fr])
ax.plot(fr_r_d, np.abs(fr_szz_d), 's',
        markersize=8, alpha=0.6, color=c[1], label='FEC FEM')
ax.plot(r_under, np.abs(fr_sned_stress), '--', marker='D',
        markevery=60, markersize=12,
        linewidth=4, color=c[3], alpha=0.85, label='FEC Sneddon (a=b)')

ax.axvline(R_punch, color='k', linestyle=':', alpha=0.5, label=f'a = {R_punch} mm')

ax.set_yscale('log')
ax.invert_yaxis()
def neg_sci_fmt(v, _):
    exp = int(np.floor(np.log10(v))) if v > 0 else 0
    coeff = v / 10**exp
    if coeff == 1.0:
        return f'$-10^{{{exp}}}$'
    return f'$-{coeff:.0f}\\times 10^{{{exp}}}$'
ax.yaxis.set_major_formatter(plt.FuncFormatter(neg_sci_fmt))
ax.set_xlabel('Radial distance r (mm)')
ax.set_ylabel(r'$\sigma_{zz}$ (MPa)')
ax.set_title(r'\textbf{Contact Stress Under Punch (log scale)}')
ax.legend(loc='lower left')
ax.grid(True, alpha=0.3, which='both')

out = os.path.join(output_dir, "comparison_contact_stress_log.pdf")
save_figure(fig, out, dpi=300)
print(f"Saved: {out}")

# ---- fig1 copy: same plot with 1.6x larger fonts ----
def _scale_size(val, factor=1.6):
    return val * factor if isinstance(val, (int, float)) else val

_size_keys = ["font.size", "axes.titlesize", "axes.labelsize",
              "xtick.labelsize", "ytick.labelsize", "legend.fontsize"]
_big_sizes = {k: _scale_size(plt.rcParams[k]) for k in _size_keys}

with plt.rc_context({**_big_sizes}):
    fig2, ax2 = plt.subplots(figsize=(10, 7))

    # Subsample FEM scatter to 30 evenly-spaced points for the manuscript figure
    fp_r_d30, fp_szz_d30 = _subsample(fp_r[mask_fp], fp_szz[mask_fp], n=30)
    fr_r_d30, fr_szz_d30 = _subsample(fr_r[mask_fr], fr_szz[mask_fr], n=30)

    ax2.plot(fp_r_d30, np.abs(fp_szz_d30), '*',
             markersize=12, alpha=0.6, color=c[0], label='FP FEM')
    ax2.plot(r_under, np.abs(fp_sned_stress), '-', marker='^',
             markevery=60, markersize=12,
             linewidth=4, color=c[2], alpha=0.85, label='FP Sneddon')
    ax2.plot(fr_r_d30, np.abs(fr_szz_d30), 's',
             markersize=8, alpha=0.6, color=c[1], label='FEC FEM')
    ax2.plot(r_under, np.abs(fr_sned_stress), '--', marker='D',
             markevery=60, markersize=12,
             linewidth=4, color=c[3], alpha=0.85, label='FEC Sneddon (a=b)')

    ax2.axvline(R_punch, color='k', linestyle=':', alpha=0.5,
                label=f'a = {R_punch} mm')
    ax2.set_yscale('log')
    ax2.invert_yaxis()
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(neg_sci_fmt))
    ax2.set_xlabel(r'Radial distance $\rho$ (mm)')
    ax2.set_ylabel(r'$\sigma_{zz}$ (MPa)')
    ax2.set_title(r'\textbf{Contact Stress Under Punch (log scale)}')
    ax2.legend(loc='lower left')
    ax2.grid(True, alpha=0.3, which='both')

    out2 = os.path.join(output_dir, "comparison_contact_stress_log_fig1.pdf")
    save_figure(fig2, out2, dpi=300)
    print(f"Saved: {out2}")
