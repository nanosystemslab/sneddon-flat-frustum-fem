"""
The flat-punch criterion along xi = D tan(alpha) / b, from the frictionless handbook
solution (frustum_analytical.py), and where published tests sit on that axis.

  xi_map.pdf/png  load ratio at equal depth against the two approximations (a), area and
                  load excess over the flat punch (b), published tests on the same axis (c)
  xi_map.txt      the thresholds and the worked example quoted in the paper

The published ranges are not computed from data files. Each is derived from depths and
sizes printed in the paper named, with the reference as documented in PUBLISHED below.

Run from the repo root:
    python scripts/figures/plot_xi_map.py [--out-dir figures_contact] [--no-tex]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import frustum_analytical as an  # noqa: E402
from plot_contact_figures import apply_style, save_figure, get_colors, FONT_LABEL  # noqa: E402

B_UM = 10.728
ALPHA_DEG = 30.0
E_MPA, NU = 200_000.0, 0.28
STRAINS = (0.01, 0.05)
EXCESSES = (0.001, 0.002, 0.01, 0.05)
XI_LIM = (0.005, 130.0)
FONT_SMALL = round(0.8 * FONT_LABEL)
OPAQUE_LEGEND = dict(frameon=True, facecolor="white", edgecolor="none", framealpha=1.0)


def xi_of(depth, b, alpha_deg):
    return depth * np.tan(np.radians(alpha_deg)) / b


# Shore A durometer tip, nominal (Briscoe & Sebastian 1993, Fig. 1): face radius b, shank
# radius c, half-angle (mm, deg); the hardness scale is linear in the indenter's travel,
# 100 at first contact and 0 at TRAVEL (their Eq. 2), presser foot not included.
SHORE_A = dict(b=0.395, c=0.625, half_angle=17.5, travel=2.5)


def shore_a_depth(xi):
    """Depth (mm) of the Shore A tip at xi."""
    return xi * SHORE_A["b"] / np.tan(np.radians(SHORE_A["half_angle"]))


def shore_a_hardness(depth):
    """Shore A hardness reading at a depth of the tip (mm)."""
    return 100.0 * (SHORE_A["travel"] - depth) / SHORE_A["travel"]


# Published ranges of xi, derived here from what each paper prints (same units within a row).
#   Herbert 2008, 2009: 103 um punch, "truncated 60 deg diamond cone" (2009), reference of the
#     60 deg not stated; 3 um adopted past full contact, tested to 20 um past it (2008, Fig. 7).
#   Fernandez 2026: 0.5 mm blunt-end diameter, "inclination angle" 60 deg, 10-500 um. Fig. 1C draws
#     it from the surface (alpha = 30 deg); their Eq. 10 as printed fits it from the axis (60 deg).
#   Briscoe & Sebastian 1993: the Shore A tip (SHORE_A) from first contact (hardness 100) to
#     contact with its shank, a = c (hardness 30, h = 1.7576 mm in their Eq. 8).
#   Briscoe 1994: b = 0.33 mm at 35 deg included, b = 0.26 mm at 90 deg included, h = 1 mm.
#   Sirghi 2026: from near zero depth to 100 nm at theta 35 deg, b 28.4 nm, and 300 nm at
#     theta 20 deg, b 27.4 nm (Figs. 5, 7).
#   Kontomaris 2023: simulated h_max 100-2000 nm on h_tip 50 nm; Fig. 1c domain up to 100.
#     Here xi = h_max / h_tip, with h_tip = b / tan(theta) from their Fig. 1b.
PUBLISHED = {
    "herbert": {30.0: (xi_of(3.0, 51.5, 30.0), xi_of(20.0, 51.5, 30.0)),
                60.0: (xi_of(3.0, 51.5, 60.0), xi_of(20.0, 51.5, 60.0))},
    "fernandez": {30.0: (xi_of(10.0, 250.0, 30.0), xi_of(500.0, 250.0, 30.0)),
                  60.0: (xi_of(10.0, 250.0, 60.0), xi_of(500.0, 250.0, 60.0))},
    "durometer": float(an.xi_from_radius_ratio(SHORE_A["c"] / SHORE_A["b"])),
    "briscoe": (xi_of(1.0, 0.33, 17.5), xi_of(1.0, 0.26, 45.0)),
    "sirghi": max(xi_of(100.0, 28.4, 35.0), xi_of(300.0, 27.4, 20.0)),
    "kontomaris": {"simulated": (100.0 / 50.0, 2000.0 / 50.0), "domain": (2000.0 / 50.0, 100.0)},
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Flat-punch criterion along xi and published tests")
    parser.add_argument("--out-dir", default="figures_contact")
    parser.add_argument("--no-tex", action="store_true", help="render text without LaTeX")
    return parser.parse_args(argv)


def report():
    """Thresholds and worked example, as printed in the paper."""
    lines = ["xi at which the frustum exceeds the flat punch (any b, alpha; frictionless, linear solution)",
             "excess   xi(area)  xi(load)" + "".join(
                 f"   alpha at {100 * s:.0f} % strain: area, load" for s in STRAINS)]
    for excess in EXCESSES:
        xa, xl = an.xi_at_excess("area", excess), an.xi_at_excess("load", excess)
        row = f"{100 * excess:5.1f} %  {xa:8.4f}  {xl:8.4f}"
        for strain in STRAINS:
            row += (f"   {np.degrees(an.half_angle_at_xi(xa, strain)):29.1f},"
                    f" {np.degrees(an.half_angle_at_xi(xl, strain)):5.1f}")
        lines.append(row)
    lines += ["", f"Worked example: b = {B_UM} um, alpha = {ALPHA_DEG:.0f} deg",
              "D (nm)   mean strain (%)   xi        a - b (nm)   a/b        area (%)   load (%)"]
    alpha = np.radians(ALPHA_DEG)
    depths = [an.small_strain_depth(B_UM, STRAINS[0]), 0.700, 0.8425]
    for d in depths:
        s = an.solution_at_depth(d, B_UM, alpha, E_MPA, NU)
        lines.append(f"{1e3 * d:7.1f}  {100 * 2 * d / (np.pi * B_UM):15.3f}   {d * np.tan(alpha) / B_UM:7.5f}"
                     f"  {1e3 * (s['a'] - B_UM):10.3f}   {s['a_over_b']:.6f}  {100 * s['area_change']:8.4f}"
                     f"  {100 * s['F_ratio_minus_1']:9.5f}")
    lines += ["", "Shore A durometer (Briscoe & Sebastian 1993, nominal tip, no presser foot): hardness at"]
    for name, xi in (("1 % area", an.xi_at_excess("area", 0.01)), ("1 % load", an.xi_at_excess("load", 0.01)),
                     ("shank contact", PUBLISHED["durometer"])):
        lines.append(f"  {name:13s} xi {xi:.3f}, depth {shore_a_depth(xi):.4f} mm, H_A {shore_a_hardness(shore_a_depth(xi)):.1f}")
    lines += ["", "Published ranges of xi (derived, see PUBLISHED in this script)"]
    for name, value in PUBLISHED.items():
        lines.append(f"  {name}: {value}")
    text = "\n".join(lines) + "\n"
    print(text)
    return text


def threshold_lines(axes, xi_area, xi_load):
    for ax in axes:
        for xi in (xi_area, xi_load):
            ax.axvline(xi, color="0.45", ls=":", lw=3.15, zorder=0)


def plot_load(ax, c):
    x = 1.0 + np.logspace(-7, 3, 2000)
    xi = an.xi_from_radius_ratio(x)
    ax.plot(xi, an.load_ratio(x), color=c[0], lw=6.12, label="Exact (handbook)")
    grid = np.logspace(np.log10(XI_LIM[0]), np.log10(XI_LIM[1]), 400)
    ax.plot(grid, 1.0 + grid**2 / 6.0, color=c[1], lw=5.25, ls="--", label=r"Flat-punch expansion, $1 + \xi^2/6$")
    ax.plot(grid, (2.0 / np.pi) * (1.0 + grid / 2.0), color=c[2], lw=5.25, ls="-.",
            label=r"Polynomial law, $(2/\pi)(1 + \xi/2)$")
    ax.plot(grid, grid / np.pi, color=c[3], lw=4.38, ls=(0, (1, 1.5)), label=r"Complete cone, $\xi/\pi$")
    ax.set_yscale("log")
    ax.set_ylim(0.4, 60.0)
    ax.set_ylabel(r"$F_\mathrm{FEC}/F_\mathrm{FP}$")
    ax.set_yticks([0.5, 1, 2, 5, 10, 20, 50])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.legend(loc="upper left", fontsize=FONT_SMALL, **OPAQUE_LEGEND)


def plot_excess(ax, c, pct, xi_area, xi_load):
    x = 1.0 + np.logspace(-7, 2, 2000)
    xi = an.xi_from_radius_ratio(x)
    area, load = 100.0 * (x**2 - 1.0), 100.0 * (an.load_ratio(x) - 1.0)
    ax.plot(xi, area, color=c[0], lw=6.12, label="Contact area")
    ax.plot(xi, load, color=c[1], lw=6.12, ls="--", label="Load at equal depth")
    ax.axhline(1.0, color="0.45", ls=":", lw=3.15, zorder=0)
    ax.plot([xi_area, xi_load], [1.0, 1.0], ls="none", marker="o", ms=11, color="k", zorder=5)
    ax.annotate(rf"area $+1{pct}$ at $\xi={xi_area:.2f}$", xy=(xi_area, 1.0), xytext=(0.0062, 12.0),
                fontsize=FONT_SMALL, arrowprops=dict(arrowstyle="-", color="0.3", lw=2.1))
    ax.annotate(rf"load $+1{pct}$ at $\xi={xi_load:.2f}$", xy=(xi_load, 1.0), xytext=(0.5, 0.12),
                fontsize=FONT_SMALL, arrowprops=dict(arrowstyle="-", color="0.3", lw=2.1))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 1e3)
    ax.set_ylabel(rf"Excess over the FP (${pct}$)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.legend(loc="lower right", fontsize=FONT_SMALL, **OPAQUE_LEGEND)


def plot_published(ax, c, pct):
    """Horizontal bars: one row per source, solid for alpha = 30 deg, hatched for alpha = 60 deg."""
    h = 0.34
    solid = dict(color=c[0], edgecolor="none")
    hatched = dict(facecolor="white", edgecolor=c[0], hatch="////", linewidth=2.1)
    label = dict(fontsize=FONT_SMALL, va="center",
                 bbox=dict(facecolor="white", edgecolor="none", pad=1.5))

    def bar(y, lo, hi, **kw):
        ax.barh(y, hi - lo, left=lo, height=h, zorder=4, **kw)

    y = 6
    this_work = [xi_of(an.small_strain_depth(B_UM, s), B_UM, ALPHA_DEG) for s in STRAINS]
    ax.barh(y, this_work[1] - this_work[0], left=this_work[0], height=2 * h, color=c[1], edgecolor="none")
    ax.text(this_work[1] * 1.18, y, rf"$1$--$5{pct}$ strain, $\alpha=30^\circ$", **label)

    y = 5
    (lo, hi) = PUBLISHED["herbert"][30.0]
    bar(y + 0.19, lo, hi, **solid)
    ax.text(hi * 1.15, y + 0.19, r"if $\alpha=30^\circ$", **label)
    (lo, hi) = PUBLISHED["herbert"][60.0]
    bar(y - 0.19, lo, hi, **hatched)
    ax.text(hi * 1.15, y - 0.19, r"if $\alpha=60^\circ$", **label)

    y = 4
    (lo, hi) = PUBLISHED["fernandez"][30.0]
    bar(y + 0.19, lo, hi, **solid)
    ax.text(hi * 1.15, y + 0.19, r"if $\alpha=30^\circ$", **label)
    (lo, hi) = PUBLISHED["fernandez"][60.0]
    bar(y - 0.19, lo, hi, **hatched)
    ax.text(hi * 1.15, y - 0.19, r"if $\alpha=60^\circ$", **label)

    y = 3
    hi = PUBLISHED["durometer"]
    bar(y, XI_LIM[0], hi, **solid)
    ax.plot(XI_LIM[0] * 1.06, y, marker="<", ms=13, color=c[0], clip_on=False, zorder=5)
    ax.text(hi * 1.15, y, r"Shore A, to shank contact", **label)

    y = 2
    ax.plot(PUBLISHED["briscoe"], [y, y], ls="none", marker="D", ms=11, color=c[0])
    ax.text(PUBLISHED["briscoe"][1] * 1.3, y, r"at $1$ mm", **label)

    y = 1
    hi = PUBLISHED["sirghi"]
    bar(y, XI_LIM[0], hi, **solid)
    ax.plot(XI_LIM[0] * 1.06, y, marker="<", ms=13, color=c[0], clip_on=False, zorder=5)
    ax.text(hi * 1.15, y, "from near zero depth", **label)

    y = 0
    (lo, hi) = PUBLISHED["kontomaris"]["simulated"]
    bar(y, lo, hi, **solid)
    (lo2, hi2) = PUBLISHED["kontomaris"]["domain"]
    bar(y, lo2, hi2, facecolor="white", edgecolor=c[0], linewidth=2.1)
    ax.text(lo * 0.87, y, "solid: simulated; open: figure domain", ha="right", **label)

    ax.set_yticks([6, 5, 4, 3, 2, 1, 0])
    ax.set_yticklabels(["This work", "Herbert 2008, 2009", "Fernandez 2026", "Briscoe 1993",
                        "Briscoe 1994", "Sirghi 2026", "Kontomaris 2023"], fontsize=FONT_SMALL)
    ax.set_ylim(-0.6, 6.6)
    ax.set_xlabel(r"$\xi = D\tan\alpha/b$")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def main(argv=None):
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "xi_map.txt").write_text(report())

    apply_style(use_tex=not args.no_tex)

    plt.rcParams["lines.linewidth"] = 2.1  # 1.75x the style default; lines print at ~0.25-0.35 scale
    if not args.no_tex:
        plt.rcParams["text.latex.preamble"] = r"\usepackage{bm}\renewcommand{\seriesdefault}{b}\boldmath"
    pct = r"\%" if not args.no_tex else "%"
    c = get_colors(4)
    xi_area, xi_load = an.xi_at_excess("area", 0.01), an.xi_at_excess("load", 0.01)

    fig, (ax_load, ax_excess, ax_tests) = plt.subplots(
        3, 1, figsize=(13, 15.8), sharex=True, gridspec_kw={"height_ratios": [3, 3, 3.6], "hspace": 0.16})
    plot_load(ax_load, c)
    plot_excess(ax_excess, c, pct, xi_area, xi_load)
    plot_published(ax_tests, c, pct)
    threshold_lines((ax_load, ax_excess, ax_tests), xi_area, xi_load)
    ax_tests.set_xlim(*XI_LIM)
    for ax, letter in zip((ax_load, ax_excess, ax_tests), "abc"):
        ax.text(0.0, 1.02, rf"({letter})", transform=ax.transAxes, va="bottom", fontsize=FONT_LABEL)
    fig.align_ylabels((ax_load, ax_excess))
    save_figure(fig, str(out_dir / "xi_map"), formats=["pdf", "png"])


if __name__ == "__main__":
    main()
