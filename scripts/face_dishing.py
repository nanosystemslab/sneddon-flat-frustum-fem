"""Shape of the elastic diamond punch's face at 842.5 nm (the dish of Table S3).

Reads the coupled elastic-punch runs (diamond E = 1140 GPa, nu = 0.07, H = 2b) and plots
(a, b) the rise of the face above its center against radius, on steel and on 3 GPa, and
(c) the deformed FEC face and flank over the substrate surface on steel.

    python scripts/face_dishing.py [--out-dir figures_contact]
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = {"steel": "results_elastic_punch/band12_h4_g0.3_dia1140",
        "3 GPa": "results_elastic_punch/band12_h8_g0.3_E3GPa_dia1140"}
B = 10.728                      # um
TAN_A = np.tan(np.radians(30))
COL = {"fp": "#1f5fa8", "fec": "#c8551b"}
LAB = {"fp": "FP", "fec": "FEC"}


def load(run, punch):
    return np.load(os.path.join(HERE, run, f"profile_{punch}_D842.5nm.npz"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(HERE, "figures_contact"))
    args = ap.parse_args()
    plt.rcParams.update({"font.size": 11, "axes.linewidth": 1.0, "lines.linewidth": 2.0})
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))

    for k, (name, run) in enumerate(RUNS.items()):
        a = ax[k]
        for punch in ("fp", "fec"):
            z = load(run, punch)
            rho, rise = z["rho_ring_um"], 1e3 * z["rise_um"]
            face = rho <= B + 1e-9
            dish = rise - rise[0]
            a.plot(rho[face] / B, dish[face], "-o", ms=3, color=COL[punch],
                   label=f"{LAB[punch]}: dish {np.interp(B, rho, rise) - rise[0]:.2f} nm "
                         f"(center shortened {rise[0]:.1f} nm)")
        a.axvline(1.0, color="0.6", lw=1, ls=":")
        a.set_xlabel(r"$\rho / b$")
        a.set_ylabel("rise of the face above its center (nm)")
        a.set_title(f"({'ab'[k]}) diamond punch, $H = 2b$, on {name}")
        a.set_xlim(0, 1.02)
        a.set_ylim(bottom=0)
        a.legend(loc="upper left", fontsize=9, frameon=False)
        a.grid(alpha=0.25)

    # (c) the face and flank in place, steel, near the edge
    a = ax[2]
    run = RUNS["steel"]
    for punch in ("fp", "fec"):
        z = load(run, punch)
        D = 1e3 * float(z["D_um"])
        rho, rise = z["rho_ring_um"], 1e3 * z["rise_um"]
        flank = np.where(rho > B, (rho - B) / TAN_A * 1e3, 0.0) if punch == "fec" else 0.0
        a.plot(rho / B, -D + rise + flank, "-", color=COL[punch], label=f"{LAB[punch]} face (deformed)")
        r, w = z["r_um"], 1e3 * z["w_um"]
        o = np.argsort(r)
        a.plot(r[o] / B, -w[o], "--", color=COL[punch], lw=1.2, label=f"substrate under the {LAB[punch]}")
    a.axhline(-842.5, color="k", lw=1, ls=":", label="rigid face, $-842.5$ nm")
    a.set_xlim(0, 1.15)
    a.set_ylim(-860, -560)
    a.set_xlabel(r"$\rho / b$")
    a.set_ylabel("height relative to the original surface (nm)")
    a.set_title("(c) face in place on steel")
    a.legend(loc="upper left", fontsize=8.5, frameon=False)
    a.grid(alpha=0.25)

    fig.tight_layout()
    os.makedirs(args.out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out_dir, f"face_dishing.{ext}"), dpi=200)
    print("saved", os.path.join(args.out_dir, "face_dishing.pdf"))


if __name__ == "__main__":
    main()
