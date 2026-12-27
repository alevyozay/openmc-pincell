"""
assembly_17x17.py - a 17x17 PWR fuel assembly with OpenMC.

Extends the single pin cell in pincell_sweep.py (same fuel, clad and water, same
pin dimensions) to a full assembly: 264 fuel rods, 24 guide tubes and 1 central
instrument tube, all tubes filled with water. The sides are reflective, so the
model is an infinite array of identical assemblies, and it is 2D (no axial
leakage). Grid spacers and the thin water gap between assemblies are left out.

Usage (inside the conda env "openmc"):
    python assembly_17x17.py --quick            # fast, noisier test run
    python assembly_17x17.py                    # full run
    python assembly_17x17.py --enrichment 3.1 --pitch 1.3
    python assembly_17x17.py --fuel-temp 294 --clad-temp 294 --water-temp 294
                                                # same data temperature as the pin sweep

Results (in results_assembly/): assembly_geometry.png, assembly_maps.png,
pin_powers.csv and summary.json.
"""

import argparse
import csv
import json
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openmc
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, Patch

from pincell_sweep import CLAD_IR, CLAD_OR, FUEL_R

N = 17
GT_IR, GT_OR = 0.5610, 0.6020       # guide / instrument tube radii, cm
INSTRUMENT = (8, 8)                 # (row, col), counted from 0
# Standard Westinghouse 17x17 guide-tube positions (row, col)
GUIDE_TUBES = [(2, 5), (2, 8), (2, 11), (3, 3), (3, 13),
               (5, 2), (5, 5), (5, 8), (5, 11), (5, 14),
               (8, 2), (8, 5), (8, 11), (8, 14),
               (11, 2), (11, 5), (11, 8), (11, 11), (11, 14),
               (13, 3), (13, 13), (14, 5), (14, 8), (14, 11)]
TUBES = GUIDE_TUBES + [INSTRUMENT]
THERMAL_CUTOFF = 0.625              # eV
SUB = 10                            # flux mesh bins per pin, each direction


def is_fuel():
    """17x17 boolean map, True where there is a fuel rod."""
    m = np.ones((N, N), dtype=bool)
    for rc in TUBES:
        m[rc] = False
    return m


def build_assembly(args):
    """Return (model, material colours) for the assembly."""
    fuel = openmc.Material(name="UO2 fuel")
    fuel.add_element("U", 1.0, enrichment=args.enrichment)
    fuel.add_element("O", 2.0)
    fuel.set_density("g/cm3", 10.4)
    fuel.temperature = args.fuel_temp

    clad = openmc.Material(name="Zirconium cladding / tubes")
    clad.add_element("Zr", 1.0)
    clad.set_density("g/cm3", 6.55)
    clad.temperature = args.clad_temp

    water = openmc.Material(name="Water")
    water.add_element("H", 2.0)
    water.add_element("O", 1.0)
    water.set_density("g/cm3", 0.74)
    water.add_s_alpha_beta("c_H_in_H2O")
    water.temperature = args.water_temp

    fuel_or, clad_ir, clad_or, gt_ir, gt_or = (
        openmc.ZCylinder(r=r) for r in (FUEL_R, CLAD_IR, CLAD_OR, GT_IR, GT_OR))

    pin = openmc.Universe(name="fuel pin", cells=[
        openmc.Cell(name="fuel", fill=fuel, region=-fuel_or),
        openmc.Cell(name="gap", region=+fuel_or & -clad_ir),
        openmc.Cell(name="clad", fill=clad, region=+clad_ir & -clad_or),
        openmc.Cell(name="moderator", fill=water, region=+clad_or)])
    tube = openmc.Universe(name="guide tube", cells=[
        openmc.Cell(name="tube water", fill=water, region=-gt_ir),
        openmc.Cell(name="tube wall", fill=clad, region=+gt_ir & -gt_or),
        openmc.Cell(name="tube moderator", fill=water, region=+gt_or)])

    width = N * args.pitch
    lattice = openmc.RectLattice(name="17x17 assembly")
    lattice.lower_left = (-width / 2, -width / 2)
    lattice.pitch = (args.pitch, args.pitch)
    lattice.universes = np.where(is_fuel(), pin, tube)

    box = openmc.model.RectangularPrism(width, width, boundary_type="reflective")
    geometry = openmc.Geometry([openmc.Cell(name="assembly", fill=lattice, region=-box)])

    settings = openmc.Settings()
    settings.run_mode = "eigenvalue"
    settings.particles = args.particles
    settings.batches = args.batches
    settings.inactive = args.inactive
    settings.seed = args.seed
    settings.temperature = {"method": "interpolation"}
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Box((-width / 2, -width / 2, -1), (width / 2, width / 2, 1)),
        constraints={"fissionable": True})

    def mesh(n):
        m = openmc.RegularMesh()
        m.dimension = [n, n]
        m.lower_left = [-width / 2] * 2
        m.upper_right = [width / 2] * 2
        return openmc.MeshFilter(m)

    power = openmc.Tally(name="power")
    power.filters = [mesh(N)]               # one bin per lattice position
    power.scores = ["kappa-fission"]
    flux = openmc.Tally(name="flux")
    flux.filters = [mesh(N * SUB), openmc.EnergyFilter([0.0, THERMAL_CUTOFF])]
    flux.scores = ["flux"]

    model = openmc.Model(geometry, openmc.Materials([fuel, clad, water]), settings,
                         openmc.Tallies([power, flux]))
    return model, {fuel: "#ff8a3d", clad: "#8b95a1", water: "#9fd3f5"}


def run(model, workdir):
    sp_path = model.run(cwd=workdir, output=False)
    with openmc.StatePoint(sp_path) as sp:
        k = sp.keff
        # x varies fastest and y goes up; flip so that row 0 is the top row
        t = sp.get_tally(name="power")
        p = t.mean.reshape(N, N)[::-1]
        s = t.std_dev.reshape(N, N)[::-1]
        th = sp.get_tally(name="flux").mean.reshape(N * SUB, N * SUB)[::-1]
    avg = p[is_fuel()].mean()
    return k, p / avg, s / avg, th / th.mean()


def plot_geometry(model, colours, args, path):
    """Draw the geometry as OpenMC itself sees it, not a separate sketch."""
    width = N * args.pitch
    fig, ax = plt.subplots(figsize=(8.6, 9))
    model.plot(origin=(0, 0, 0), width=(width, width), pixels=(1700, 1700),
               basis="xy", color_by="material", axes=ax,
               colors={m: tuple(round(255 * v) for v in to_rgb(c))
                       for m, c in colours.items()})
    for r, c in TUBES:
        ax.text((c - 8) * args.pitch, (8 - r) * args.pitch,
                "IT" if (r, c) == INSTRUMENT else "GT",
                ha="center", va="center", fontsize=8, color="#12344d")
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("y (cm)")
    ax.set_title(f"17x17 PWR assembly: {is_fuel().sum()} fuel rods, "
                 f"{len(GUIDE_TUBES)} guide tubes (GT), 1 instrument tube (IT)")
    ax.legend(handles=[Patch(color=c, label=m.name) for m, c in colours.items()],
              loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3, frameon=False)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_maps(k, p, th, args, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 7.6), layout="constrained")

    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad("#d5dde5")
    shown = np.where(is_fuel(), p, np.nan)
    im = a1.imshow(shown, cmap=cmap)
    mid = (np.nanmin(shown) + np.nanmax(shown)) / 2
    for r in range(N):
        for c in range(N):
            if is_fuel()[r, c]:
                a1.text(c, r, f"{p[r, c]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if p[r, c] > mid else "black")
            else:
                a1.text(c, r, "IT" if (r, c) == INSTRUMENT else "GT",
                        ha="center", va="center", fontsize=7, color="#44566a")
    a1.set_title("Power of each rod (average rod = 1)")
    fig.colorbar(im, ax=a1, label="relative rod power", shrink=0.85)

    half = N * args.pitch / 2
    im = a2.imshow(th, cmap="inferno", extent=(-half, half, -half, half))
    for r in range(N):
        for c in range(N):
            a2.add_patch(Circle(((c - 8) * args.pitch, (8 - r) * args.pitch),
                                CLAD_OR if is_fuel()[r, c] else GT_OR,
                                fill=False, lw=0.5, ec="white", alpha=0.6))
    a2.set_title(f"Thermal neutron flux (below {THERMAL_CUTOFF} eV, average = 1)")
    a2.set_xlabel("x (cm)")
    a2.set_ylabel("y (cm)")
    fig.colorbar(im, ax=a2, label="relative thermal flux", shrink=0.85)

    a1.set_xticks(range(N), range(1, N + 1))
    a1.set_yticks(range(N), range(1, N + 1))
    a1.set_xlabel("column")
    a1.set_ylabel("row")
    fig.suptitle(f"17x17 assembly, {args.enrichment:g}% U-235, pitch {args.pitch:g} cm   |   "
                 f"k-infinity = {k.nominal_value:.4f} ± {k.std_dev:.4f} (1 sigma)", fontsize=14)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--enrichment", type=float, default=4.0, help="wt%% U-235")
    ap.add_argument("--pitch", type=float, default=1.26, help="rod spacing, cm")
    ap.add_argument("--fuel-temp", type=float, default=900.0, help="K")
    ap.add_argument("--clad-temp", type=float, default=600.0, help="K")
    ap.add_argument("--water-temp", type=float, default=565.0, help="K")
    ap.add_argument("--particles", type=int, default=20000)
    ap.add_argument("--batches", type=int, default=150)
    ap.add_argument("--inactive", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--quick", action="store_true", help="fast, noisier test run")
    ap.add_argument("--out", default="results_assembly")
    args = ap.parse_args()
    if args.quick:
        args.particles, args.batches, args.inactive = 4000, 50, 15
    if args.pitch <= 2 * GT_OR:
        raise SystemExit(f"Pitch must be larger than the guide tube diameter ({2 * GT_OR} cm).")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model, colours = build_assembly(args)

    print("Plotting the geometry ...", flush=True)
    plot_geometry(model, colours, args, out / "assembly_geometry.png")

    print(f"Running OpenMC ({args.particles} neutrons x {args.batches} batches) ...", flush=True)
    with tempfile.TemporaryDirectory() as tmp:      # large raw files are not kept
        k, p, s, th = run(model, tmp)

    fuel = is_fuel()
    r, c = np.unravel_index(np.where(fuel, p, 0).argmax(), p.shape)
    with open(out / "pin_powers.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "col", "type", "relative_power", "std_dev"])
        for i in range(N):
            for j in range(N):
                kind = "fuel" if fuel[i, j] else (
                    "instrument_tube" if (i, j) == INSTRUMENT else "guide_tube")
                w.writerow([i + 1, j + 1, kind, f"{p[i, j]:.5f}", f"{s[i, j]:.5f}"])
    summary = {**vars(args), "openmc": openmc.__version__,
               "k_inf": k.nominal_value, "k_std": k.std_dev,
               "fuel_rods": int(fuel.sum()), "guide_tubes": len(GUIDE_TUBES),
               "peak_rod_power": p[r, c], "peak_rod_std": s[r, c],
               "peak_rod_row_col": [int(r) + 1, int(c) + 1],
               "min_rod_power": p[fuel].min()}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    plot_maps(k, p, th, args, out / "assembly_maps.png")

    print(f"k-infinity = {k.nominal_value:.5f} +/- {k.std_dev:.5f}")
    print(f"hottest rod: {p[r, c]:.3f} x average, at row {r + 1}, column {c + 1}")
    print(f"Saved plots and tables in {out}/")


if __name__ == "__main__":
    main()
