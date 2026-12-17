"""
pincell_sweep.py - PWR pin-cell parameter study with OpenMC.

Builds a single UO2 fuel pin in water (reflective sides = infinite lattice),
runs OpenMC for every combination of fuel enrichment and pin pitch, and
plots how k-infinity changes. The pitch sweep shows the classic
under-moderated / over-moderated curve that real LWR designs sit on.

Usage:
    python pincell_sweep.py                       # default sweep
    python pincell_sweep.py --quick               # fast, noisy test run
    python pincell_sweep.py --enrichments 3,4.5 --pitches 1.1,1.26,1.5
"""

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import openmc

# Typical PWR (17x17) pin dimensions, cm
FUEL_R = 0.4096
CLAD_IR = 0.4180
CLAD_OR = 0.4750


def build_model(enrichment, pitch, particles, batches, inactive):
    """Return an openmc.Model for one pin cell."""
    fuel = openmc.Material(name=f"UO2 {enrichment}%")
    fuel.add_element("U", 1.0, enrichment=enrichment)
    fuel.add_element("O", 2.0)
    fuel.set_density("g/cm3", 10.4)

    clad = openmc.Material(name="Zircaloy")
    clad.add_element("Zr", 1.0)
    clad.set_density("g/cm3", 6.55)

    water = openmc.Material(name="Light water")
    water.add_element("H", 2.0)
    water.add_element("O", 1.0)
    water.set_density("g/cm3", 0.74)          # hot, ~300 C
    water.add_s_alpha_beta("c_H_in_H2O")      # thermal scattering in water

    materials = openmc.Materials([fuel, clad, water])

    fuel_or = openmc.ZCylinder(r=FUEL_R)
    clad_ir = openmc.ZCylinder(r=CLAD_IR)
    clad_or = openmc.ZCylinder(r=CLAD_OR)
    box = openmc.model.RectangularPrism(pitch, pitch, boundary_type="reflective")

    cells = [
        openmc.Cell(name="fuel", fill=fuel, region=-fuel_or),
        openmc.Cell(name="gap", region=+fuel_or & -clad_ir),
        openmc.Cell(name="clad", fill=clad, region=+clad_ir & -clad_or),
        openmc.Cell(name="moderator", fill=water, region=+clad_or & -box),
    ]
    geometry = openmc.Geometry(cells)

    settings = openmc.Settings()
    settings.run_mode = "eigenvalue"
    settings.particles = particles
    settings.batches = batches
    settings.inactive = inactive
    source_cls = getattr(openmc, "IndependentSource", None) or openmc.Source
    settings.source = source_cls(space=openmc.stats.Point())

    return openmc.Model(geometry=geometry, materials=materials, settings=settings)


def moderator_to_fuel_ratio(pitch):
    return (pitch**2 - math.pi * CLAD_OR**2) / (math.pi * FUEL_R**2)


def run_case(enrichment, pitch, args, workdir):
    case_dir = workdir / f"e{enrichment}_p{pitch}"
    case_dir.mkdir(parents=True, exist_ok=True)
    model = build_model(enrichment, pitch, args.particles, args.batches, args.inactive)
    sp_path = model.run(cwd=case_dir, output=False)
    with openmc.StatePoint(sp_path) as sp:
        k = sp.keff
    return k.nominal_value, k.std_dev


def plot(results, out_png):
    enrichments = sorted({r["enrichment"] for r in results})
    pitches = sorted({r["pitch"] for r in results})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    for e in enrichments:
        rows = sorted((r for r in results if r["enrichment"] == e), key=lambda r: r["pitch"])
        ax1.errorbar([r["mod_fuel_ratio"] for r in rows], [r["k"] for r in rows],
                     yerr=[2 * r["k_std"] for r in rows], marker="o", capsize=3,
                     label=f"{e} wt% U-235")
    ax1.set_xlabel("Moderator-to-fuel volume ratio")
    ax1.set_ylabel("k-infinity")
    ax1.set_title("Moderation: under- vs over-moderated")
    ax1.axhline(1.0, color="grey", lw=0.8, ls="--")
    ax1.legend()

    for p in pitches:
        rows = sorted((r for r in results if r["pitch"] == p), key=lambda r: r["enrichment"])
        ax2.errorbar([r["enrichment"] for r in rows], [r["k"] for r in rows],
                     yerr=[2 * r["k_std"] for r in rows], marker="s", capsize=3,
                     label=f"pitch {p} cm")
    ax2.set_xlabel("Enrichment (wt% U-235)")
    ax2.set_ylabel("k-infinity")
    ax2.set_title("Effect of enrichment")
    ax2.axhline(1.0, color="grey", lw=0.8, ls="--")
    ax2.legend()

    fig.suptitle("PWR pin cell, OpenMC (error bars = 2 sigma)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--enrichments", default="2,3,4,5",
                    help="comma-separated wt%% U-235 (default 2,3,4,5)")
    ap.add_argument("--pitches", default="1.0,1.1,1.26,1.4,1.6,1.8",
                    help="comma-separated pin pitch in cm (1.26 = standard PWR)")
    ap.add_argument("--particles", type=int, default=10000)
    ap.add_argument("--batches", type=int, default=100)
    ap.add_argument("--inactive", type=int, default=20)
    ap.add_argument("--quick", action="store_true",
                    help="small, fast run for testing (noisier results)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    if args.quick:
        args.particles, args.batches, args.inactive = 2000, 40, 10

    enrichments = [float(x) for x in args.enrichments.split(",")]
    pitches = [float(x) for x in args.pitches.split(",")]
    for p in pitches:
        if p <= 2 * CLAD_OR:
            raise SystemExit(f"Pitch {p} cm is smaller than the pin diameter ({2*CLAD_OR} cm).")

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    results = []
    total = len(enrichments) * len(pitches)
    for i, e in enumerate(enrichments):
        for j, p in enumerate(pitches):
            n = i * len(pitches) + j + 1
            print(f"[{n}/{total}] enrichment {e}%  pitch {p} cm ...", flush=True)
            k, s = run_case(e, p, args, out / "runs")
            results.append({"enrichment": e, "pitch": p,
                            "mod_fuel_ratio": round(moderator_to_fuel_ratio(p), 3),
                            "k": k, "k_std": s})
            print(f"        k-inf = {k:.5f} +/- {s:.5f}")

    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=results[0].keys())
        w.writeheader()
        w.writerows(results)
    plot(results, out / "k_inf_sweep.png")
    print(f"\nSaved {out/'results.csv'} and {out/'k_inf_sweep.png'}")


if __name__ == "__main__":
    main()
