"""
make_webapp_data.py - precompute OpenMC results for the interactive web app.

Runs a grid of (enrichment, pitch) cases and saves, for each one, k-infinity
and a map of the thermal neutron flux. Also records a set of real neutron
histories for the "life of a neutron" animation. Everything goes into one
JSON file that the web page (webapp/index.html) reads. No server needed:
the page just looks the numbers up.

    python make_webapp_data.py --quick      # coarse grid, ~10 min
    python make_webapp_data.py              # full grid
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import openmc

from pincell_sweep import build_model, moderator_to_fuel_ratio, FUEL_R, CLAD_OR
from pincell_movie import run_flux_case


def record_tracks(enrichment, pitch, n, workdir):
    model = build_model(enrichment, pitch, particles=max(n, 200), batches=2, inactive=1)
    model.settings.max_tracks = n
    space = openmc.stats.CylindricalIndependent(
        r=openmc.stats.PowerLaw(0, FUEL_R, 1), phi=openmc.stats.Uniform(0, 2 * math.pi),
        z=openmc.stats.Discrete([0.0], [1.0]))
    src_cls = getattr(openmc, "IndependentSource", None) or openmc.Source
    model.settings.source = src_cls(space=space, energy=openmc.stats.Watt())
    workdir.mkdir(parents=True, exist_ok=True)
    model.run(cwd=workdir, output=False, tracks=True)
    tracks = openmc.Tracks(sorted(workdir.glob("tracks*.h5"))[0])
    out = []
    for tr in tracks:
        for pt in tr.particle_tracks:
            if not str(pt.particle).lower().endswith("neutron"):
                continue
            st = pt.states
            out.append({
                "x": np.round(st["r"]["x"], 4).tolist(),
                "y": np.round(st["r"]["y"], 4).tolist(),
                "E": [float(f"{e:.3g}") for e in np.clip(st["E"], 1e-3, 2e7)],
            })
        if len(out) >= n:
            break
    return out[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="webapp/data.json")
    ap.add_argument("--mesh", type=int, default=32)
    ap.add_argument("--particles", type=int, default=5000)
    ap.add_argument("--batches", type=int, default=50)
    ap.add_argument("--inactive", type=int, default=10)
    ap.add_argument("--ntracks", type=int, default=30)
    args = ap.parse_args()

    if args.quick:
        enrichments = [2.0, 3.0, 4.0, 5.0]
        pitches = [1.0, 1.1, 1.26, 1.4, 1.6, 1.8, 2.0]
        args.particles, args.batches = 3000, 40
    else:
        enrichments = [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
        pitches = [1.0, 1.1, 1.2, 1.26, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0]

    work = Path("runs_webapp")
    cases = []
    t0 = time.time()
    total = len(enrichments) * len(pitches)
    for e in enrichments:
        for p in pitches:
            i = len(cases) + 1
            print(f"[{i}/{total}] enrichment {e}%  pitch {p} cm ...", flush=True)
            k, s, th, _ = run_flux_case(e, p, args.mesh, args.particles,
                                        args.batches, args.inactive,
                                        work / f"e{e}_p{p}")
            th = th / th.mean()
            cases.append({"e": e, "p": p, "mfr": round(moderator_to_fuel_ratio(p), 4),
                          "k": round(k, 5), "s": round(s, 5),
                          "map": np.round(th, 3).ravel().tolist()})
            print(f"        k-inf = {k:.4f} +/- {s:.4f}   ({time.time() - t0:.0f} s)")

    print("Recording neutron tracks ...", flush=True)
    tracks = record_tracks(4.0, 1.26, args.ntracks, work / "tracks")

    data = {
        "meta": {
            "code": f"OpenMC {openmc.__version__}",
            "library": Path(openmc.config.get("cross_sections", "")).parent.name,
            "fuel_r": FUEL_R, "clad_or": CLAD_OR, "mesh": args.mesh,
            "enrichments": enrichments, "pitches": pitches,
            "particles": args.particles, "batches": args.batches,
            "tracks_case": {"e": 4.0, "p": 1.26},
        },
        "cases": cases,
        "tracks": tracks,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":")))
    print(f"Saved {out} ({out.stat().st_size / 1e3:.0f} kB) in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
