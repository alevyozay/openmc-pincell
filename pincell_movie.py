"""
pincell_movie.py - turn the OpenMC pin-cell model into two short videos.

1. moderation.mp4
   A 3x3 patch of the PWR lattice. The rods move apart frame by frame while the
   thermal-neutron flux (the slow neutrons that cause most U-235 fission) is
   drawn as a heat map. Next to it, the k-infinity curve draws itself and shows
   the under-moderated / over-moderated turnover.

2. neutron_tracks.mp4
   Real neutron histories from OpenMC. Each neutron is born in the fuel at
   ~MeV energy, bounces around and slows down in the water (colour = energy),
   until it is absorbed. A side panel shows its energy dropping collision by
   collision, from fast (MeV) to thermal (~0.025 eV).

Usage (inside the conda env "openmc"):
    python pincell_movie.py --quick        # fast test, a few minutes
    python pincell_movie.py                # smoother, longer run
    python pincell_movie.py --only tracks  # just the neutron-track video
Needs ffmpeg for .mp4 (conda install -c conda-forge ffmpeg); otherwise it
saves .gif files instead.
"""

import argparse
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation, colors
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Rectangle
import openmc

from pincell_sweep import build_model, moderator_to_fuel_ratio, FUEL_R, CLAD_OR

THERMAL_CUTOFF = 0.625      # eV, standard thermal / epithermal boundary
BG = "#0b0f1a"
FG = "#e8ecf4"
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": FG, "axes.labelcolor": FG, "axes.edgecolor": "#5a6378",
    "xtick.color": FG, "ytick.color": FG, "font.size": 11,
})


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def video_writer(path, fps):
    """MP4 via ffmpeg if available, else GIF."""
    if animation.FFMpegWriter.isAvailable():
        return path.with_suffix(".mp4"), animation.FFMpegWriter(
            fps=fps, bitrate=6000, codec="h264",
            extra_args=["-pix_fmt", "yuv420p", "-preset", "veryfast"])
    print("  (ffmpeg not found - saving a GIF instead)")
    return path.with_suffix(".gif"), animation.PillowWriter(fps=fps)


def draw_pin(ax, x0, y0, alpha=1.0, lw=1.0):
    ax.add_patch(Circle((x0, y0), CLAD_OR, fill=False, ec="#c9d1e0", lw=lw, alpha=alpha))
    ax.add_patch(Circle((x0, y0), FUEL_R, fill=False, ec="#7fdbff", lw=lw * 0.8,
                        ls=(0, (2, 2)), alpha=alpha))


# --------------------------------------------------------------------------
# 1. flux maps across pitch
# --------------------------------------------------------------------------
def run_flux_case(enrichment, pitch, n_mesh, particles, batches, inactive, workdir):
    model = build_model(enrichment, pitch, particles, batches, inactive)
    mesh = openmc.RegularMesh()
    mesh.dimension = [n_mesh, n_mesh]
    mesh.lower_left = [-pitch / 2, -pitch / 2]
    mesh.upper_right = [pitch / 2, pitch / 2]
    tally = openmc.Tally(name="flux")
    tally.filters = [openmc.MeshFilter(mesh),
                     openmc.EnergyFilter([0.0, THERMAL_CUTOFF, 20.0e6])]
    tally.scores = ["flux"]
    model.tallies = openmc.Tallies([tally])

    workdir.mkdir(parents=True, exist_ok=True)
    sp_path = model.run(cwd=workdir, output=False)
    with openmc.StatePoint(sp_path) as sp:
        k = sp.keff
        t = sp.get_tally(name="flux")
        # mean has shape (n_mesh*n_mesh*2, 1, 1); mesh index outer, energy inner.
        # x varies fastest in OpenMC mesh indexing -> reshape to (y, x).
        data = t.mean.reshape(n_mesh * n_mesh, 2)
        bin_area = (pitch / n_mesh) ** 2
        thermal = data[:, 0].reshape(n_mesh, n_mesh) / bin_area
        fast = data[:, 1].reshape(n_mesh, n_mesh) / bin_area
    return k.nominal_value, k.std_dev, thermal, fast


def make_moderation_movie(args, out):
    pitches = np.round(np.linspace(args.pmin, args.pmax, args.npitch), 3)
    cases = []
    for i, p in enumerate(pitches, 1):
        print(f"[flux {i}/{len(pitches)}] pitch {p} cm ...", flush=True)
        k, s, th, fa = run_flux_case(args.enrichment, p, args.mesh, args.particles,
                                     args.batches, args.inactive,
                                     out / "runs" / f"flux_p{p}")
        print(f"        k-inf = {k:.4f} +/- {s:.4f}")
        cases.append(dict(pitch=p, k=k, s=s, thermal=th, fast=fa,
                          mfr=moderator_to_fuel_ratio(p)))

    # Flux per source neutron is not comparable between cells of different
    # size, so normalise each map to its own fission-source density: divide by
    # the mean flux in the cell. Then the colour shows the *shape* - where the
    # slow neutrons live - on one fixed scale for all frames.
    for c in cases:
        c["th_n"] = c["thermal"] / c["thermal"].mean()
    vmax = max(np.percentile(c["th_n"], 99.5) for c in cases)
    vmin = min(np.percentile(c["th_n"], 0.5) for c in cases)
    norm = colors.Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap("inferno")

    fps = 30
    hold = int(fps * args.seconds_per_pitch)
    frames = [(i, f / hold) for i in range(len(cases)) for f in range(hold)]
    frames += [(len(cases) - 1, 1.0)] * fps * 2          # pause on the last frame

    fig = plt.figure(figsize=(13.5, 6.6), dpi=args.dpi)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], wspace=0.34,
                          left=0.04, right=0.96, top=0.86, bottom=0.12)
    axm = fig.add_subplot(gs[0])
    axk = fig.add_subplot(gs[1])
    fig.suptitle(f"PWR fuel lattice, {args.enrichment:g}% U-235  |  "
                 "how rod spacing controls the chain reaction",
                 fontsize=15, fontweight="bold", y=0.965)

    lim = 1.5 * pitches[-1]
    k_all = np.array([c["k"] for c in cases])
    mfr_all = np.array([c["mfr"] for c in cases])
    i_peak = int(np.argmax(k_all))
    real_pitch = 1.26

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=axm, fraction=0.045, pad=0.02)
    cb.set_label("thermal neutron flux (relative)")

    def draw(frame):
        i, frac = frame
        c = cases[i]
        p = c["pitch"]

        # ---- lattice heat map --------------------------------------------
        axm.clear()
        axm.set_xlim(-lim, lim); axm.set_ylim(-lim, lim)
        axm.set_aspect("equal"); axm.set_xticks([]); axm.set_yticks([])
        for gx in (-1, 0, 1):
            for gy in (-1, 0, 1):
                ext = [gx * p - p / 2, gx * p + p / 2, gy * p - p / 2, gy * p + p / 2]
                axm.imshow(c["th_n"], extent=ext, origin="lower", cmap=cmap,
                           norm=norm, interpolation="bilinear")
                draw_pin(axm, gx * p, gy * p)
        axm.add_patch(Rectangle((-p / 2, -p / 2), p, p, fill=False,
                                ec="#7fdbff", lw=1.2, ls="--"))
        axm.set_title(f"rod pitch {p:.2f} cm   |   water : fuel = {c['mfr']:.2f}",
                      fontsize=12)
        axm.text(0.0, -0.035, "dotted blue ring = fuel edge   white ring = cladding   "
                 "dashed box = one simulated cell\nbright = many slow neutrons (water)   "
                 "dark = fuel soaking them up", transform=axm.transAxes,
                 fontsize=8.5, color="#aab3c5", va="top")

        # ---- k curve -------------------------------------------------------
        axk.clear()
        axk.set_xlim(mfr_all[0] - 0.2, mfr_all[-1] + 0.2)
        pad = 0.04 * (k_all.max() - k_all.min())
        axk.set_ylim(k_all.min() - 3 * pad, k_all.max() + 3 * pad)
        axk.set_xlabel("water-to-fuel volume ratio  (more water  →)")
        axk.set_ylabel("k-infinity  (neutron multiplication)")
        axk.grid(alpha=0.15)

        x_peak = mfr_all[i_peak]
        axk.axvspan(axk.get_xlim()[0], x_peak, color="#2e86de", alpha=0.10)
        axk.axvspan(x_peak, axk.get_xlim()[1], color="#e84118", alpha=0.10)
        ytxt = axk.get_ylim()[0] + pad
        axk.text((axk.get_xlim()[0] + x_peak) / 2, ytxt, "UNDER-moderated\nlose water → k drops (safe)",
                 ha="center", va="bottom", fontsize=9, color="#74b9ff")
        axk.text((x_peak + axk.get_xlim()[1]) / 2, ytxt, "OVER-moderated\nlose water → k rises",
                 ha="center", va="bottom", fontsize=9, color="#ff7675")
        x_real = moderator_to_fuel_ratio(real_pitch)
        axk.axvline(x_real, color="#55efc4", lw=1, ls=":")
        axk.text(x_real, axk.get_ylim()[1] - pad, " real PWR\n (1.26 cm)", color="#55efc4",
                 fontsize=9, va="top")

        # curve grows towards the current point
        xs, ys = list(mfr_all[:i + 1]), list(k_all[:i + 1])
        if i + 1 < len(cases) and frac > 0:
            xs.append(mfr_all[i] + frac * (mfr_all[i + 1] - mfr_all[i]))
            ys.append(k_all[i] + frac * (k_all[i + 1] - k_all[i]))
        axk.plot(xs, ys, color="#ffd166", lw=2.5)
        axk.errorbar(mfr_all[:i + 1], k_all[:i + 1],
                     yerr=[2 * cc["s"] for cc in cases[:i + 1]],
                     fmt="o", color="#ffd166", ms=5, capsize=2)
        axk.plot([c["mfr"]], [c["k"]], "o", ms=16, mfc="none", mec="white", mew=2)
        axk.set_title(f"k-infinity = {c['k']:.4f} ± {2 * c['s']:.4f}", fontsize=12)
        return []

    path, writer = video_writer(out / "moderation", fps)
    anim = animation.FuncAnimation(fig, draw, frames=frames, blit=False)
    print(f"Rendering {path} ({len(frames)} frames) ...", flush=True)
    anim.save(path, writer=writer)
    draw(frames[int(len(frames) * 0.55)])
    fig.savefig(out / "moderation_still.png")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------
# 2. neutron tracks
# --------------------------------------------------------------------------
def make_tracks_movie(args, out):
    pitch = 1.26
    print(f"[tracks] simulating {args.ntracks} neutron histories ...", flush=True)
    model = build_model(args.enrichment, pitch, particles=max(args.ntracks, 200),
                        batches=2, inactive=1)
    model.settings.max_tracks = args.ntracks
    # Start neutrons where real ones are born: uniformly in the fuel.
    src_space = openmc.stats.CylindricalIndependent(
        r=openmc.stats.PowerLaw(0, FUEL_R, 1), phi=openmc.stats.Uniform(0, 2 * math.pi),
        z=openmc.stats.Discrete([0.0], [1.0]))
    src_cls = getattr(openmc, "IndependentSource", None) or openmc.Source
    model.settings.source = src_cls(space=src_space, energy=openmc.stats.Watt())
    workdir = out / "runs" / "tracks"
    workdir.mkdir(parents=True, exist_ok=True)
    model.run(cwd=workdir, output=False, tracks=True)

    track_files = sorted(workdir.glob("tracks*.h5"))
    tracks = openmc.Tracks(track_files[0])
    neutrons = []
    for tr in tracks:
        for pt in tr.particle_tracks:
            if str(pt.particle).lower().endswith("neutron"):
                st = pt.states
                xy = np.column_stack([st["r"]["x"], st["r"]["y"]])
                E = np.clip(st["E"], 1e-3, 2e7)
                # States include surface crossings (energy unchanged). A real
                # collision is where the energy changes; the last state is
                # where the neutron is absorbed.
                coll = list(np.nonzero(np.diff(E) != 0)[0] + 1)
                if not coll or coll[-1] != len(E) - 1:
                    coll.append(len(E) - 1)
                neutrons.append((xy, E, np.array(coll)))
        if len(neutrons) >= args.ntracks:
            break
    neutrons = neutrons[:args.ntracks]
    nmax = max(len(c) for _, _, c in neutrons)
    print(f"        {len(neutrons)} neutrons, up to {nmax} collisions each")

    norm = colors.LogNorm(vmin=1e-2, vmax=1e7)
    cmap = plt.get_cmap("turbo")
    fps = 30
    steps = min(nmax, args.max_steps)
    frames_per_step = max(1, int(round(args.track_seconds * fps / steps)))
    frames = [s for s in range(1, steps + 1) for _ in range(frames_per_step)]
    frames += [steps] * fps * 2

    fig = plt.figure(figsize=(13.5, 6.6), dpi=args.dpi)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], wspace=0.32,
                          left=0.04, right=0.96, top=0.86, bottom=0.12)
    axp = fig.add_subplot(gs[0])
    axe = fig.add_subplot(gs[1])
    fig.suptitle("Life of a neutron in a PWR fuel cell  |  born fast in the fuel, "
                 "slowed down by water", fontsize=15, fontweight="bold", y=0.965)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=axp, fraction=0.045, pad=0.02)
    cb.set_label("neutron energy (eV)")

    def draw(step):
        axp.clear()
        h = pitch / 2
        axp.set_xlim(-h, h); axp.set_ylim(-h, h)
        axp.set_aspect("equal"); axp.set_xticks([]); axp.set_yticks([])
        axp.add_patch(Rectangle((-h, -h), pitch, pitch, color="#0d2b45"))
        axp.add_patch(Circle((0, 0), CLAD_OR, color="#6c7a89"))
        axp.add_patch(Circle((0, 0), FUEL_R + 0.004, color="#1a1a1a"))
        axp.add_patch(Circle((0, 0), FUEL_R, color="#3d2a14"))
        segs, cols, alphas, heads, hcols, dead = [], [], [], [], [], []
        for xy, E, coll in neutrons:
            if step > len(coll):                      # absorbed earlier
                dead.append(xy[-1])
                continue
            end = coll[step - 1]
            start = coll[step - 1 - args.trail] if step - 1 - args.trail >= 0 else 0
            for j in range(start, end):
                segs.append(xy[j:j + 2]); cols.append(E[j])
                age = np.searchsorted(coll, j, side="right")   # collisions since
                alphas.append(0.25 + 0.75 * (1 - (step - age) / (args.trail + 1)))
            heads.append(xy[end]); hcols.append(E[end])
        if segs:
            rgba = cmap(norm(np.array(cols)))
            rgba[:, 3] = np.clip(alphas, 0.1, 1.0)
            axp.add_collection(LineCollection(segs, colors=rgba, linewidths=1.6))
        if dead:
            dead = np.array(dead)
            axp.scatter(dead[:, 0], dead[:, 1], marker="x", s=30, color="#ff4d6d",
                        linewidths=1.5, zorder=4)
        if heads:
            heads = np.array(heads)
            axp.scatter(heads[:, 0], heads[:, 1], c=hcols, cmap=cmap, norm=norm,
                        s=55, edgecolors="white", linewidths=0.8, zorder=5)
        alive = len(heads)
        axp.set_title(f"collision {step}   |   neutrons still moving: {alive}/{len(neutrons)}",
                      fontsize=12)
        axp.text(0.02, 0.02, "brown = UO2 fuel   grey = cladding   blue = water\n"
                 "x = absorbed   walls are mirrors (infinite lattice)",
                 transform=axp.transAxes, fontsize=8.5, color="#aab3c5")

        axe.clear()
        axe.set_yscale("log")
        axe.set_xlim(0, steps); axe.set_ylim(1e-3, 3e7)
        axe.set_xlabel("collision number")
        axe.set_ylabel("neutron energy (eV)")
        axe.grid(alpha=0.15, which="major")
        axe.axhspan(1e-3, THERMAL_CUTOFF, color="#2e86de", alpha=0.15)
        axe.axhspan(1e5, 3e7, color="#e84118", alpha=0.15)
        axe.text(steps * 0.98, 2e6, "FAST: born from fission (~2 MeV)", ha="right",
                 color="#ff7675", fontsize=9)
        axe.text(steps * 0.98, 4e-3, "THERMAL: ~0.025 eV, best at splitting U-235",
                 ha="right", color="#74b9ff", fontsize=9)
        for xy, E, coll in neutrons:
            Ec = np.concatenate([[E[0]], E[coll]])        # energy after each collision
            n = min(step, len(coll)) + 1
            axe.plot(np.arange(n), Ec[:n], color=cmap(norm(Ec[n - 1])), lw=1.2,
                     alpha=0.8 if step <= len(coll) else 0.35)
        axe.set_title("each line = one neutron losing energy in collisions with hydrogen",
                      fontsize=11)
        return []

    path, writer = video_writer(out / "neutron_tracks", fps)
    anim = animation.FuncAnimation(fig, draw, frames=frames, blit=False)
    print(f"Rendering {path} ({len(frames)} frames) ...", flush=True)
    anim.save(path, writer=writer)
    draw(min(steps, 12))
    fig.savefig(out / "neutron_tracks_still.png")
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--enrichment", type=float, default=4.0)
    ap.add_argument("--pmin", type=float, default=1.0)
    ap.add_argument("--pmax", type=float, default=2.0)
    ap.add_argument("--npitch", type=int, default=14)
    ap.add_argument("--mesh", type=int, default=80)
    ap.add_argument("--particles", type=int, default=20000)
    ap.add_argument("--batches", type=int, default=120)
    ap.add_argument("--inactive", type=int, default=20)
    ap.add_argument("--seconds-per-pitch", type=float, default=1.2)
    ap.add_argument("--ntracks", type=int, default=14)
    ap.add_argument("--trail", type=int, default=4,
                    help="collisions of path kept visible behind each neutron")
    ap.add_argument("--max-steps", type=int, default=120)
    ap.add_argument("--track-seconds", type=float, default=16)
    ap.add_argument("--dpi", type=int, default=120)
    ap.add_argument("--only", choices=["moderation", "tracks"])
    ap.add_argument("--quick", action="store_true", help="fast, noisier test run")
    ap.add_argument("--out", default="movies")
    args = ap.parse_args()
    if args.quick:
        args.npitch, args.mesh = 8, 50
        args.particles, args.batches, args.inactive = 4000, 50, 10
        args.dpi = 90

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    made = []
    if args.only in (None, "tracks"):
        made.append(make_tracks_movie(args, out))
    if args.only in (None, "moderation"):
        made.append(make_moderation_movie(args, out))
    print("\nSaved:", *made, sep="\n  ")


if __name__ == "__main__":
    main()
