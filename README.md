# PWR pin-cell reactor physics with OpenMC

**▶ Try the interactive explorer: https://alevyozay.github.io/openmc-pincell/webapp/**

Simulations of a single fuel rod from a pressurised water reactor (PWR) with
[OpenMC](https://openmc.org), a Monte Carlo neutron transport code. The project sweeps
uranium enrichment and rod spacing, plots how k-infinity changes, renders videos of
the physics, and serves the results as an interactive web page. A second part puts
264 of these rods together in a full [17×17 fuel assembly](#the-1717-fuel-assembly).

![Moderation explorer](movies/moderation_still.png)

What it shows:
- **Moderation curve.** k rises as you add water, peaks, then falls. Real PWRs are
  designed slightly *under-moderated*, so losing water (voiding) lowers k. That is a
  key safety feature.
- **Enrichment.** More U-235 means higher k, with diminishing returns.
- **Neutron slowing-down.** Real neutron histories: born at ~2 MeV in the fuel,
  thermalised by hydrogen in the water, then absorbed, mostly back in the fuel.

![Neutron tracks](movies/neutron_tracks_still.png)

| File | What it does |
|---|---|
| `pincell_sweep.py` | k-infinity sweep over enrichment and pitch → `results/` graph and table |
| `pincell_movie.py` | renders `movies/neutron_tracks.mp4` and `movies/moderation.mp4` |
| `make_webapp_data.py` | precomputes the grid for the web app → `webapp/data.json` |
| `assembly_17x17.py` | full 17×17 fuel assembly → `results_assembly/` maps and rod powers |
| `make_assembly_data.py` | collects the assembly results for the web app → `webapp/assembly.json` |
| `webapp/index.html` | the interactive explorer (static page, no server) |
| `setup_and_run.sh` | one-command setup and run on Ubuntu / WSL |

![k-infinity sweep](results/k_inf_sweep.png)

## The 17×17 fuel assembly

`assembly_17x17.py` uses the same rods in a full assembly: 264 fuel rods, 24 guide tubes
and 1 instrument tube, with reflective sides.

![Rod power and slow-neutron flux in the assembly](results_assembly/assembly_maps.png)

- **k-infinity = 1.3942 ± 0.0006** at 4% enrichment (fresh fuel, no boron, no control rods).
- **Rods beside the water-filled tubes run hottest**, about 7% above average once symmetric
  positions are averaged. Corner rods are coolest, about 10% below average.

```bash
python assembly_17x17.py --quick     # under a minute, noisier
python assembly_17x17.py             # full run
python make_assembly_data.py         # update the web app data
```

It is a 2D model without spacer grids or the water gap between assemblies. It uses hot
data (fuel 900 K, water 565 K). The pin-cell runs use OpenMC's room-temperature default,
so the two k values are not directly comparable.

Built by Alev Yozay, energy technology student at LUT University, with Claude as coding partner.

## Quick start on Windows (3 steps)

1. **Install WSL (once).** Right-click Start → *Terminal (Admin)* or *PowerShell (Admin)*, run
   `wsl --install`, then restart the laptop. After the restart an Ubuntu window opens
   and asks you to pick a Linux username and password.
2. **Run the setup script** in that Ubuntu window (replace `<you>` with your Windows user folder name):
   ```bash
   bash /mnt/c/Users/<you>/Documents/openmc-pincell/setup_and_run.sh
   ```
   It installs conda and OpenMC (setup steps are skipped if already done), then runs the
   k-infinity sweep and renders both videos. Add `--quick` at the end for a fast test.
3. **Look at the results:** the graph in `Documents\openmc-pincell\results` and the
   videos in `Documents\openmc-pincell\movies`.

If anything fails, copy the last ~20 lines of the Ubuntu window and paste them to Claude.

## Manual setup (Linux, macOS, or Windows via WSL)

OpenMC doesn't run natively on Windows, so on Windows install WSL (Ubuntu) first.

```bash
# 1. Install Miniforge (conda), then:
conda create -n openmc -c conda-forge openmc matplotlib
conda activate openmc

# 2. Nuclear data: download a library (e.g. ENDF/B-VIII.0) from https://openmc.org/data
#    unpack it, then point OpenMC to it:
export OPENMC_CROSS_SECTIONS=/path/to/endfb-viii.0-hdf5/cross_sections.xml
```

## Run

```bash
python pincell_sweep.py --quick      # test run, a few minutes
python pincell_sweep.py              # full sweep, 24 cases
```

Results go to `results/results.csv` and `results/k_inf_sweep.png`.

## Videos

`pincell_movie.py` makes two videos from real OpenMC runs:

- **moderation.mp4**: a 3×3 patch of the lattice whose rods move apart while the
  thermal-neutron flux is drawn as a heat map. Next to it, the k-infinity curve
  draws itself and shows the under/over-moderated turnover.
- **neutron_tracks.mp4**: individual neutron histories. Each neutron is born fast in
  the fuel, slows down in the water (colour = energy) and is absorbed, mostly back
  in the fuel. A side panel shows energy falling collision by collision.

In the Ubuntu window: `bash /mnt/c/Users/<you>/Documents/openmc-pincell/make_movies.sh`
(add `--quick` for a fast test). Results go to `Documents\openmc-pincell\movies`.

## Interactive web app

`webapp/index.html` is a self-contained page with sliders for enrichment and rod
spacing, a live heat map of the lattice, the k-infinity curve, and an animation of
real neutron histories. It reads precomputed OpenMC results from `webapp/data.json`,
so it needs no server and costs nothing to host.

- Regenerate the data (inside the conda env): `python make_webapp_data.py` (about
  30 minutes; `--quick` for a coarse grid).
- Try it locally: `cd webapp && python -m http.server`, then open http://localhost:8000.
- Host it free with **GitHub Pages**: in the repository, go to *Settings → Pages*,
  choose *Deploy from a branch*, branch `main`, folder `/ (root)`, and save. The app
  is then at `https://<your-username>.github.io/openmc-pincell/webapp/`.

The published web app data was generated with the ENDF/B-VII.1 library; the
`results/` and `movies/` runs used ENDF/B-VIII.0. Values agree to within about 0.01 in k.

## Ideas to extend it
- Add boron to the water and find the critical boron concentration.
- Sweep water density (temperature) to get the moderator temperature coefficient.
- Use `openmc.deplete` to run burnup and watch k drop over time.
- Rewrite one case as a Serpent input and compare the two codes.
