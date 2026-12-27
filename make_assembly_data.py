"""
make_assembly_data.py - collect fuel-assembly results for the web page.

Reads results_assembly/ and any subfolders holding extra runs, and writes
webapp/assembly.json. The page shows an enrichment slider as soon as there is
more than one enrichment. To add runs (inside the conda env "openmc"):

    for e in 2 3 5; do python assembly_17x17.py --enrichment $e --out results_assembly/e$e; done
    python make_assembly_data.py
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).parent
cases = {}
for f in sorted((ROOT / "results_assembly").rglob("summary.json")):
    s = json.loads(f.read_text())
    if s["quick"] or s["pitch"] != 1.26:
        continue                                  # noisy tests, other spacings
    with open(f.parent / "pin_powers.csv") as fh:
        rows = list(csv.DictReader(fh))
    cases[s["enrichment"]] = {
        "e": s["enrichment"], "k": round(s["k_inf"], 5), "s": round(s["k_std"], 5),
        "particles": s["particles"], "batches": s["batches"], "inactive": s["inactive"],
        "power": [round(float(r["relative_power"]), 4) for r in rows],
        "std": [round(float(r["std_dev"]), 4) for r in rows]}
kinds = {"fuel": 0, "guide_tube": 1, "instrument_tube": 2}
out = {"kind": [kinds[r["type"]] for r in rows],
       "cases": [cases[e] for e in sorted(cases)]}
(ROOT / "webapp" / "assembly.json").write_text(json.dumps(out, separators=(",", ":")))
print("Wrote webapp/assembly.json with enrichments:", sorted(cases))
