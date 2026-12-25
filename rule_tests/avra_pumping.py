"""How much extra water can Avra Valley's wells deliver for 75 years, in ADWR's Tucson model?

Lasting extra pumping is asked for from the city's recovery wells, or spread over every square of Avra Valley as if the
town drilled everywhere. WORKDIR is the folder rule_tests.groundwater_rerun made, OUTDIR a new one.
    python -m rule_tests.avra_pumping WORKDIR OUTDIR
"""

import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import flopy
import numpy as np

from rule_tests.groundwater_rerun import AVRA, CELL, FT3
from rule_tests.groundwater_response import DAYS, SOLVER, YEARS, changes, top_level, write

ASKED = (10_000, 20_000, 30_000, 47_000, 80_000, 130_000)
AT_ONCE = 13


def main(work: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    new, active, wells, options, rech, nrchop, wet = write(work, out)
    parts, near = changes(active, rech * CELL * DAYS / FT3 * active, wet)
    valley = np.zeros(active.shape, bool)
    valley[AVRA] = True
    valley &= active
    squares = np.argwhere(valley)
    places = {"city's wells": [(k, i, j, af / 10_000) for k, i, j, af in parts["Avra Valley wells"][0]],
              "whole valley": [(int(np.argmax(wet[:, i, j])), i, j, 1 / len(squares)) for i, j in squares]}
    print("wells", len(places["city's wells"]), "in squares", len({w[1:3] for w in places["city's wells"]}),
          "| squares in the valley", len(squares))
    flopy.modflow.ModflowRch(new, unitnumber=41, nrchop=nrchop, ipakcb=0, rech=rech)
    runs = [("same", 0), *((p, a) for p in places for a in ASKED)]
    for n, (place, asked) in enumerate(runs):
        more = places.get(place, [])
        z = np.zeros(len(wells) + len(more), dtype=wells.dtype).view(np.recarray)
        z[:len(wells)] = wells
        for at, (k, i, j, share) in enumerate(more, len(wells)):
            z[at]["k"], z[at]["i"], z[at]["j"], z[at]["flux"] = k, i, j, -asked * share * FT3 / DAYS
        if new.get_package("WEL") is not None:
            new.remove_package("WEL")
        flopy.modflow.ModflowWel(new, ipakcb=0, stress_period_data={0: z}, options=options)
        (out / f"run_{n:02d}").mkdir()
        new.change_model_ws(str(out / f"run_{n:02d}"), reset_external=True)
        new.write_input()

    def solve(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        folder = out / f"run_{n:02d}"
        q = subprocess.run([str(SOLVER.resolve()), "future.nam"], cwd=folder, capture_output=True, text=True)
        if "Normal termination" not in q.stdout:
            raise RuntimeError(f"{runs[n]}: the model stopped early: {q.stdout[-400:]}")
        text = (folder / "future.list").read_text(errors="replace")
        # Each budget prints wells four times: in so far, in now, out so far, out now
        pumped = np.array([float(v) for v in re.findall(r"WELLS\s+=\s*([\d.E+]+)", text)][2::4]) / FT3
        h = flopy.utils.HeadFile(str(folder / "future.hds"))
        tops = [top_level(h.get_data(kstpkper=k)) for k in h.get_kstpkper()]
        city, avra = (np.array([np.nanmean(t[where]) for t in tops]) for where in (near, valley))
        if not len(pumped) == len(city) == YEARS or not np.isfinite([pumped, city, avra]).all():
            raise ValueError(f"{runs[n]}: {len(pumped)} budgets and {len(city)} levels, expected {YEARS}")
        return np.diff(pumped, prepend=0), city, avra
    with ThreadPoolExecutor(AT_ONCE) as pool:
        base, *done = pool.map(solve, range(len(runs)))
    show, answers = [0, 9, 24, 49, 74], {}
    print("extra acre feet a year delivered in years 1, 10, 25, 50, 75, then feet under the city and under Avra Valley")
    for (place, asked), (pumped, city, avra) in zip(runs[1:], done, strict=True):
        got = pumped - base[0]
        answers[f"{place} {asked}"] = {"delivered": got.round(1).tolist(), "city": (city - base[1]).round(3).tolist(),
                                       "avra": (avra - base[2]).round(2).tolist()}
        print(f"{place:13} asked {asked:7,} delivered {got[show].round(-2).astype(int).tolist()} "
              f"in all {got.mean() / asked:.0%} | city {(city - base[1])[show].round(1).tolist()} "
              f"| Avra {(avra - base[2])[show].round(0).tolist()}")
    (out / "avra.json").write_text(json.dumps(answers))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
