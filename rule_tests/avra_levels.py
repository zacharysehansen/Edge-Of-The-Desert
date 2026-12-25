"""Does ADWR's Tucson model get ten year changes of the water table under Avra Valley right? AV1 in DESIGN_NOTES.md.

WORKDIR is the folder rule_tests.groundwater_rerun made.    python -m rule_tests.avra_levels WORKDIR
"""

import sys
from pathlib import Path

import flopy
import numpy as np
import pandas as pd

from rule_tests.groundwater_direction import STARTS, change, readings, sites
from rule_tests.groundwater_rerun import AVRA, cell
from rule_tests.groundwater_response import top_level


def better(d: pd.DataFrame) -> float:
    """Share by which the model's miss is smaller than that of no change."""
    return 1 - (d.model - d.seen).abs().mean() / d.seen.abs().mean()


def main(work: Path) -> None:
    s = sites()
    s["r"], s["c"] = (np.asarray(v) for v in cell(s.lon, s.lat))
    s = s[s.r.between(AVRA[0].start, AVRA[0].stop - 1) & s.c.between(AVRA[1].start, AVRA[1].stop - 1)].copy()
    s["near"], s["square"] = False, s.r // 4 * 1000 + s.c // 4
    levels = readings(s, show=True)
    h = flopy.utils.HeadFile(str(work / "heads.hds"))
    tops = {1941 + step[1]: top_level(h.get_data(kstpkper=step)) for step in h.get_kstpkper()}  # the end of each year
    out = []
    for start in STARTS:
        seen = change(levels, start + 1, start + 11)
        for square, ids in s.loc[s.index.intersection(seen.index)].groupby("square").groups.items():
            rise = [tops[start + 11][s.r[i], s.c[i]] - tops[start + 1][s.r[i], s.c[i]] for i in ids]
            out.append((square, start + 1, len(ids), seen[ids].median(), np.median(rise)))
    d = pd.DataFrame(out, columns=["square", "start", "wells", "seen", "model"])
    print("cases", len(d), "model has no level", int(d.model.isna().sum()),
          "repeats", int(d.duplicated(["square", "start"]).sum()))
    d, rng = d.dropna(), np.random.default_rng(0)
    print(d.groupby("start").agg(squares=("square", "size"), wells=("wells", "sum"), seen=("seen", "median"),
                                 model=("model", "median")).round(1).to_string())
    for name, part in (("2011 to 2021 (decides)", d[d.start == 2011]), ("all years", d)):
        groups = [g for _, g in part.groupby("square")]
        draws = np.array([better(pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))]))
                          for _ in range(1000)])
        print(f"{name}: {len(part)} cases in {len(groups)} squares, miss {(part.model - part.seen).abs().mean():.1f} ft, "
              f"no change {part.seen.abs().mean():.1f} ft, smaller by {better(part):.0%} "
              f"({np.percentile(draws, 2.5):.0%} to {np.percentile(draws, 97.5):.0%}), in {(draws > 0).mean():.0%} of "
              f"resamples, direction right {(np.sign(part.model) == np.sign(part.seen)).mean():.0%}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
