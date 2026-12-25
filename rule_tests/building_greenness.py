"""Does the mix of land built on desert predict how its summer greenness changed, in squares the rule has not seen?

The rule and pass mark are in DESIGN_NOTES.md, "Building and greenness test", written before the data was pulled.
Run from the repo root: python -m rule_tests.building_greenness [building_squares_no_golf]
"""
import sys

import numpy as np
import pandas as pd

KINDS = [21, 22, 23, 24]


def load(name: str = "building_squares") -> pd.DataFrame:
    d = pd.read_csv(f"data/raw/v5/greenness/{name}.csv")
    values = d[["early", "late"]]
    if d.isna().any().any() or d.duplicated(["x", "y", "kind"]).any():
        raise ValueError("blank or repeated rows")
    if (values <= -0.2).any().any() or (values >= 1).any().any() or (d[["clear_early", "clear_late"]] < 3).any().any():
        raise ValueError("impossible greenness or too few clear images")
    return d


def table(d: pd.DataFrame) -> pd.DataFrame:
    """One row for each square: acres of each kind, and how built land changed against its never built desert."""
    out = []
    for (x, y), g in d.groupby(["x", "y"]):
        g = g.set_index("kind")
        desert = g.late[52] / g.early[52]
        built = g[g.index.isin(KINDS)]
        change = built.late / (built.early * desert) - 1
        out.append({"x": x, "y": y, "acres": built.acres.sum(), "seen": np.average(change, weights=built.acres),
                    **{k: built.acres.get(k, 0) / built.acres.sum() for k in KINDS}})
    return pd.DataFrame(out)


def fit(t: pd.DataFrame) -> np.ndarray:
    w = np.sqrt(t.acres.values)[:, None]
    return np.linalg.lstsq(t[KINDS].values * w, t.seen.values * w[:, 0], rcond=None)[0]


def main(name: str = "building_squares") -> None:
    t = table(load(name))
    rng = np.random.default_rng(0)
    group = rng.permutation(np.arange(len(t)) % 10)
    rule, same = np.zeros(len(t)), np.zeros(len(t))
    for k in range(10):
        a = group != k
        rule[~a] = t[KINDS].values[~a] @ fit(t[a])
        same[~a] = np.average(t.seen[a], weights=t.acres[a])
    e = {n: (t.acres * (t.seen - p) ** 2).values for n, p in (("rule", rule), ("nothing", 0 * rule), ("same", same))}

    def cut(against, i):
        return 1 - e["rule"][i].sum() / e[against][i].sum()
    draws = [rng.integers(0, len(t), len(t)) for _ in range(5000)]
    everyone = np.arange(len(t))
    for against in ("nothing", "same"):
        low, high = np.percentile([cut(against, i) for i in draws], [2.5, 97.5])
        word = (" -> " + ("PASS" if low > 0 else "FAIL")) if against == "nothing" else " (shown only)"
        print(f"error cut against '{against}': {cut(against, everyone):+.0%} ({low:+.0%} to {high:+.0%}){word}")
    many = np.array([fit(t.iloc[i]) for i in draws[:1000]])
    print("squares", len(t), "acres built", round(t.acres.sum()), "average change",
          f"{np.average(t.seen, weights=t.acres):+.1%}")
    for k, v, lo, hi in zip(KINDS, fit(t), *np.percentile(many, [2.5, 97.5], axis=0), strict=True):
        print(f"kind {k}: {v:+.1%} ({lo:+.1%} to {hi:+.1%}), {(t[k] * t.acres).sum():,.0f} acres")

    blocks = pd.read_csv("data/raw/v5/greenness/new_blocks_paving.csv")  # from new_land_paving.py
    dense = blocks[(blocks.HOUSING20 / (blocks.area / 4046.8564)).between(6, 10, "left")]
    mixes = {"all land built 2001 to 2020": [0.16, 0.33, 0.49, 0.03],
             "compact": [dense[f"c{k}"].sum() / dense.area.sum() for k in KINDS], "business": [0, 0, 0, 1]}
    for label, mix in mixes.items():
        lo, hi = np.percentile(many @ mix, [2.5, 97.5])
        print(f"{label}: {fit(t) @ mix:+.1%} ({lo:+.1%} to {hi:+.1%})")


if __name__ == "__main__":
    main(*sys.argv[1:])
