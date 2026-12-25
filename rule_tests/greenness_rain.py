"""Does rain predict summer greenness? Built on 1986 to 2010, checked on 2011 to 2024, for the town and the desert.

Rule: greenness = a + b x summer rain (June to September) + c x winter rain (November to April).
Pass mark: error smaller than the plain average. The 95 percent range was not part of the mark and is shown.
Run from the repo root: python -m rule_tests.greenness_rain
"""
import numpy as np
import pandas as pd

RAIN = ["summer", "winter"]


def fit(q: pd.DataFrame) -> np.ndarray:
    return np.linalg.lstsq(np.c_[np.ones(len(q)), q[RAIN].values], q.ndvi.values, rcond=None)[0]


def per_percent(q: pd.DataFrame, k: np.ndarray) -> np.ndarray:
    return k[1:] * q[RAIN].mean().values / q.ndvi.mean()


def main() -> None:
    p = pd.read_csv("data/raw/v5/prism_zone_monthly.csv")
    p = p[p.zone == "urban"].set_index(["year", "month"]).ppt
    town = pd.read_csv("data/raw/v5/greenness/city_year.csv")
    town = town[town.city.str.contains("Tucson")].set_index("year")
    town = town.assign(summer=[sum(p[(y, m)] for m in (6, 7, 8, 9)) for y in town.index],
                       winter=[p[(y - 1, 11)] + p[(y - 1, 12)] + sum(p[(y, m)] for m in (1, 2, 3, 4)) for y in town.index])
    desert = pd.read_csv("data/raw/v5/greenness/desert_year.csv")
    desert = desert[desert.city == "Tucson"].set_index("year")
    rng = np.random.default_rng(0)
    for name, q in (("town", town), ("desert", desert)):
        q = q[["ndvi", *RAIN]]
        if list(q.index) != list(range(1986, 2025)) or q.isna().any().any():
            raise ValueError(f"{name}: years are missing, repeated or blank")
        early, late = q.loc[:2010], q.loc[2011:]
        k = fit(early)
        rule = (np.c_[np.ones(len(late)), late[RAIN].values] @ k - late.ndvi.values) ** 2
        plain = (early.ndvi.mean() - late.ndvi.values) ** 2
        cuts = [1 - rule[i].sum() / plain[i].sum() for i in rng.integers(0, len(late), (5000, len(late)))]
        cut = 1 - rule.sum() / plain.sum()
        print(f"{name}: squared error cut {cut:+.0%} ({np.percentile(cuts, 2.5):+.0%} to {np.percentile(cuts, 97.5):+.0%})",
              "PASS" if cut > 0 else "FAIL")
        many = np.array([per_percent(q, fit(q.iloc[i])) for i in rng.integers(0, len(q), (2000, len(q)))])
        print("  percent for each 1 percent of rain, summer and winter", per_percent(q, fit(q)).round(3),
              "range", np.percentile(many, [2.5, 97.5], axis=0).round(3).tolist())


if __name__ == "__main__":
    main()
