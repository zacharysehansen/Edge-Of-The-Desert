"""Vibe-check readout for the scenario tokens — .scratch/scenario-demo ticket 03.

Runs every scenario in engine/scenarios.json and prints, for each, how many of
the six outputs end the run better, worse or unchanged against business as
usual, and whether that disagrees with the row's expected vibe.  It is a
readout for testing, not a gate: it always exits zero, nothing from it appears
on the scenarios page, and scenario inputs are never tuned to match a vibe.

    python -m scripts.scenario_vibe_check
    python -m scripts.scenario_vibe_check --climate hot_dry

Rules (agreed 2026-11-24):
  * "unchanged" means the 2075 difference is smaller than UNCHANGED_SHARE of
    that output's display range, i.e. too small to see on its card;
  * a bad-vibe row is flagged if more outputs improve than worsen, a good-vibe
    row if more worsen than improve, and a Neutral row if four or more outputs
    move the same way.
"""

from __future__ import annotations

import argparse

from engine import scenarios

# How each vibe label reads.  "Not too bad" is read as mildly bad.
VIBE_SIGN = {
    "very bad": "bad",
    "medium bad": "bad",
    "not too bad": "bad",
    "neutral": "neutral",
    "somewhat good": "good",
    "pretty good": "good",
    "very good": "good",
}


def classify(result: dict) -> dict[str, str]:
    """Better / worse / unchanged for each output at the end of the run, using
    the same rule the page colours by (scenarios.verdict, including the
    wastewater rule)."""
    return {key: out["final"]["verdict"].replace("same", "unchanged") for key, out in result["outputs"].items()}


def disagreement(vibe: str, better: int, worse: int) -> str | None:
    sign = VIBE_SIGN.get(vibe.strip().lower())
    if sign is None:
        return f"unknown vibe label {vibe!r}"
    if sign == "bad" and better > worse:
        return "expected bad, but more outputs improve than worsen"
    if sign == "good" and worse > better:
        return "expected good, but more outputs worsen than improve"
    if sign == "neutral" and max(better, worse) >= 4:
        return "expected neutral, but four or more outputs move the same way"
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--climate", default="hold", choices=scenarios.CLIMATE_FUTURES)
    args = ap.parse_args(argv)

    print(f"Climate: {args.climate}. 'Unchanged' = under {scenarios.UNCHANGED_SHARE:.0%} of the card's range.\n")
    flagged = 0
    for s in scenarios.load()["scenarios"]:
        result = scenarios.run([s["code"]], climate_future=args.climate)
        verdicts = classify(result)
        better = sum(v == "better" for v in verdicts.values())
        worse = sum(v == "worse" for v in verdicts.values())
        same = sum(v == "unchanged" for v in verdicts.values())
        flag = disagreement(s["vibe"], better, worse)
        flagged += flag is not None
        print(f"{s['code']:4s} {s['title']}  [expected: {s['vibe']}]")
        print(f"     {worse} worse, {better} better, {same} unchanged")
        for key, v in verdicts.items():
            out = result["outputs"][key]
            ww = "  (gain is wastewater)" if out["final"]["wastewater_gain"] else ""
            print(f"       {out['label']:24s} {v:9s} diff {out['final']['diff']:+.4g} {out['unit']}{ww}")
        if flag:
            print(f"     FLAG: {flag}")
        print()
    print(f"{flagged} scenario(s) flagged.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
