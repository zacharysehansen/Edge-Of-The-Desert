"""The register of tests: which rules were checked against Tucson records, and how each one did."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, fields
from functools import lru_cache
from pathlib import Path

TESTS_FILE = Path(__file__).with_name("tests.toml")
OUTCOMES = ("strong", "likely", "too small to matter", "not supported")  # best first


@dataclass(frozen=True)
class RuleTest:
    name: str
    rule: str
    result: str
    pass_mark: str
    found: str
    date: str
    outcome: str


@lru_cache
def load_tests(path: Path = TESTS_FILE) -> tuple[RuleTest, ...]:
    """Read the register. Anything missing stops here."""
    tests = []
    for name, row in tomllib.loads(path.read_text()).items():
        wanted = {f.name for f in fields(RuleTest)} - {"name"}
        if set(row) != wanted or not all(isinstance(v, str) and v for v in row.values()):
            raise ValueError(f"test {name!r} needs exactly {', '.join(sorted(wanted))}")
        if row["outcome"] not in OUTCOMES:
            raise ValueError(f"test {name!r}: outcome must be one of {', '.join(OUTCOMES)}")
        tests.append(RuleTest(name=name, **row))
    return tuple(tests)


def grade(rule: str) -> str:
    """The grade of this rule, from its first try or its retry, whichever did better."""
    found = [t.outcome for t in load_tests() if t.rule == rule]
    if not found:
        raise ValueError(f"no test is recorded for the rule {rule!r}")
    return min(found, key=OUTCOMES.index)
