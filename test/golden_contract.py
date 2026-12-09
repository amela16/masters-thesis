"""Generic golden-file store: record a mapping of case name -> model under
--record, or diff it against a JSON file on disk otherwise.

Shared by test_pipeline_contract.py (orchestration argv/paths) and the
pipeline content tests (actual output file content), so both get the same
merge-on-record and unified-diff-on-failure behaviour.

A ``tolerant`` store compares numbers within a rounding tolerance, since CPUs
differ in the last float bits; everything else must match exactly. Numbers in
an array line share a scale: an element counts as close when it is within the
tolerance of the largest element, as curves cross zero. Discrete metrics such
as ranks and steering fractions flip by one sample when a logit sits on a tie,
so a small share of numbers may miss the tolerance; a real regression moves far
more of them.
"""

import difflib
import json
import math
import re
from pathlib import Path

import pytest
from pydantic import BaseModel

GOLDEN_DIR = Path(__file__).parent / "golden"

_NUMBER = re.compile(
    r"(?<![\w.])[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?(?![\w.])"
    r"|(?<![\w.])[-+]?(?:nan|inf)(?![\w.])"
)


REL_TOL = 2e-2
ABS_TOL = 1e-3
MAX_OUTLIER_FRACTION = 2e-3


def _json_lines(model: BaseModel) -> list[str]:
    return model.model_dump_json(indent=2).splitlines()


def _line_misses(expected: str, actual: str) -> tuple[int, int] | None:
    """Numbers outside tolerance and numbers compared; None if the text differs."""
    if _NUMBER.sub("#", expected) != _NUMBER.sub("#", actual):
        return None
    pairs = list(zip(_NUMBER.findall(expected), _NUMBER.findall(actual), strict=True))
    finite = [abs(float(x)) for x, _ in pairs if math.isfinite(float(x))]
    scale = max(finite) if "array(" in expected and finite else 0.0
    abs_tol = max(ABS_TOL, REL_TOL * scale)
    misses = sum(not _number_close(x, y, abs_tol) for x, y in pairs)
    return misses, len(pairs)


def _number_close(expected: str, actual: str, abs_tol: float) -> bool:
    # Integers are counts, sizes and indices: exact.
    if expected.lstrip("+-").isdigit() or actual.lstrip("+-").isdigit():
        return expected == actual
    x, y = float(expected), float(actual)
    return (math.isnan(x) and math.isnan(y)) or math.isclose(
        x, y, rel_tol=REL_TOL, abs_tol=abs_tol
    )


def _close(expected: list[str], actual: list[str]) -> bool:
    if len(expected) != len(actual):
        return False
    results = list(map(_line_misses, expected, actual, strict=True))
    if None in results:
        return False
    counts = [r for r in results if r is not None]
    misses = sum(m for m, _ in counts)
    return misses <= MAX_OUTLIER_FRACTION * sum(n for _, n in counts)


class GoldenStore[Case: BaseModel]:
    """Verifies or records ``Case`` entries in one JSON file, keyed by name."""

    def __init__(
        self,
        path: Path,
        case_type: type[Case],
        record: bool,
        tolerant: bool = False,
    ) -> None:
        self.path = path
        self.record = record
        self.tolerant = tolerant
        self.entries: dict[str, Case] = (
            {
                k: case_type.model_validate(v)
                for k, v in json.loads(path.read_text()).items()
            }
            if path.exists()
            else {}
        )

    def check(self, name: str, actual: Case) -> None:
        if self.record:
            self.entries[name] = actual
            return
        expected = self.entries.get(name)
        if expected is None:
            pytest.fail(
                f"{name!r} not in {self.path}; rerun with --record", pytrace=False
            )
        golden, current = _json_lines(expected), _json_lines(actual)
        if golden == current or (self.tolerant and _close(golden, current)):
            return
        diff = difflib.unified_diff(
            golden, current, fromfile="golden", tofile="current", lineterm=""
        )
        pytest.fail(f"{name} changed:\n" + "\n".join(diff), pytrace=False)

    def flush(self) -> None:
        if not self.record:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            k: v.model_dump(mode="json") for k, v in sorted(self.entries.items())
        }
        self.path.write_text(json.dumps(payload, indent=2) + "\n")
