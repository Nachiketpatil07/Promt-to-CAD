"""Every gold spec must (1) validate, (2) build in CadQuery, and (3) match the
analytic expected volume / bbox / centre of mass. This cross-checks the code
templates against the closed-form formulas."""
import json
from pathlib import Path

import pytest

from prompt2cad.backends import CadQueryBackend
from prompt2cad.checks import run_checks
from prompt2cad.expected import expected_for
from prompt2cad.nlp import cross_check, extract
from prompt2cad.validate import parse_spec, validate_spec

ITEMS = [json.loads(l) for l in (Path(__file__).parents[1] / "benchmark" / "prompts.jsonl").read_text().splitlines() if l.strip()]


@pytest.mark.parametrize("item", ITEMS, ids=[f"p{i['id']}" for i in ITEMS])
def test_gold_spec_valid_and_consistent(item):
    spec = parse_spec(item["gold"])
    assert validate_spec(spec) == []
    assert cross_check(extract(item["prompt"]), spec) == []


@pytest.mark.slow
@pytest.mark.parametrize("item", ITEMS, ids=[f"p{i['id']}" for i in ITEMS])
def test_gold_builds_and_matches_expected(item):
    spec = parse_spec(item["gold"])
    be = CadQueryBackend()
    res = be.run(be.codegen(spec))
    assert res.ok, res.error
    failed = [c for c in run_checks(res.measurements, expected_for(spec)) if not c.passed]
    assert not failed, [c.detail for c in failed]
