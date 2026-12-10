import pytest

from prompt2cad.nlp import cross_check, extract
from prompt2cad.validate import SpecParseError, extract_json, parse_spec, validate_spec

BOX = {"type": "box", "length": 100, "width": 60, "height": 20}


def spec(*features, base=BOX):
    return parse_spec({"base": base, "features": list(features)})


def test_hole_outside_part_is_rejected():
    errs = validate_spec(spec({"type": "hole", "diameter": 10, "depth": None, "positions": [[48, 0]]}))
    assert any("breaks out" in e for e in errs)


def test_fillet_too_big_is_rejected():
    errs = validate_spec(spec({"type": "fillet", "radius": 30, "edges": "vertical"}))
    assert any("smaller than 30" in e for e in errs)


def test_cylinder_has_no_vertical_edges():
    cyl = {"type": "cylinder", "diameter": 40, "height": 10}
    errs = validate_spec(spec({"type": "chamfer", "distance": 1, "edges": "vertical"}, base=cyl))
    assert any("no vertical edges" in e for e in errs)


def test_blind_depth_equal_to_height_must_be_through():
    errs = validate_spec(spec({"type": "pocket", "shape": "rect", "length": 10, "width": 10, "depth": 20}))
    assert any("through" in e for e in errs)


def test_overlapping_holes_rejected():
    errs = validate_spec(spec({"type": "hole", "diameter": 10, "depth": None, "positions": [[0, 0], [5, 0]]}))
    assert any("overlaps" in e for e in errs)


def test_schema_error_is_readable():
    with pytest.raises(SpecParseError) as e:
        parse_spec({"base": BOX, "features": [{"type": "pocket", "shape": "rect", "length": 10}]})
    assert "width" in str(e.value)


def test_patterns_resolve():
    s = spec({"type": "hole", "diameter": 10, "depth": None, "pattern": {"kind": "corners", "edge_offset": 15}})
    assert sorted(s.holes[0].positions) == sorted([(-35, -15), (35, -15), (35, 15), (-35, 15)])
    s = spec({"type": "hole", "diameter": 5, "depth": None, "positions": [{"from_left": 10, "y": 0}]})
    assert s.holes[0].positions == [(-40, 0)]
    s = spec({"type": "hole", "diameter": 4, "depth": None, "pattern": {"kind": "grid", "nx": 3, "ny": 2, "dx": 20, "dy": 10}})
    assert len(s.holes[0].positions) == 6


def test_extract_json_from_chatty_reply():
    assert extract_json('Sure! ```json\n{"a": {"b": 1}}\n``` hope this helps')["a"]["b"] == 1


def test_nlp_units_and_counts():
    e = extract("Make a plate 0.2 m long, 0.1 m wide and 10 mm thick with four 8 mm holes")
    assert {200.0, 100.0, 10.0, 8.0} <= set(e.dimensions_mm)
    assert e.hole_counts == [4]
    e = extract("A 3 cm cube")
    assert e.dimensions_mm == [30.0]


def test_cross_check_flags_missing_dimension_and_feature():
    s = spec()
    issues = cross_check(extract("Block 100 x 60 x 20 mm with a 12 mm hole"), s)
    assert any("12 mm" in i for i in issues)
    assert any("hole" in i for i in issues)


def test_unsupported_features_detected_and_not_counted_as_dimensions():
    e = extract("bolt with 10 mm head, 5 mm high, shaft 50 mm long with 1 mm threads")
    assert e.unsupported == ["threads"]
    assert 1.0 not in e.dimensions_mm and {10.0, 5.0, 50.0} <= set(e.dimensions_mm)


def test_unknown_feature_type_gets_a_hint():
    with pytest.raises(SpecParseError) as e:
        parse_spec({"base": BOX, "features": [{"type": "cylinder", "diameter": 10, "height": 5}]})
    assert '"type": "boss"' in str(e.value)


def test_boss_same_as_base_and_wider_than_base():
    cyl = {"type": "cylinder", "diameter": 10, "height": 5}
    same = validate_spec(spec({"type": "boss", "shape": "circle", "diameter": 10, "height": 50}, base=cyl))
    assert any("same outline" in e for e in same)
    wider = validate_spec(spec({"type": "boss", "shape": "circle", "diameter": 16, "height": 6}, base=cyl))
    assert any("upside down" in e for e in wider)
