"""Exercise the pyCATIA templates against a fake CATIA object model.

This cannot prove the CATIA API calls are right (only a real CATIA can), but
it catches Python-level mistakes (typos, wrong call order, missing
attributes) in catia_helpers.py / catia_codegen.py before lab time is spent.
"""
import json
import sys
import types

import pytest

from prompt2cad.backends.catia_codegen import generate
from prompt2cad.validate import parse_spec


class _Obj:
    """Accepts any attribute / call; records feature creation."""

    def __init__(self, world, name="obj"):
        self._w, self.name = world, name

    def __getattr__(self, item):
        if item.startswith("__"):
            raise AttributeError(item)
        return _Obj(self._w, item)

    def __call__(self, *a, **k):
        return _Obj(self._w, self.name)

    def __setattr__(self, k, v):
        object.__setattr__(self, k, v)


class World:
    def __init__(self):
        self.vol = 0.0  # m^3
        self.features = []


def _install_fake_pycatia(monkeypatch, world):
    class Measurable:
        def __init__(self, ref):
            self.ref = ref

        @property
        def volume(self):
            return world.vol

        def get_cog(self):
            return (0.0, 0.0, 5.0)

        def get_minimum_distance(self, ref):
            return 9950.0

        def get_points_on_curve(self):  # ref is a (start, end) edge of the 100 x 60 x 20 box
            (x0, y0, z0), (x1, y1, z1) = self.ref
            return (x0, y0, z0, (x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2, x1, y1, z1)

    # the 12 edges of the 100 x 60 x 20 test box
    corners = [(-50, -30), (50, -30), (50, 30), (-50, 30)]
    box_edges = []
    for i, (x, y) in enumerate(corners):
        nx, ny = corners[(i + 1) % 4]
        box_edges += [((x, y, 0), (nx, ny, 0)), ((x, y, 20), (nx, ny, 20)), ((x, y, 0), (x, y, 20))]

    class Selection:
        def __init__(self):
            self.found = []

        def clear(self):
            self.found = []

        def add(self, obj):
            pass

        def delete(self):
            pass

        def search(self, query):
            assert "Edge" in query
            self.found = list(box_edges)

        @property
        def count(self):
            return len(self.found)

        def item(self, i):
            return types.SimpleNamespace(reference=self.found[i - 1])

    class SF:
        def _feat(self, kind, delta):
            world.vol += delta
            f = _Obj(world, f"{kind}.{len(world.features) + 1}")
            object.__setattr__(f, "direction_orientation", 0)
            world.features.append(f)
            return f

        def add_new_pad(self, sk, h):
            return self._feat("Pad", 1e-4 if world.vol == 0 else 1e-6)

        def add_new_pocket(self, sk, d):
            return self._feat("Pocket", -1e-6)

        def add_new_hole_from_point(self, x, y, z, ref, d):
            return self._feat("Hole", -1e-6)

        def add_new_solid_edge_fillet_with_constant_radius(self, ref, prop, r):
            return self._feat("EdgeFillet", -1e-7)

        def add_new_chamfer(self, ref, prop, mode, orient, l1, l2):
            return self._feat("Chamfer", -1e-7)

    class Shapes:
        @property
        def count(self):
            return len(world.features)

        def item(self, i):
            return world.features[i - 1]

    class Part(_Obj):
        def __init__(self):
            super().__init__(world, "Part1")
            object.__setattr__(self, "shape_factory", SF())
            body = _Obj(world, "PartBody")
            object.__setattr__(body, "shapes", Shapes())
            object.__setattr__(self, "main_body", body)

    class Doc(_Obj):
        def __init__(self, com):
            super().__init__(world, "Part1.CATPart")
            object.__setattr__(self, "part", Part())
            object.__setattr__(self, "selection", Selection())

        def spa_workbench(self):
            ns = types.SimpleNamespace(get_measurable=Measurable)
            return ns

    pyc = types.ModuleType("pycatia")
    pyc.catia = lambda: _Obj(world, "CATIA")
    pd = types.ModuleType("pycatia.mec_mod_interfaces.part_document")
    pd.PartDocument = Doc
    monkeypatch.setitem(sys.modules, "pycatia", pyc)
    monkeypatch.setitem(sys.modules, "pycatia.mec_mod_interfaces", types.ModuleType("x"))
    monkeypatch.setitem(sys.modules, "pycatia.mec_mod_interfaces.part_document", pd)


@pytest.mark.parametrize("features", [
    [],
    [{"type": "fillet", "radius": 4, "edges": "vertical"},
     {"type": "pocket", "shape": "rect", "length": 40, "width": 20, "depth": 5},
     {"type": "hole", "diameter": 6, "depth": None, "pattern": {"kind": "corners", "edge_offset": 10}},
     {"type": "boss", "shape": "circle", "diameter": 10, "height": 5, "x": 30, "y": 0}],
    [{"type": "chamfer", "distance": 1, "edges": "all"}, {"type": "pocket", "shape": "circle", "diameter": 8, "depth": None, "x": -30}],
])
def test_generated_catia_script_runs_against_fake(monkeypatch, capsys, features):
    world = World()
    _install_fake_pycatia(monkeypatch, world)
    spec = parse_spec({"base": {"type": "box", "length": 100, "width": 60, "height": 20}, "features": features})
    code = generate(spec)
    exec(compile(code, "model_catia.py", "exec"), {"__name__": "__fake__"})
    line = [l for l in capsys.readouterr().out.splitlines() if l.startswith("P2C_RESULT:")][-1]
    res = json.loads(line[len("P2C_RESULT:"):])
    assert res["ok"]
    m = res["measurements"]
    assert m["feature_count"] == 1 + sum(len(f.get("positions") or [0] * 4) if f["type"] == "hole" else 1 for f in features)
    assert m["volume"] > 0 and len(m["bbox"]) == 6
    assert not [l for l in m["log"] if "FAILED" in l]
