"""Code templates: PartSpec -> readable CadQuery script.

Feature order is fixed so edge selection stays unambiguous:
  base pad -> fillets/chamfers on base edges -> bosses -> pockets -> holes
"""
from __future__ import annotations

from collections import defaultdict

from ..spec import PartSpec, top_z, total_height

_EDGE_SEL = {"vertical": '"|Z"', "top": '">Z"', "all": None}


def _n(v: float) -> str:
    return f"{v:g}"


def generate(spec: PartSpec) -> str:
    b = spec.base
    H = b.height
    L = ["import cadquery as cq", ""]
    if b.type == "box":
        L.append(f"# base: box {_n(b.length)} x {_n(b.width)} x {_n(H)}")
        L.append(f"result = cq.Workplane(\"XY\").box({_n(b.length)}, {_n(b.width)}, {_n(H)}, centered=(True, True, False))")
    else:
        L.append(f"# base: cylinder D{_n(b.diameter)} x {_n(H)}")
        L.append(f"result = cq.Workplane(\"XY\").circle({_n(b.diameter / 2)}).extrude({_n(H)})")

    for f in spec.edge_treatments:
        size = f.radius if f.type == "fillet" else f.distance
        sel = _EDGE_SEL[f.edges]
        L.append(f"# {f.type} {_n(size)} on {f.edges} edges")
        op = f"{f.type}({_n(size)})"
        L.append(f"result = result.edges({sel}).{op}" if sel else f"result = result.edges().{op}")

    for bs in spec.bosses:
        L.append(f"# boss {bs.shape} at ({_n(bs.x)}, {_n(bs.y)}), height {_n(bs.height)}")
        prof = f"rect({_n(bs.length)}, {_n(bs.width)})" if bs.shape == "rect" else f"circle({_n(bs.diameter / 2)})"
        L.append(
            f"result = result.union(cq.Workplane(\"XY\").workplane(offset={_n(H)})"
            f".center({_n(bs.x)}, {_n(bs.y)}).{prof}.extrude({_n(bs.height)}))"
        )

    for p in spec.pockets:
        depth = p.depth if p.depth is not None else H
        z0 = H - depth if p.depth is not None else -1
        ext = depth + 1 if p.depth is not None else H + 2
        prof = f"rect({_n(p.length)}, {_n(p.width)})" if p.shape == "rect" else f"circle({_n(p.diameter / 2)})"
        L.append(f"# pocket {p.shape} at ({_n(p.x)}, {_n(p.y)}), depth {'through' if p.depth is None else _n(depth)}")
        L.append(
            f"result = result.cut(cq.Workplane(\"XY\").workplane(offset={_n(z0)})"
            f".center({_n(p.x)}, {_n(p.y)}).{prof}.extrude({_n(ext)}))"
        )

    zmax = total_height(spec)
    for h in spec.holes:
        groups: dict[float, list] = defaultdict(list)
        for (x, y) in h.positions:
            groups[top_z(spec, x, y)].append((x, y))
        for zt, pts in groups.items():
            pts_s = "[" + ", ".join(f"({_n(x)}, {_n(y)})" for x, y in pts) + "]"
            if h.depth is None:
                z0, ext = -1, zmax + 2
            else:
                z0, ext = zt - h.depth, h.depth + 1
            L.append(f"# hole D{_n(h.diameter)} {'through' if h.depth is None else 'depth ' + _n(h.depth)} x{len(pts)}")
            L.append(
                f"result = result.cut(cq.Workplane(\"XY\").workplane(offset={_n(z0)})"
                f".pushPoints({pts_s}).circle({_n(h.diameter / 2)}).extrude({_n(ext)}))"
            )
    L.append("")
    return "\n".join(L)
