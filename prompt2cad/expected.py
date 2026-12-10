"""Analytic expected geometry for a PartSpec.

These numbers are computed from the spec with closed-form formulas, *not*
with a CAD kernel, so they are an independent reference for checking what a
CAD backend (CATIA or CadQuery) actually built.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from .geometry import circle_inside_profile
from .spec import PartSpec, top_z, total_height

# cross-section of the material removed by a fillet of radius r on a 90° edge
_FILLET_AREA = 1 - math.pi / 4                     # * r^2
_FILLET_CENTROID = (5 / 6 - math.pi / 4) / _FILLET_AREA  # * r, distance from the sharp corner
_FILLET_MITRE = 5 / 3 - math.pi / 2                # * r^3, overlap of two edge fillets at a mitred corner


@dataclass
class Expected:
    volume: float
    bbox: tuple[float, float, float, float, float, float]  # xmin, xmax, ymin, ymax, zmin, zmax
    com_xy: tuple[float, float]
    feature_count: int
    volume_rel_tol: float

    def as_dict(self):
        return asdict(self)


def _edge_removed(spec: PartSpec) -> tuple[float, bool]:
    """Volume removed by fillets/chamfers on the base. Returns (volume, approximate?)."""
    b = spec.base
    H = b.height
    removed, approx = 0.0, False
    sets = {f.edges for f in spec.edge_treatments}
    if {"vertical", "top"} <= sets:
        approx = True  # the two edge sets interact at the corners

    for f in spec.edge_treatments:
        s = f.radius if f.type == "fillet" else f.distance
        if b.type == "box":
            L, W = b.length, b.width
            if f.edges == "vertical":
                a = _FILLET_AREA * s * s if f.type == "fillet" else s * s / 2
                removed += 4 * a * H
            elif f.edges == "top":
                if f.type == "fillet":
                    removed += _FILLET_AREA * s * s * 2 * (L + W) - 4 * _FILLET_MITRE * s**3
                else:
                    removed += s * s / 2 * 2 * (L + W) - 4 * s**3 / 3
            else:  # all
                if f.type == "fillet":
                    a, bb, c = L - 2 * s, W - 2 * s, H - 2 * s
                    rounded = (
                        a * bb * c
                        + 2 * s * (a * bb + bb * c + c * a)
                        + math.pi * s * s * (a + bb + c)
                        + 4 / 3 * math.pi * s**3
                    )
                    removed += L * W * H - rounded
                else:
                    removed += s * s / 2 * 4 * (L + W + H) - 8 * s**3
                    approx = True
        else:
            R = b.diameter / 2
            if f.type == "fillet":
                ring = _FILLET_AREA * s * s * 2 * math.pi * (R - _FILLET_CENTROID * s)
            else:
                ring = s * s / 2 * 2 * math.pi * (R - s / 3)
            removed += ring * (2 if f.edges == "all" else 1)
    return removed, approx


def expected_for(spec: PartSpec) -> Expected:
    b = spec.base
    H = b.height
    base_vol = b.length * b.width * H if b.type == "box" else math.pi * (b.diameter / 2) ** 2 * H

    edge_vol, approx = _edge_removed(spec)
    vol = base_vol - edge_vol
    mx = my = 0.0  # first moments in x / y

    for boss in spec.bosses:
        v = boss.area() * boss.height
        vol += v
        mx += v * boss.x
        my += v * boss.y

    for p in spec.pockets:
        v = p.area() * (p.depth if p.depth is not None else H)
        vol -= v
        mx -= v * p.x
        my -= v * p.y

    for h in spec.holes:
        r = h.diameter / 2
        for (x, y) in h.positions:
            zt = top_z(spec, x, y)
            depth = zt if h.depth is None else h.depth
            # material already removed by a pocket the hole sits in
            for p in spec.pockets:
                if circle_inside_profile(x, y, r, p):
                    depth -= p.depth if p.depth is not None else H
            depth = max(depth, 0.0)
            v = math.pi * r * r * depth
            vol -= v
            mx -= v * x
            my -= v * y

    if b.type == "box":
        hx, hy = b.length / 2, b.width / 2
    else:
        hx = hy = b.diameter / 2
    bbox = (-hx, hx, -hy, hy, 0.0, total_height(spec))

    count = (
        1
        + len(spec.edge_treatments)
        + len(spec.bosses)
        + len(spec.pockets)
        + sum(len(h.positions) for h in spec.holes)
    )
    return Expected(
        volume=vol,
        bbox=bbox,
        com_xy=(mx / vol, my / vol) if vol > 0 else (0.0, 0.0),
        feature_count=count,
        volume_rel_tol=0.02 if approx else 0.003,
    )
