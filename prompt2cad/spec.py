"""Part specification: the structured intent an LLM extracts from a prompt.

Coordinate convention (shared by every backend and every prompt):
  * units are millimetres
  * the base solid sits on the XY plane, centred on the origin, bottom at z = 0
  * box: length along X, width along Y, height along Z
  * feature positions (x, y) are measured from the part centre, seen from above
  * holes, pockets and bosses act on the top face of the base
  * fillets / chamfers act on the edges of the base solid
"""
from __future__ import annotations

from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BoxBase(_Strict):
    type: Literal["box"]
    length: float = Field(gt=0, description="size along X")
    width: float = Field(gt=0, description="size along Y")
    height: float = Field(gt=0, description="size along Z")


class CylinderBase(_Strict):
    type: Literal["cylinder"]
    diameter: float = Field(gt=0)
    height: float = Field(gt=0)


Base = Annotated[Union[BoxBase, CylinderBase], Field(discriminator="type")]


class _Profile(_Strict):
    """A rectangle or circle placed at (x, y) on the top face."""

    shape: Literal["rect", "circle"]
    length: Optional[float] = Field(default=None, gt=0)
    width: Optional[float] = Field(default=None, gt=0)
    diameter: Optional[float] = Field(default=None, gt=0)
    x: float = 0.0
    y: float = 0.0

    @model_validator(mode="after")
    def _dims_match_shape(self):
        if self.shape == "rect" and (self.length is None or self.width is None):
            raise ValueError("a rect profile needs 'length' and 'width'")
        if self.shape == "circle" and self.diameter is None:
            raise ValueError("a circle profile needs 'diameter'")
        return self

    def area(self) -> float:
        import math

        if self.shape == "rect":
            return self.length * self.width
        return math.pi * (self.diameter / 2) ** 2


class Pocket(_Profile):
    type: Literal["pocket"]
    depth: Optional[float] = Field(default=None, gt=0, description="null = through all")


class Boss(_Profile):
    type: Literal["boss"]
    height: float = Field(gt=0)


class EdgePos(_Strict):
    """A position given relative to the part edges, e.g. 40 mm from the left end."""

    x: Optional[float] = None
    y: Optional[float] = None
    from_left: Optional[float] = Field(default=None, gt=0)
    from_right: Optional[float] = Field(default=None, gt=0)
    from_front: Optional[float] = Field(default=None, gt=0)
    from_back: Optional[float] = Field(default=None, gt=0)


class HolePattern(_Strict):
    """Common hole layouts; coordinates are computed by code, not by the LLM."""

    kind: Literal["corners", "circle", "grid"]
    edge_offset: Optional[float] = Field(default=None, gt=0, description="corners: distance from both edges")
    pcd: Optional[float] = Field(default=None, gt=0, description="circle: pitch circle diameter")
    count: Optional[int] = Field(default=None, ge=1, description="circle: number of holes")
    start_angle: float = 0.0
    nx: Optional[int] = Field(default=None, ge=1)
    ny: Optional[int] = Field(default=None, ge=1)
    dx: Optional[float] = Field(default=None, ge=0)
    dy: Optional[float] = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _complete(self):
        need = {"corners": ["edge_offset"], "circle": ["pcd", "count"], "grid": ["nx", "ny", "dx", "dy"]}[self.kind]
        missing = [k for k in need if getattr(self, k) is None]
        if missing:
            raise ValueError(f"a '{self.kind}' pattern needs {missing}")
        return self


class Hole(_Strict):
    type: Literal["hole"]
    diameter: float = Field(gt=0)
    depth: Optional[float] = Field(
        default=None, gt=0, description="from the top face; null = through all"
    )
    positions: list[Union[tuple[float, float], EdgePos]] = Field(default_factory=list)
    pattern: Optional[HolePattern] = None

    @model_validator(mode="after")
    def _has_location(self):
        if not self.positions and self.pattern is None:
            raise ValueError("a hole needs 'positions' or a 'pattern'")
        return self


EdgeSet = Literal["vertical", "top", "all"]


class Fillet(_Strict):
    type: Literal["fillet"]
    radius: float = Field(gt=0)
    edges: EdgeSet


class Chamfer(_Strict):
    type: Literal["chamfer"]
    distance: float = Field(gt=0)
    edges: EdgeSet


Feature = Annotated[
    Union[Hole, Pocket, Boss, Fillet, Chamfer], Field(discriminator="type")
]


class PartSpec(_Strict):
    units: Literal["mm"] = "mm"
    base: Base
    features: list[Feature] = Field(default_factory=list)

    @model_validator(mode="after")
    def _resolve_positions(self):
        """Turn patterns and edge-relative positions into absolute (x, y)."""
        import math

        b = self.base
        hx = b.length / 2 if b.type == "box" else b.diameter / 2
        hy = b.width / 2 if b.type == "box" else b.diameter / 2

        def one(p) -> tuple[float, float]:
            if not isinstance(p, EdgePos):
                return (float(p[0]), float(p[1]))
            xs = [v for v in (p.x, None if p.from_left is None else -hx + p.from_left,
                              None if p.from_right is None else hx - p.from_right) if v is not None]
            ys = [v for v in (p.y, None if p.from_front is None else -hy + p.from_front,
                              None if p.from_back is None else hy - p.from_back) if v is not None]
            if len(xs) > 1 or len(ys) > 1:
                raise ValueError("a position may give x OR from_left OR from_right (and y OR from_front OR from_back)")
            return (xs[0] if xs else 0.0, ys[0] if ys else 0.0)

        for h in self.features:
            if h.type != "hole":
                continue
            pts = [one(p) for p in h.positions]
            pat = h.pattern
            if pat is not None:
                if pat.kind == "corners":
                    if b.type != "box":
                        raise ValueError("a 'corners' hole pattern needs a box base; use a 'circle' pattern on a cylinder")
                    ex, ey = hx - pat.edge_offset, hy - pat.edge_offset
                    pts += [(-ex, -ey), (ex, -ey), (ex, ey), (-ex, ey)]
                elif pat.kind == "circle":
                    r = pat.pcd / 2
                    for k in range(pat.count):
                        a = math.radians(pat.start_angle + 360.0 * k / pat.count)
                        pts.append((round(r * math.cos(a), 6) + 0.0, round(r * math.sin(a), 6) + 0.0))
                else:
                    for j in range(pat.ny):
                        for i in range(pat.nx):
                            pts.append(((i - (pat.nx - 1) / 2) * pat.dx, (j - (pat.ny - 1) / 2) * pat.dy))
            h.positions = pts
            h.pattern = None
        return self

    # ---- convenience accessors used by templates / checks -------------
    def of_type(self, *types: str) -> list:
        return [f for f in self.features if f.type in types]

    @property
    def edge_treatments(self) -> list:
        return self.of_type("fillet", "chamfer")

    @property
    def bosses(self) -> list[Boss]:
        return self.of_type("boss")

    @property
    def pockets(self) -> list[Pocket]:
        return self.of_type("pocket")

    @property
    def holes(self) -> list[Hole]:
        return self.of_type("hole")


def top_z(spec: PartSpec, x: float, y: float) -> float:
    """Height of the top surface at (x, y): base top, or a boss top above it."""
    from .geometry import point_in_profile

    z = spec.base.height
    for b in spec.bosses:
        if point_in_profile(x, y, b):
            z = max(z, spec.base.height + b.height)
    return z


def total_height(spec: PartSpec) -> float:
    return spec.base.height + max((b.height for b in spec.bosses), default=0.0)


def json_schema_hint() -> str:
    """Compact human-readable schema, used inside LLM prompts."""
    return """{
  "base": {"type": "box", "length": L, "width": W, "height": H}
        | {"type": "cylinder", "diameter": D, "height": H},
  "features": [ zero or more of:
    {"type": "hole", "diameter": d, "depth": number | null, "positions": [[x, y], ...]},
    {"type": "hole", "diameter": d, "depth": null, "positions": [{"from_left": a, "y": 0}]},
    {"type": "hole", "diameter": d, "depth": null, "pattern": {"kind": "corners", "edge_offset": e}},
    {"type": "hole", "diameter": d, "depth": null, "pattern": {"kind": "circle", "pcd": D, "count": n}},
    {"type": "hole", "diameter": d, "depth": null, "pattern": {"kind": "grid", "nx": columns, "ny": rows, "dx": spacing_x, "dy": spacing_y}},
    {"type": "pocket", "shape": "rect", "length": l, "width": w, "depth": number | null, "x": x, "y": y},
    {"type": "pocket", "shape": "circle", "diameter": d, "depth": number | null, "x": x, "y": y},
    {"type": "boss", "shape": "rect", "length": l, "width": w, "height": h, "x": x, "y": y},
    {"type": "boss", "shape": "circle", "diameter": d, "height": h, "x": x, "y": y},
    {"type": "fillet", "radius": r, "edges": "vertical" | "top" | "all"},
    {"type": "chamfer", "distance": c, "edges": "vertical" | "top" | "all"}
  ]
}"""
