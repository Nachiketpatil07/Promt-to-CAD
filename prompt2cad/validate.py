"""Parameter validation: catch specs that are well-formed JSON but impossible
or ambiguous as geometry, *before* any CAD code runs.

Every message is written so it can be sent straight back to the LLM as
feedback, i.e. it says what is wrong and what a valid value would be.
"""
from __future__ import annotations

import json
import math
import re

from pydantic import ValidationError

from .geometry import (
    circle_disjoint_profile,
    circle_inside_profile,
    profile_inside_base,
    profile_inside_profile,
    profiles_disjoint,
)
from .spec import PartSpec, top_z


class SpecParseError(Exception):
    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


def extract_json(text: str) -> dict:
    """Pull the first JSON object out of an LLM reply."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fence:
        text = fence.group(1)
    start = text.find("{")
    if start < 0:
        raise SpecParseError(["the reply contained no JSON object"])
    depth = 0
    for i, ch in enumerate(text[start:], start):
        depth += ch == "{"
        depth -= ch == "}"
        if depth == 0:
            try:
                return json.loads(text[start : i + 1])
            except json.JSONDecodeError as e:
                raise SpecParseError([f"invalid JSON: {e}"]) from e
    raise SpecParseError(["the JSON object is not closed"])


def parse_spec(data: dict | str) -> PartSpec:
    if isinstance(data, str):
        data = extract_json(data)
    try:
        return PartSpec.model_validate(data)
    except ValidationError as e:
        problems = []
        for err in e.errors():
            loc = ".".join(str(p) for p in err["loc"])
            msg = f"{loc}: {err['msg']}"
            if err["type"] == "union_tag_invalid":
                msg += ". " + _tag_hint(str(err.get("ctx", {}).get("tag", "")), loc)
            problems.append(msg)
        raise SpecParseError(problems) from e


# what an LLM typically calls a feature -> how to express it in this schema
_TAG_HINTS = {
    ("cylinder", "shaft", "rod", "pin", "stud", "post", "head", "pad", "extrude", "extrusion", "protrusion"):
        'A solid added on top of the base is {"type": "boss", "shape": "circle", "diameter": d, "height": h, "x": 0, "y": 0} '
        '(or "shape": "rect" with length/width).',
    ("bore", "drill", "counterbore", "thread", "tapped_hole"):
        'A hole is {"type": "hole", "diameter": d, "depth": null or number, "positions": [[x, y]]}. Threads cannot be modelled: use the plain diameter.',
    ("cut", "slot", "recess", "groove", "cutout"):
        'Material removed from the top face is {"type": "pocket", "shape": "rect" or "circle", ..., "depth": number or null}.',
    ("round", "rounding", "radius"): 'Use {"type": "fillet", "radius": r, "edges": "vertical" | "top" | "all"}.',
    ("bevel",): 'Use {"type": "chamfer", "distance": c, "edges": "vertical" | "top" | "all"}.',
}


def _tag_hint(tag: str, loc: str) -> str:
    t = tag.lower()
    if loc.startswith("base"):
        return 'The base must be {"type": "box", ...} or {"type": "cylinder", "diameter": d, "height": h}.'
    for names, hint in _TAG_HINTS.items():
        if t in names or any(n in t for n in names):
            return hint
    return ("Allowed feature types are hole, pocket, boss, fillet and chamfer. If the request needs something else, "
            "leave it out and model the rest.")


def _base_dims(spec: PartSpec) -> str:
    b = spec.base
    if b.type == "box":
        return f"box {b.length} x {b.width} x {b.height} (x in [-{b.length/2}, {b.length/2}], y in [-{b.width/2}, {b.width/2}])"
    return f"cylinder D{b.diameter} x {b.height} (radius {b.diameter/2})"


def validate_spec(spec: PartSpec) -> list[str]:
    """Return a list of problems; an empty list means the spec is buildable."""
    errs: list[str] = []
    base = spec.base
    H = base.height

    # -------- edge treatments -------------------------------------------
    seen_edges: dict[str, str] = {}
    for f in spec.edge_treatments:
        size = f.radius if f.type == "fillet" else f.distance
        label = f"{f.type} {size} on {f.edges} edges"
        if base.type == "cylinder" and f.edges == "vertical":
            errs.append(f"{label}: a cylinder has no vertical edges; use edges='top' (or 'all' for top and bottom)")
            continue
        if base.type == "box":
            limit = {
                "vertical": min(base.length, base.width) / 2,
                "top": min(H, base.length / 2, base.width / 2),
                "all": min(base.length, base.width, H) / 2,
            }[f.edges]
        else:
            R = base.diameter / 2
            limit = {"top": min(H, R), "all": min(H / 2, R)}[f.edges]
        if size >= limit - 1e-9:
            errs.append(f"{label}: size must be smaller than {limit:g} for {_base_dims(spec)}")
        for key in (["vertical", "top"] if f.edges == "all" else [f.edges]):
            if key in seen_edges:
                errs.append(f"{label}: these edges already have a {seen_edges[key]}; use one edge treatment per edge set")
            seen_edges[key] = f.type
        if f.edges == "all" and len(spec.edge_treatments) > 1:
            errs.append(f"{label}: 'all' edges cannot be combined with another fillet/chamfer")

    # -------- bosses -----------------------------------------------------
    for i, b in enumerate(spec.bosses):
        if not profile_inside_base(b, base):
            errs.append(f"boss #{i+1} at ({b.x}, {b.y}) does not fit on the top face of the {_base_dims(spec)}")
            b_w = b.diameter if b.shape == "circle" else max(b.length, b.width)
            base_w = base.diameter if base.type == "cylinder" else max(base.length, base.width)
            if b_w > base_w:
                errs.append(
                    "The boss is wider than the base. The wider part must be the base: model the part upside down "
                    "(e.g. for a bolt, the head is the cylinder base and the shaft is a narrower circular boss on top)."
                )
        same = (
            b.shape == "circle" and base.type == "cylinder" and abs(b.diameter - base.diameter) < 1e-6
        ) or (
            b.shape == "rect" and base.type == "box"
            and abs(b.length - base.length) < 1e-6 and abs(b.width - base.width) < 1e-6
        )
        if same:
            errs.append(
                f"boss #{i+1} has exactly the same outline as the base, so it only makes the base taller. "
                "For a stepped part (e.g. bolt head + shaft) the base is the wider part and the boss must be "
                "narrower; otherwise drop the boss and increase the base height."
            )
        for j, other in enumerate(spec.bosses[:i]):
            if not profiles_disjoint(b, other):
                errs.append(f"boss #{i+1} overlaps boss #{j+1}")

    # -------- pockets ----------------------------------------------------
    for i, p in enumerate(spec.pockets):
        name = f"pocket #{i+1} at ({p.x}, {p.y})"
        if not profile_inside_base(p, base):
            errs.append(f"{name} does not fit inside the top face of the {_base_dims(spec)}")
        if p.depth is not None and p.depth >= H - 1e-9:
            errs.append(f"{name}: depth {p.depth} reaches the base height {H}; use depth=null for a through pocket or a smaller depth")
        for b in spec.bosses:
            if not profiles_disjoint(p, b):
                errs.append(f"{name} overlaps a boss; move it or drop one of them")
        for j, other in enumerate(spec.pockets[:i]):
            if not profiles_disjoint(p, other):
                errs.append(f"{name} overlaps pocket #{j+1}")

    # -------- holes ------------------------------------------------------
    all_circles: list[tuple[float, float, float, str]] = []
    for i, h in enumerate(spec.holes):
        r = h.diameter / 2
        for (x, y) in h.positions:
            name = f"hole D{h.diameter} at ({x}, {y})"
            inside = (
                abs(x) + r < base.length / 2 and abs(y) + r < base.width / 2
                if base.type == "box"
                else math.hypot(x, y) + r < base.diameter / 2
            )
            if not inside:
                errs.append(f"{name} breaks out of the {_base_dims(spec)}")
                errs.append(
                    "Tip: let the program compute hole positions - "
                    'corner holes N mm in from the edges: "pattern": {"kind": "corners", "edge_offset": N}; '
                    'bolt circle: "pattern": {"kind": "circle", "pcd": D, "count": n}; '
                    'one hole N mm from the left end: "positions": [{"from_left": N, "y": 0}]'
                )
            zt = top_z(spec, x, y)
            if h.depth is not None and h.depth >= zt - 1e-9:
                errs.append(f"{name}: depth {h.depth} >= material height {zt:g} at that point; use depth=null for a through hole")
            for b in spec.bosses:
                if not circle_inside_profile(x, y, r, b) and not circle_disjoint_profile(x, y, r, b):
                    errs.append(f"{name} straddles the edge of a boss; put it fully inside or outside the boss")
            for p in spec.pockets:
                if not circle_inside_profile(x, y, r, p) and not circle_disjoint_profile(x, y, r, p):
                    errs.append(f"{name} straddles the edge of a pocket; put it fully inside or outside the pocket")
                if circle_inside_profile(x, y, r, p) and h.depth is not None and p.depth is not None and h.depth <= p.depth:
                    errs.append(f"{name} is inside a pocket {p.depth} deep but is only {h.depth} deep (depth is measured from the top face)")
            for (ox, oy, orr, oname) in all_circles:
                if math.hypot(x - ox, y - oy) < r + orr - 1e-9:
                    errs.append(f"{name} overlaps {oname}")
            all_circles.append((x, y, r, name))

    # -------- pocket inside boss is not supported -----------------------
    for p in spec.pockets:
        for b in spec.bosses:
            if profile_inside_profile(p, b):
                errs.append("a pocket inside a boss is not supported; describe the boss and pocket separately")

    # de-duplicate, keep order
    return list(dict.fromkeys(errs))
