"""Rule-based NLP: pull dimensions (normalised to mm), counts and feature
intent out of the raw prompt, independently of the LLM.

The result is used to cross-check the LLM's spec: a dimension mentioned in
the prompt that appears nowhere in the spec, or a feature word with no
matching feature, is fed back to the LLM.
"""
from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass, field

UNITS_MM = {
    "mm": 1.0, "millimeter": 1.0, "millimeters": 1.0, "millimetre": 1.0, "millimetres": 1.0,
    "cm": 10.0, "centimeter": 10.0, "centimeters": 10.0, "centimetre": 10.0, "centimetres": 10.0,
    "m": 1000.0, "meter": 1000.0, "meters": 1000.0, "metre": 1000.0, "metres": 1000.0,
    "in": 25.4, "inch": 25.4, "inches": 25.4, '"': 25.4,
}
_UNIT_RE = "|".join(sorted((re.escape(u) for u in UNITS_MM), key=len, reverse=True))
_NUM_RE = re.compile(
    rf"(?<![\w.])(-?\d+(?:\.\d+)?)(?:\s*({_UNIT_RE})(?![a-z]))?", re.I
)
COUNT_NOUNS = r"(?:holes?|bores?|pockets?|bosses|boss|rows?|columns?|edges?|corners?|slots?|times)"
NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "twelve": 12,
}

FEATURE_WORDS = {
    "hole": r"\b(hole|holes|bore|bored|drill|drilled|through[- ]hole)\b",
    "pocket": r"\b(pocket|pockets|recess|recessed|cavity|cut-?out)\b",
    "boss": r"\b(boss|bosses|stud|post|raised)\b",
    "fillet": r"\b(fillet|fillets|filleted|rounded|round(?:ed)? (?:off|corners|edges))\b",
    "chamfer": r"\b(chamfer|chamfers|chamfered|bevel|bevelled|beveled)\b",
}
# things the spec cannot express: the LLM is told to leave them out, the user is told why
UNSUPPORTED = {
    "threads": r"\b(thread|threads|threaded|tapped|tap|pitch|m\d+\b)",
    "gear teeth": r"\b(gear|gears|teeth|tooth|spline|splines)\b",
    "springs / helixes": r"\b(spring|springs|helix|helical|coil)\b",
    "text / engraving": r"\b(text|engrave|engraved|engraving|lettering|logo)\b",
    "knurling": r"\b(knurl|knurled|knurling)\b",
    "sweeps / lofts": r"\b(sweep|swept|loft|lofted)\b",
    "features on side faces": r"\b(side face|on the side|cross[- ]hole|radial hole|from the side)\b",
}
_UNSUPPORTED_RE = "|".join(f"(?:{v})" for v in UNSUPPORTED.values())

BASE_WORDS = {
    "cylinder": r"\b(cylinder|cylindrical (?:part|block|base)|disc|disk|puck|flange|rod|shaft|round bar)\b",
    "box": r"\b(block|plate|bar|cube|box|brick|slab|cuboid)\b",
}


@dataclass
class Extraction:
    dimensions_mm: list[float] = field(default_factory=list)
    counts: list[int] = field(default_factory=list)
    hole_counts: list[int] = field(default_factory=list)
    features: set[str] = field(default_factory=set)
    unsupported: list[str] = field(default_factory=list)
    base: str | None = None
    default_unit: str = "mm"

    def as_dict(self):
        return {
            "dimensions_mm": self.dimensions_mm,
            "counts": self.counts,
            "hole_counts": self.hole_counts,
            "features": sorted(self.features),
            "unsupported": self.unsupported,
            "base": self.base,
            "default_unit": self.default_unit,
        }


def extract(prompt: str) -> Extraction:
    text = prompt.replace("×", "x").replace("Ø", "diameter ")
    out = Extraction()

    matches = list(_NUM_RE.finditer(text))
    explicit = [m.group(2).lower() for m in matches if m.group(2)]
    if explicit:
        # the unit used most often applies to bare numbers ("100 x 60 x 20 mm")
        out.default_unit = max(set(explicit), key=explicit.count)

    for m in matches:
        value = float(m.group(1))
        unit = (m.group(2) or "").lower()
        after = text[m.end(): m.end() + 30].lower()
        # "4 holes", "3 columns": counts, not dimensions
        if not unit and re.match(rf"\s*(?:\w+\s+){{0,2}}{COUNT_NOUNS}\b", after) and value == int(value) and value < 20:
            # but "10 mm holes" has a unit, and "8 holes" has not
            if not re.match(r"\s*(mm|cm|m|in)\b", after):
                out.counts.append(int(value))
                continue
        if value == 0:
            continue
        # "1 mm threads", "M10 thread": dimensions of features we cannot model
        if re.match(rf"\s*(?:\w+\s+){{0,1}}(?:{_UNSUPPORTED_RE})", after, re.I):
            continue
        scale = UNITS_MM.get(unit or out.default_unit, 1.0)
        out.dimensions_mm.append(round(abs(value) * scale, 4))

    for word, n in NUMBER_WORDS.items():
        if re.search(rf"\b{word}\b", text, re.I):
            out.counts.append(n)

    # explicit hole counts: "four 10 mm through holes", "6 holes", "3 columns and 2 rows"
    num = r"(\d+|" + "|".join(NUMBER_WORDS) + r")"
    for m in re.finditer(rf"\b{num}\s+(?:[\d.]+\s*(?:mm|cm|in|inch)?\s+)?(?:[a-z-]+\s+){{0,2}}(?:holes|bores)\b", text, re.I):
        w = m.group(1).lower()
        out.hole_counts.append(int(w) if w.isdigit() else NUMBER_WORDS[w])
    grid = re.search(rf"\b{num}\s+columns?\s+(?:and|by|x)\s+{num}\s+rows?", text, re.I) or re.search(
        rf"\b{num}\s+rows?\s+(?:and|by|x)\s+{num}\s+columns?", text, re.I
    )
    if grid and "hole" in text.lower():
        a, b = (int(g) if g.isdigit() else NUMBER_WORDS[g.lower()] for g in grid.groups())
        out.hole_counts.append(a * b)

    low = text.lower()
    for name, pat in UNSUPPORTED.items():
        if re.search(pat, low):
            out.unsupported.append(name)
    for feat, pat in FEATURE_WORDS.items():
        if re.search(pat, low):
            out.features.add(feat)
    for base, pat in BASE_WORDS.items():
        if re.search(pat, low):
            out.base = base
            break
    return out


# ---------------------------------------------------------------------------
# cross-check against a spec
# ---------------------------------------------------------------------------

def _spec_values(spec) -> set[float]:
    """Every number a prompt dimension could legitimately correspond to."""
    vals: set[float] = set()
    b = spec.base
    base_vals = [b.height] + ([b.length, b.width] if b.type == "box" else [b.diameter])
    vals.update(base_vals)
    half = [b.length / 2, b.width / 2] if b.type == "box" else [b.diameter / 2]
    positions: list[tuple[float, float]] = []

    for f in spec.features:
        d = f.model_dump()
        for k, v in d.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in ("x", "y"):
                vals.add(float(v))
        if f.type in ("pocket", "boss"):
            positions.append((f.x, f.y))
            if f.type == "boss":
                vals.add(b.height + f.height)  # overall height
        if f.type == "hole":
            positions.extend(f.positions)

    for x, y in positions:
        vals.update({abs(x), abs(y), math.hypot(x, y)})
        for h in half:  # "15 mm from the edge"
            vals.update({h - abs(x), h - abs(y)})
    for (x1, y1), (x2, y2) in itertools.combinations(positions, 2):  # spacing
        vals.update({abs(x1 - x2), abs(y1 - y2), math.hypot(x1 - x2, y1 - y2)})

    derived = set()
    for v in vals:
        derived.update({v, v * 2, v / 2})  # radius <-> diameter, PCD <-> radius
    return {round(v, 3) for v in derived if v > 0}


def cross_check(extraction: Extraction, spec) -> list[str]:
    """Soft consistency check between the raw prompt and the LLM's spec."""
    issues: list[str] = []
    vals = _spec_values(spec)
    for d in dict.fromkeys(extraction.dimensions_mm):
        if not any(abs(d - v) <= max(0.01, 1e-4 * d) for v in vals):
            issues.append(f"the prompt mentions {d:g} mm but no value in the spec corresponds to it")

    spec_feats = {f.type for f in spec.features}
    for feat in sorted(extraction.features - spec_feats):
        issues.append(f"the prompt mentions a {feat} but the spec has no '{feat}' feature")
    if extraction.base and extraction.base != spec.base.type:
        issues.append(f"the prompt describes a {extraction.base}-shaped base but the spec uses '{spec.base.type}'")
    n_holes = sum(len(h.positions) for h in spec.holes)
    wanted = extraction.hole_counts
    if wanted and n_holes:
        # "six holes on a PCD" + a centre bore = 7 positions, so also accept sum + extras
        if sum(wanted) != n_holes and not any(w == n_holes for w in wanted) and sum(wanted) + 1 != n_holes:
            issues.append(f"the prompt asks for {' + '.join(map(str, wanted))} holes but the spec has {n_holes} hole positions")
    return issues
