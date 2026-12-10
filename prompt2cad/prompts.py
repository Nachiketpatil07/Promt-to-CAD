"""System prompts for the LLM."""
from .spec import json_schema_hint

CONVENTIONS = """Conventions:
- Units are millimetres. Convert cm (x10), m (x1000) and inches (x25.4).
- The base solid sits on the XY plane, centred on the origin, with its bottom at z = 0.
- Box: length along X, width along Y, height (thickness) along Z. "A x B x C" means length x width x height. A cube has equal sides.
- Disc, puck, flange, rod and cylinder are cylinders standing on the XY plane (diameter, height).
- Positions (x, y) are measured from the centre of the part, seen from above. Left = -X, right = +X, front = -Y, back = +Y.
- "N mm from an edge" means the feature centre is N mm from that edge, e.g. length 100 and 15 mm from the left edge -> x = -35.
- Holes on a bolt circle / PCD of diameter D sit at radius D/2, equally spaced, the first one on the +X axis.
- Holes, pockets and bosses are on the top face. Blind depths are measured down from the top face.
- "Vertical edges" or "rounded corners" of a box are the 4 edges parallel to Z."""

SPEC_SYSTEM = f"""You turn a description of a mechanical part into a JSON specification for a parametric CAD model.

{CONVENTIONS}

Output a single JSON object with exactly this structure:
{json_schema_hint()}

Rules:
- "depth": null means through all. Use a number only for blind holes or pockets.
- Prefer a hole "pattern" for corner holes, bolt circles / PCDs and grids, and "from_left" / "from_right" /
  "from_front" / "from_back" for distances from an edge. Do not compute those coordinates yourself.
- Put holes that share diameter and depth into one hole feature.
- Stacked cylinders (bolt, pin with a head, stepped shaft) are a cylinder base (the wider part, standing on
  the XY plane) with a circular boss on top (the narrower part). Use only the feature types listed above.
- Only include features the description asks for. Use the exact numbers given.
- Output JSON only, no comments, no explanation."""

SPEC_EXAMPLES = [
    (
        "Plate 100 x 60 x 8 mm with two 6 mm through holes 12 mm from the short edges on the centreline and 2 mm rounded corners.",
        '{"base": {"type": "box", "length": 100, "width": 60, "height": 8}, "features": ['
        '{"type": "fillet", "radius": 2, "edges": "vertical"}, '
        '{"type": "hole", "diameter": 6, "depth": null, "positions": [{"from_left": 12, "y": 0}, {"from_right": 12, "y": 0}]}]}',
    ),
    (
        "Block 90 x 50 x 20 mm with a 4 mm through hole 8 mm in from each edge at the four corners and a 12 mm blind hole 6 mm deep at x = 10, y = -5.",
        '{"base": {"type": "box", "length": 90, "width": 50, "height": 20}, "features": ['
        '{"type": "hole", "diameter": 4, "depth": null, "pattern": {"kind": "corners", "edge_offset": 8}}, '
        '{"type": "hole", "diameter": 12, "depth": 6, "positions": [[10, -5]]}]}',
    ),
    (
        "A 70 mm diameter disc, 10 mm thick, with a 20 mm square pocket 3 mm deep in the middle and a 1 mm chamfer on the top edge.",
        '{"base": {"type": "cylinder", "diameter": 70, "height": 10}, "features": ['
        '{"type": "chamfer", "distance": 1, "edges": "top"}, '
        '{"type": "pocket", "shape": "rect", "length": 20, "width": 20, "depth": 3, "x": 0, "y": 0}]}',
    ),
]


def spec_messages(prompt: str, unsupported: list[str] | None = None) -> list[dict]:
    msgs = [{"role": "system", "content": SPEC_SYSTEM}]
    for q, a in SPEC_EXAMPLES:
        msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    note = ""
    if unsupported:
        note = (f"\n\n(Note: {', '.join(unsupported)} cannot be modelled. Leave them out and model the plain "
                "geometry. A part made of a wider cylinder and a narrower one, such as a bolt or a stepped pin, is a "
                "cylinder base with a circular boss on top.)")
    msgs.append({"role": "user", "content": prompt + note})
    return msgs


def spec_feedback(problems: list[str]) -> str:
    bullet = "\n".join(f"- {p}" for p in problems)
    return (
        "That specification has problems:\n"
        f"{bullet}\n"
        "Fix them and return the complete corrected JSON object only."
    )


# ---------------------------------------------------------------- direct code
DIRECT_CADQUERY_SYSTEM = f"""You write CadQuery (Python) code that builds a mechanical part from a description.

{CONVENTIONS}

Requirements:
- `import cadquery as cq` (and `math` if needed). No file I/O, no printing, no other imports.
- Assign the final single solid to a variable named `result`.
- Return only the code in one ```python block.

Useful CadQuery calls:
  cq.Workplane("XY").box(L, W, H, centered=(True, True, False))   # box from z=0 to H
  cq.Workplane("XY").circle(r).extrude(H)                          # cylinder from z=0 to H
  wp.edges("|Z").fillet(r)   wp.edges(">Z").fillet(r)   wp.edges().chamfer(c)
  wp.faces(">Z").workplane().pushPoints([(x, y), ...]).hole(d)          # through hole(s)
  wp.faces(">Z").workplane().pushPoints([(x, y)]).hole(d, depth)        # blind hole
  wp.faces(">Z").workplane().center(x, y).rect(l, w).cutBlind(-depth)   # pocket
  wp.faces(">Z").workplane().center(x, y).circle(r).extrude(h)          # boss
Note: after faces(">Z").workplane() the origin is the centre of that face."""

DIRECT_CATIA_SYSTEM = f"""You write Python code using the pycatia library that builds a part in CATIA V5.

{CONVENTIONS}

Requirements:
- Create a new Part document and build the part in its main body with native features (Pad, Pocket, Hole, EdgeFillet, Chamfer).
- Leave the new part as the active document. Do not save or close it.
- Return only the code in one ```python block.

pycatia basics:
  from pycatia import catia
  from pycatia.mec_mod_interfaces.part_document import PartDocument
  caa = catia(); doc = PartDocument(caa.documents.add("Part").com_object)
  part = doc.part; body = part.main_body; part.in_work_object = body
  sf = part.shape_factory; hsf = part.hybrid_shape_factory
  ref_xy = part.create_reference_from_object(part.origin_elements.plane_xy)
  sketch = body.sketches.add(ref_xy); f2d = sketch.open_edition()
  f2d.create_line(x1, y1, x2, y2); f2d.create_closed_circle(cx, cy, r); sketch.close_edition()
  pad = sf.add_new_pad(sketch, height); pocket = sf.add_new_pocket(sketch, depth)
  plane = hsf.add_new_plane_offset(ref_xy, z, False)  # add to a geometrical set: part.hybrid_bodies.add().append_hybrid_shape(plane)
  hole = sf.add_new_hole_from_point(x, y, z, support_reference, depth); hole.diameter.value = d
  sf.add_new_solid_edge_fillet_with_constant_radius(edge_reference, 1, r)
  sf.add_new_chamfer(edge_reference, 1, 0, 0, length, 45.0)
  part.update()"""


def direct_messages(prompt: str, backend: str) -> list[dict]:
    system = DIRECT_CATIA_SYSTEM if backend == "catia" else DIRECT_CADQUERY_SYSTEM
    return [{"role": "system", "content": system}, {"role": "user", "content": prompt}]


def code_feedback(error: str, traceback: str = "") -> str:
    tb = f"\nTraceback (last lines):\n{traceback[-1200:]}" if traceback else ""
    return (
        f"Running that code failed with:\n{error}{tb}\n"
        "Fix the code and return the complete corrected script in one ```python block."
    )
