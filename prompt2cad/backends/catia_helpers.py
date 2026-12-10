"""pyCATIA feature templates + measurement read-back for CATIA V5.

Generated scripts (see catia_codegen.py) are a short, readable sequence of
calls into `CatiaPart`. Each feature method
  1. creates the native CATIA feature (Pad, Pocket, Hole, EdgeFillet, Chamfer),
  2. updates the part and measures the body volume through SPAWorkbench,
  3. checks the volume moved in the expected direction and, if not, tries the
     known fixes (reverse direction, alternative edge naming, pocket fallback
     for holes) before giving up.

Every attempt is logged, and `report()` prints a JSON line with volume,
bounding box, centre of mass and feature count read back from CATIA.

Needs: Windows, CATIA V5 running (or startable via COM), `pip install pycatia`.

Run `python -m prompt2cad.catia_lab smoke` on the CATIA machine first; it
exercises every method one by one against the live CATIA session.

Fillet / chamfer edges are found with Selection.Search("Topology.CGMEdge")
and classified by their end points, not by hand-built B-rep names (the
REdge name format differs between CATIA releases: face order, Cf version).
"""
from __future__ import annotations

import json
from pathlib import Path

MARK = "P2C_RESULT:"
BREP_SUFFIX = "WithTemporaryBody;WithoutBuildError;WithSelectingFeatureSupport;MFBRepVersion_CXR15"
BIG = 10000.0  # mm, distance of the bounding-box probe planes

# CATIA enum values (checked against pycatia.enumeration.enums and a live CATIA V5)
CAT_MINIMAL_FILLET_PROPAGATION = 0   # CatFilletEdgePropagation: 0 minimal, 1 tangency
CAT_MINIMAL_CHAMFER = 1              # CatChamferPropagation: 0 tangency, 1 minimal
CAT_LENGTH_ANGLE_CHAMFER = 1         # CatChamferMode: 0 two lengths, 1 length + angle
CAT_NO_REVERSE_CHAMFER = 0
CAT_SIMPLE_HOLE = 0
CAT_FLAT_BOTTOM = 0
GEOM_TOL = 1e-3  # mm, for classifying edges by their end points


def _connect_catia(attempts: int = 6, wait: float = 10.0):
    """Connect to CATIA over COM; retries while CATIA is still starting up
    (CoCreateInstance then fails with 'server execution failed')."""
    import time

    from pycatia import catia

    for i in range(attempts):
        try:
            return catia()
        except Exception:
            if i == attempts - 1:
                raise
            time.sleep(wait)


class CatiaPart:
    def __init__(self, visible: bool = True):
        from pycatia.mec_mod_interfaces.part_document import PartDocument

        self.caa = _connect_catia()
        try:
            self.caa.visible = visible
        except Exception:
            pass
        self.doc = PartDocument(self.caa.documents.add("Part").com_object)
        self.part = self.doc.part
        self.body = self.part.main_body
        self.sf = self.part.shape_factory
        self.hsf = self.part.hybrid_shape_factory
        self._gs = None
        self._planes: dict[float, object] = {}
        self.base_pad = None
        self.base_sketch = None
        self.base_kind = None
        self.log: list[str] = []
        self.part.in_work_object = self.body

    # ------------------------------------------------------------ helpers
    def _construction_set(self):
        if self._gs is None:
            self._gs = self.part.hybrid_bodies.add()
            self._gs.name = "P2C_Construction"
        return self._gs

    def plane_at(self, z: float):
        """Reference to a plane parallel to XY at height z (created once)."""
        key = round(z, 6)
        if key in self._planes:
            return self._planes[key]
        xy = self.part.origin_elements.plane_xy
        if abs(z) < 1e-9:
            ref = self.part.create_reference_from_object(xy)
        else:
            plane = self.hsf.add_new_plane_offset(
                self.part.create_reference_from_object(xy), abs(z), z < 0
            )
            self._construction_set().append_hybrid_shape(plane)
            self.part.in_work_object = self.body
            self.part.update_object(plane)
            ref = self.part.create_reference_from_object(plane)
        self._planes[key] = ref
        return ref

    def _sketch(self, z: float):
        self.part.in_work_object = self.body
        return self.body.sketches.add(self.plane_at(z))

    def rect_sketch(self, z, cx, cy, length, width):
        sk = self._sketch(z)
        f2d = sk.open_edition()
        x0, x1 = cx - length / 2, cx + length / 2
        y0, y1 = cy - width / 2, cy + width / 2
        pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        # lines first so their BRep ids in the sketch are 1..4 (used for edge naming)
        lines = [f2d.create_line(*pts[i], *pts[(i + 1) % 4]) for i in range(4)]
        points = [f2d.create_point(*p) for p in pts]
        for i, ln in enumerate(lines):
            try:
                ln.start_point = points[i]
                ln.end_point = points[(i + 1) % 4]
            except Exception as e:  # coincident endpoints still form a closed profile
                self.log.append(f"could not connect sketch line {i+1}: {e}")
        sk.close_edition()
        return sk

    def circle_sketch(self, z, cx, cy, diameter):
        sk = self._sketch(z)
        f2d = sk.open_edition()
        f2d.create_closed_circle(cx, cy, diameter / 2)
        sk.close_edition()
        return sk

    def _update(self):
        self.part.update()

    def volume(self) -> float:
        """Body volume in mm³ (CATIA's Measurable returns m³)."""
        self._update()
        spa = self.doc.spa_workbench()
        m = spa.get_measurable(self.part.create_reference_from_object(self.body))
        v = m.volume
        return v * 1e9 if v < 1.0 else v

    def _delete(self, obj):
        sel = self.doc.selection
        sel.clear()
        sel.add(obj)
        sel.delete()
        sel.clear()

    def _discard(self, feat):
        """Remove a feature that failed; make sure the part updates again
        (otherwise every later update raises)."""
        if feat is None:
            return
        try:
            self._delete(feat)
        except Exception as e:
            self.log.append(f"could not delete {getattr(feat, 'name', feat)}: {e}")
        try:
            self._update()
        except Exception:
            try:
                self.part.inactivate(feat)
                self._update()
                self.log.append(f"inactivated {getattr(feat, 'name', feat)} after failed delete")
            except Exception as e:
                self.log.append(f"part no longer updates after failed feature: {e}")

    def _try_feature(self, make, check, fixes=(), label="feature"):
        """make() -> feature; check(before, after) -> bool; fixes: callables(feature)."""
        before = self.volume()
        feat = make()
        try:
            after = self.volume()
            if check(before, after):
                self.log.append(f"{label}: ok ({before:.1f} -> {after:.1f} mm³)")
                return feat
        except Exception as e:  # update error
            self.log.append(f"{label}: update failed: {e}")
            after = None
        for fix in fixes:
            try:
                fix(feat)
                after = self.volume()
                if check(before, after):
                    self.log.append(f"{label}: ok after {fix.__name__} ({before:.1f} -> {after:.1f} mm³)")
                    return feat
            except Exception as e:
                self.log.append(f"{label}: {fix.__name__} failed: {e}")
        self.log.append(f"{label}: FAILED, volume {before:.1f} -> {after}")
        return feat

    @staticmethod
    def _flip_prism(feat):
        feat.direction_orientation = 1 - int(feat.direction_orientation)

    # ------------------------------------------------------------ base
    def box(self, length, width, height):
        sk = self.rect_sketch(0.0, 0.0, 0.0, length, width)
        pad = self.sf.add_new_pad(sk, height)
        self._update()
        self.base_pad, self.base_sketch, self.base_kind = pad, sk, "box"
        self.base_dims = (length, width, height)
        self.log.append(f"base box: {pad.name}")
        return pad

    def cylinder(self, diameter, height):
        sk = self.circle_sketch(0.0, 0.0, 0.0, diameter)
        pad = self.sf.add_new_pad(sk, height)
        self._update()
        self.base_pad, self.base_sketch, self.base_kind = pad, sk, "cylinder"
        self.base_dims = (diameter, height)
        self.log.append(f"base cylinder: {pad.name}")
        return pad

    # ------------------------------------------------------------ edges
    def _face_ref(self, idx: int):
        """Top (2) or bottom (1) planar face of the base pad."""
        name = f"RSur:(Face:(Brp:({self.base_pad.name};{idx});None:();Cf11:());{BREP_SUFFIX})"
        return self.part.create_reference_from_b_rep_name(name, self.base_pad)

    def _edges(self, which: str):
        """Edge references of the current body, found by topology search and
        classified by geometry (end points), so no B-rep names are guessed.
        which: 'vertical' | 'top' | 'bottom' | 'all'."""
        H = self.base_dims[-1]
        spa = self.doc.spa_workbench()
        sel = self.doc.selection
        sel.clear()
        sel.add(self.body)
        sel.search("Topology.CGMEdge,sel")
        refs, seen = [], set()
        try:
            for i in range(1, sel.count + 1):
                ref = sel.item(i).reference
                # the search also returns the wire edges of sketches inside the body;
                # solid edges are named as the intersection of two faces
                name = getattr(ref, "name", None)
                if isinstance(name, str) and "Face:" not in name:
                    continue
                p = spa.get_measurable(ref).get_points_on_curve()  # start, mid, end
                key = tuple(round(v, 3) for v in p)
                if key in seen:
                    continue
                seen.add(key)
                zs = (p[2], p[5], p[8])
                vertical = abs(p[0] - p[6]) < GEOM_TOL and abs(p[1] - p[7]) < GEOM_TOL and abs(p[2] - p[8]) > GEOM_TOL
                top = all(abs(z - H) < GEOM_TOL for z in zs)
                bottom = all(abs(z) < GEOM_TOL for z in zs)
                if which == "all" or (which == "vertical" and vertical) or (which == "top" and top) \
                        or (which == "bottom" and bottom):
                    refs.append(ref)
        finally:
            sel.clear()
        return refs

    def _edge_ref_sets(self, edges: str):
        """Candidate reference lists for an edge set, most likely first.
        Each entry is a zero-argument callable so references are created
        fresh after a failed attempt was discarded."""
        if edges == "top":
            return [lambda: [self._face_ref(2)], lambda: self._edges("top")]
        if edges == "vertical":
            return [lambda: self._edges("vertical")]
        if self.base_kind == "cylinder":  # all = top + bottom circle
            return [lambda: [self._face_ref(2), self._face_ref(1)],
                    lambda: self._edges("top") + self._edges("bottom")]
        return [lambda: self._edges("all")]

    def _edge_treatment(self, kind, edges, size):
        last = None
        for n, get_refs in enumerate(self._edge_ref_sets(edges)):
            created = []  # the feature, as soon as it exists, so a failure part-way is cleaned up

            def make():
                refs = get_refs()
                if not refs:
                    raise RuntimeError(f"no '{edges}' edges found")
                if kind == "fillet":
                    f = self.sf.add_new_solid_edge_fillet_with_constant_radius(
                        refs[0], CAT_MINIMAL_FILLET_PROPAGATION, size
                    )
                    created.append(f)
                    for r in refs[1:]:
                        f.add_object_to_fillet(r)
                else:
                    f = self.sf.add_new_chamfer(
                        refs[0], CAT_MINIMAL_CHAMFER, CAT_LENGTH_ANGLE_CHAMFER,
                        CAT_NO_REVERSE_CHAMFER, size, 45.0,
                    )
                    created.append(f)
                    for r in refs[1:]:
                        f.add_element_to_chamfer(r)
                return f

            before = self.volume()
            try:
                feat = make()
                after = self.volume()
                if after < before - 1e-6:
                    self.log.append(f"{kind} {edges} {size}: ok (edge selection {n}) {before:.1f} -> {after:.1f}")
                    return feat
                last = f"volume did not drop ({before:.1f} -> {after:.1f})"
            except Exception as e:
                last = str(e)
            self._discard(created[0] if created else None)
            self.log.append(f"{kind} {edges} edge selection {n} failed: {last}")
        self.log.append(f"{kind} {edges} {size}: FAILED ({last})")
        return None

    def fillet(self, edges, radius):
        return self._edge_treatment("fillet", edges, radius)

    def chamfer(self, edges, distance):
        return self._edge_treatment("chamfer", edges, distance)

    # ------------------------------------------------------------ top-face features
    def boss_rect(self, x, y, length, width, height, z):
        sk = self.rect_sketch(z, x, y, length, width)
        return self._try_feature(
            lambda: self.sf.add_new_pad(sk, height),
            lambda b, a: a > b + 1e-6,
            fixes=(self._flip_prism,), label=f"boss rect at ({x},{y})",
        )

    def boss_circle(self, x, y, diameter, height, z):
        sk = self.circle_sketch(z, x, y, diameter)
        return self._try_feature(
            lambda: self.sf.add_new_pad(sk, height),
            lambda b, a: a > b + 1e-6,
            fixes=(self._flip_prism,), label=f"boss circle at ({x},{y})",
        )

    def pocket_rect(self, x, y, length, width, depth, z):
        sk = self.rect_sketch(z, x, y, length, width)
        return self._try_feature(
            lambda: self.sf.add_new_pocket(sk, depth),
            lambda b, a: a < b - 1e-6,
            fixes=(self._flip_prism,), label=f"pocket rect at ({x},{y})",
        )

    def pocket_circle(self, x, y, diameter, depth, z):
        sk = self.circle_sketch(z, x, y, diameter)
        return self._try_feature(
            lambda: self.sf.add_new_pocket(sk, depth),
            lambda b, a: a < b - 1e-6,
            fixes=(self._flip_prism,), label=f"pocket circle at ({x},{y})",
        )

    def hole(self, x, y, diameter, depth, z_top):
        """Native CATIA Hole; falls back to a circular pocket if it fails."""
        support = self.plane_at(z_top)
        label = f"hole D{diameter} at ({x},{y})"
        before = self.volume()
        h = None
        try:
            h = self.sf.add_new_hole_from_point(x, y, z_top, support, depth)
            h.type = CAT_SIMPLE_HOLE
            h.diameter.value = diameter
            try:
                h.bottom_type = CAT_FLAT_BOTTOM
            except Exception:
                pass
            after = self.volume()
            if after < before - 1e-6:
                self.log.append(f"{label}: ok")
                return h
            h.reverse()
            after = self.volume()
            if after < before - 1e-6:
                self.log.append(f"{label}: ok after reverse()")
                return h
            self.log.append(f"{label}: hole removed no material, using pocket fallback")
        except Exception as e:
            self.log.append(f"{label}: hole feature failed ({e}), using pocket fallback")
        self._discard(h)
        return self.pocket_circle(x, y, diameter, depth, z_top)

    # ------------------------------------------------------------ read-back
    def measure(self) -> dict:
        self._update()
        spa = self.doc.spa_workbench()
        body_ref = self.part.create_reference_from_object(self.body)
        m = spa.get_measurable(body_ref)
        vol_raw = m.volume
        cog = list(m.get_cog())

        xy = self.part.create_reference_from_object(self.part.origin_elements.plane_xy)
        yz = self.part.create_reference_from_object(self.part.origin_elements.plane_yz)
        zx = self.part.create_reference_from_object(self.part.origin_elements.plane_zx)
        gs = self._construction_set()
        bbox = []
        for base in (yz, zx, xy):  # x, y, z
            lo_hi = []
            for reverse in (True, False):
                pl = self.hsf.add_new_plane_offset(base, BIG, reverse)
                gs.append_hybrid_shape(pl)
                self.part.update_object(pl)
                d = spa.get_measurable(self.part.create_reference_from_object(pl)).get_minimum_distance(body_ref)
                lo_hi.append(-BIG + d if reverse else BIG - d)
                self._delete(pl)
            bbox.extend(lo_hi)
        self.part.in_work_object = self.body
        return {
            "volume": vol_raw * 1e9 if vol_raw < 1.0 else vol_raw,
            "volume_raw": vol_raw,
            "bbox": bbox,
            "com": cog,
            "feature_count": self.body.shapes.count,
            "features": [self.body.shapes.item(i).name for i in range(1, self.body.shapes.count + 1)],
        }

    def _close_other_docs(self, path: Path):
        """CATIA refuses SaveAs onto a file that is loaded in the session
        (e.g. the same case built in an earlier run): close that document."""
        target = str(path).lower()
        try:
            docs = self.caa.documents
            for i in range(docs.count, 0, -1):
                d = docs.item(i)
                if d.full_name.lower() == target and d.full_name != self.doc.full_name:
                    d.close()
                    self.log.append(f"closed earlier copy of {path.name} before saving")
        except Exception as e:
            self.log.append(f"could not check open documents: {e}")

    def report(self, out_dir: str | None = None):
        import os

        out_dir = out_dir or os.environ.get("P2C_OUT_DIR")
        meas = self.measure()
        if out_dir:
            out = Path(out_dir).resolve()
            out.mkdir(parents=True, exist_ok=True)
            self._close_other_docs(out / "model.CATPart")
            for fn, args in (
                ("save_as", (str(out / "model.CATPart"),)),
                ("export_data", (str(out / "model.stp"), "stp")),
            ):
                try:
                    getattr(self.doc, fn)(*args, overwrite=True)
                except Exception as e:
                    self.log.append(f"{fn} failed: {e}")
        meas["log"] = self.log
        print(MARK + json.dumps({"ok": True, "measurements": meas}))
        return meas


def measure_active_part(out_dir: str | None = None):  # out_dir defaults to $P2C_OUT_DIR
    """Read back measurements from whatever Part is active (used after
    LLM-written raw pyCATIA code in 'direct' mode)."""
    from pycatia.mec_mod_interfaces.part_document import PartDocument

    cp = CatiaPart.__new__(CatiaPart)
    cp.caa = _connect_catia()
    cp.doc = PartDocument(cp.caa.active_document.com_object)
    cp.part = cp.doc.part
    cp.body = cp.part.main_body
    cp.hsf = cp.part.hybrid_shape_factory
    cp.sf = cp.part.shape_factory
    cp._gs, cp._planes, cp.log = None, {}, []
    return cp.report(out_dir)
