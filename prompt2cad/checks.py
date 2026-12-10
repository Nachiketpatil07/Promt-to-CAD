"""Geometry checks: compare measurements read back from the CAD model with
the analytic expectation derived from the spec."""
from __future__ import annotations

from dataclasses import dataclass

from .expected import Expected

BBOX_TOL = 0.1   # mm
COM_TOL = 0.5    # mm


@dataclass
class Check:
    name: str
    passed: bool
    detail: str

    def as_dict(self):
        return {"name": self.name, "passed": self.passed, "detail": self.detail}


def run_checks(meas: dict, exp: Expected) -> list[Check]:
    checks: list[Check] = []

    solids = meas.get("solids")
    if solids is not None:
        checks.append(Check("single solid", solids == 1, f"model has {solids} solid(s), expected 1"))

    v, ev = meas["volume"], exp.volume
    rel = abs(v - ev) / ev if ev else float("inf")
    checks.append(
        Check(
            "volume",
            rel <= exp.volume_rel_tol,
            f"measured {v:.1f} mm³, expected {ev:.1f} mm³ ({rel*100:.2f}% off, tolerance {exp.volume_rel_tol*100:.1f}%)",
        )
    )

    bb = meas["bbox"]
    sizes = [bb[1] - bb[0], bb[3] - bb[2], bb[5] - bb[4]]
    esizes = [exp.bbox[1] - exp.bbox[0], exp.bbox[3] - exp.bbox[2], exp.bbox[5] - exp.bbox[4]]
    ok = all(abs(a - b) <= BBOX_TOL for a, b in zip(sizes, esizes))
    checks.append(
        Check(
            "bounding box",
            ok,
            "measured {:.2f} x {:.2f} x {:.2f}, expected {:.2f} x {:.2f} x {:.2f}".format(*sizes, *esizes),
        )
    )

    com = meas.get("com")
    if com is not None:
        # translation-invariant: offset of the centre of mass from the bbox centre
        cx, cy = (bb[0] + bb[1]) / 2, (bb[2] + bb[3]) / 2
        ecx, ecy = (exp.bbox[0] + exp.bbox[1]) / 2, (exp.bbox[2] + exp.bbox[3]) / 2
        dx, dy = com[0] - cx, com[1] - cy
        edx, edy = exp.com_xy[0] - ecx, exp.com_xy[1] - ecy
        ok = abs(dx - edx) <= COM_TOL and abs(dy - edy) <= COM_TOL
        checks.append(
            Check(
                "feature placement (centre of mass)",
                ok,
                f"centre of mass offset ({dx:.2f}, {dy:.2f}), expected ({edx:.2f}, {edy:.2f}); a feature is probably in the wrong place",
            )
        )

    fc = meas.get("feature_count")
    if fc is not None:
        checks.append(
            Check("feature count", fc == exp.feature_count, f"model tree has {fc} features, expected {exp.feature_count}")
        )
    return checks


def failed_feedback(checks: list[Check]) -> list[str]:
    return [f"{c.name} check failed: {c.detail}" for c in checks if not c.passed]
