"""Small 2D geometry helpers shared by validation and expected-value checks."""
from __future__ import annotations

import math

EPS = 1e-6


def point_in_profile(x: float, y: float, prof) -> bool:
    if prof.shape == "rect":
        return abs(x - prof.x) <= prof.length / 2 + EPS and abs(y - prof.y) <= prof.width / 2 + EPS
    return math.hypot(x - prof.x, y - prof.y) <= prof.diameter / 2 + EPS


def circle_inside_profile(cx: float, cy: float, r: float, prof) -> bool:
    if prof.shape == "rect":
        return (
            abs(cx - prof.x) + r <= prof.length / 2 + EPS
            and abs(cy - prof.y) + r <= prof.width / 2 + EPS
        )
    return math.hypot(cx - prof.x, cy - prof.y) + r <= prof.diameter / 2 + EPS


def circle_disjoint_profile(cx: float, cy: float, r: float, prof) -> bool:
    if prof.shape == "rect":
        dx = max(abs(cx - prof.x) - prof.length / 2, 0.0)
        dy = max(abs(cy - prof.y) - prof.width / 2, 0.0)
        return math.hypot(dx, dy) >= r - EPS
    return math.hypot(cx - prof.x, cy - prof.y) >= r + prof.diameter / 2 - EPS


def profile_corners(prof):
    if prof.shape == "rect":
        hx, hy = prof.length / 2, prof.width / 2
        return [(prof.x + sx * hx, prof.y + sy * hy) for sx in (-1, 1) for sy in (-1, 1)]
    return []


def profile_inside_base(prof, base) -> bool:
    """True if the profile footprint lies strictly inside the base top face."""
    if base.type == "box":
        if prof.shape == "rect":
            return (
                abs(prof.x) + prof.length / 2 < base.length / 2 + EPS
                and abs(prof.y) + prof.width / 2 < base.width / 2 + EPS
            )
        r = prof.diameter / 2
        return abs(prof.x) + r < base.length / 2 + EPS and abs(prof.y) + r < base.width / 2 + EPS
    R = base.diameter / 2
    if prof.shape == "rect":
        return all(math.hypot(px, py) < R + EPS for px, py in profile_corners(prof))
    return math.hypot(prof.x, prof.y) + prof.diameter / 2 < R + EPS


def profiles_disjoint(a, b) -> bool:
    if a.shape == "circle":
        return circle_disjoint_profile(a.x, a.y, a.diameter / 2, b)
    if b.shape == "circle":
        return circle_disjoint_profile(b.x, b.y, b.diameter / 2, a)
    return (
        abs(a.x - b.x) >= (a.length + b.length) / 2 - EPS
        or abs(a.y - b.y) >= (a.width + b.width) / 2 - EPS
    )


def profile_inside_profile(inner, outer) -> bool:
    if inner.shape == "circle":
        return circle_inside_profile(inner.x, inner.y, inner.diameter / 2, outer)
    return all(point_in_profile(px, py, outer) for px, py in profile_corners(inner))
