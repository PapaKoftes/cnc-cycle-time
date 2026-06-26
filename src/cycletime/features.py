"""Reduce a DXF drawing to a numeric feature vector for cycle-time learning.

The features are deliberately generic — they describe the geometry, not any
shop's layer scheme — so a model can be trained on any machine's data. An
optional ``groups`` mapping adds per-operation features when a caller knows
their layer naming.
"""
from __future__ import annotations

import math
from typing import Iterable, Optional

import ezdxf
from ezdxf.math import OCS, Vec3
from ezdxf.path import make_path

# Order matters: this is the canonical feature order used to build matrices.
BASE_FEATURES = [
    "cut_length",       # total flattened path length (mm) — dominant time driver
    "enclosed_area",    # total closed area (mm^2) — pocketing / clearing proxy
    "geom_points",      # flattened vertex count — overall complexity
    "rapid_length",     # estimated air-move travel between contours (mm)
    "n_entities",
    "n_closed",         # closed contours ~ pierces / lead-ins
    "n_open",
    "n_layers",         # distinct layers ~ tool/operation changes
    "n_line", "n_arc", "n_circle", "n_lwpolyline", "n_polyline",
    "n_spline", "n_ellipse", "n_point", "n_hatch",
    "bbox_w", "bbox_h", "bbox_area",
]

_TYPE_FEATURE = {
    "LINE": "n_line", "ARC": "n_arc", "CIRCLE": "n_circle",
    "LWPOLYLINE": "n_lwpolyline", "POLYLINE": "n_polyline",
    "SPLINE": "n_spline", "ELLIPSE": "n_ellipse", "POINT": "n_point",
    "HATCH": "n_hatch",
}
_CUT_TYPES = set(_TYPE_FEATURE) - {"POINT", "HATCH"}


def _iter_geometry(msp) -> Iterable:
    """Yield drawing entities, expanding block INSERTs into real geometry."""
    for e in msp:
        if e.dxftype() == "INSERT":
            try:
                yield from e.virtual_entities()
            except Exception:
                continue
        else:
            yield e


def _points(entity) -> list[Vec3]:
    """Flattened WCS points for an entity (curves approximated to 0.01mm)."""
    t = entity.dxftype()
    if t == "LINE":
        return [Vec3(entity.dxf.start), Vec3(entity.dxf.end)]
    if t == "POINT":
        return [Vec3(entity.dxf.location)]
    try:
        return [Vec3(p) for p in make_path(entity).flattening(0.01)]
    except Exception:
        pass
    if hasattr(entity, "flattening"):
        try:
            ocs = None
            if getattr(entity.dxf, "extrusion", (0, 0, 1)) != (0, 0, 1):
                ocs = OCS(entity.dxf.extrusion)
            return [Vec3(*(ocs.to_wcs(Vec3(*p)) if ocs else p))
                    for p in entity.flattening(0.01)]
        except Exception:
            return []
    return []


def _path_length(points: list[Vec3]) -> float:
    return sum(math.dist((a.x, a.y, a.z or 0), (b.x, b.y, b.z or 0))
               for a, b in zip(points, points[1:]))


def _shoelace_area(points: list[Vec3]) -> float:
    n = len(points)
    if n < 3:
        return 0.0
    s = sum(points[i].x * points[(i + 1) % n].y
            - points[(i + 1) % n].x * points[i].y for i in range(n))
    return abs(s) / 2.0


def _is_closed(entity) -> bool:
    t = entity.dxftype()
    if t == "LWPOLYLINE":
        return bool(entity.closed)
    if t == "POLYLINE":
        return bool(entity.is_closed)
    return t in ("CIRCLE", "ELLIPSE")


def _entity_area(entity, points: list[Vec3]) -> float:
    if entity.dxftype() == "HATCH":
        try:
            return float(entity.area)
        except Exception:
            return 0.0
    if _is_closed(entity):
        return _shoelace_area(points)
    return 0.0


def _rapid_length(anchors: list[Vec3]) -> float:
    """Estimate non-cutting (air) travel between contour start points.

    Uses a boustrophedon (row-by-row, alternating direction) sweep starting
    from the origin — an O(n log n) proxy for how a controller traverses a
    nest. It is deterministic and scales to sheets with thousands of entities,
    where an exact nearest-neighbour tour would be far too slow.
    """
    n = len(anchors)
    if n <= 1:
        return 0.0
    ys = [a.y for a in anchors]
    min_y, height = min(ys), (max(ys) - min(ys))
    rows = max(1, int(math.sqrt(n)))
    band = height / rows if height > 0 else 1.0

    buckets: dict[int, list[Vec3]] = {}
    for a in anchors:
        r = int((a.y - min_y) / band) if band > 0 else 0
        buckets.setdefault(r, []).append(a)

    cur = Vec3(0, 0, 0)
    total = 0.0
    for r in sorted(buckets):
        row = sorted(buckets[r], key=lambda a: a.x, reverse=bool(r % 2))
        for a in row:
            total += (a - cur).magnitude
            cur = a
    return total


def feature_names(groups: Optional[dict[str, list[str]]] = None) -> list[str]:
    names = list(BASE_FEATURES)
    if groups:
        for g in groups:
            names += [f"{g}_length", f"{g}_points", f"{g}_area"]
    return names


def _group_of(layer: str, groups: dict[str, list[str]]) -> Optional[str]:
    low = layer.lower()
    for g, prefixes in groups.items():
        if any(low.startswith(p.lower()) for p in prefixes):
            return g
    return None


def extract_features(path: str,
                     groups: Optional[dict[str, list[str]]] = None) -> dict:
    """Extract the feature vector (as a dict) from a single DXF file."""
    doc = ezdxf.readfile(path)
    msp = doc.modelspace()

    feats = {k: 0.0 for k in BASE_FEATURES}
    if groups:
        for g in groups:
            feats[f"{g}_length"] = 0.0
            feats[f"{g}_points"] = 0.0
            feats[f"{g}_area"] = 0.0

    layers: set[str] = set()
    anchors: list[Vec3] = []
    min_x = min_y = math.inf
    max_x = max_y = -math.inf

    for e in _iter_geometry(msp):
        t = e.dxftype()
        pts = _points(e)
        length = _path_length(pts) if t in _CUT_TYPES or t == "LINE" else 0.0
        area = _entity_area(e, pts)
        layer = getattr(e.dxf, "layer", "0")
        layers.add(layer)

        feats["n_entities"] += 1
        if t in _TYPE_FEATURE:
            feats[_TYPE_FEATURE[t]] += 1
        feats["cut_length"] += length
        feats["enclosed_area"] += area
        feats["geom_points"] += len(pts)
        if t != "POINT":
            if _is_closed(e):
                feats["n_closed"] += 1
            else:
                feats["n_open"] += 1
        if pts and t in _CUT_TYPES:
            anchors.append(pts[0])
        for p in pts:
            min_x, min_y = min(min_x, p.x), min(min_y, p.y)
            max_x, max_y = max(max_x, p.x), max(max_y, p.y)

        if groups:
            g = _group_of(layer, groups)
            if g is not None:
                feats[f"{g}_length"] += length
                feats[f"{g}_points"] += len(pts)
                feats[f"{g}_area"] += area

    feats["n_layers"] = float(len(layers))
    feats["rapid_length"] = _rapid_length(anchors)
    if max_x > min_x:
        feats["bbox_w"] = max_x - min_x
        feats["bbox_h"] = max_y - min_y
        feats["bbox_area"] = (max_x - min_x) * (max_y - min_y)
    return feats
