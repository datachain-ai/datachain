import math
from functools import lru_cache

import numpy as np

from datachain import json


# Scans reuse one query vector; joins reuse a small set of query vectors.
@lru_cache(maxsize=64)
def _parse(a: str) -> np.ndarray | None:
    try:
        raw = json.loads(a)
        if (
            not isinstance(raw, list)
            or not raw
            or any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in raw)
        ):
            return None
        values = np.array(raw, dtype=np.float64)
    except (ValueError, TypeError, OverflowError):
        return None
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        return None
    values.flags.writeable = False
    return values


def _scaled_unit(u: np.ndarray) -> np.ndarray | None:
    scale = float(np.max(np.abs(u)))
    if not math.isfinite(scale) or scale <= 0.0:
        return None
    scaled = u / scale
    norm = float(np.linalg.norm(scaled))
    if not math.isfinite(norm) or norm <= 0.0:
        return None
    return scaled / norm


def euclidean_distance(a: str | None, b: str | None) -> float | None:
    if not isinstance(a, str) or not isinstance(b, str):
        return None
    u = _parse(a)
    v = _parse(b)
    if u is None or v is None or u.shape != v.shape:
        return None
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        diff = v - u
        dist = float(np.linalg.norm(diff))
        if not math.isfinite(dist) or dist == 0.0:
            scale = float(np.max(np.abs(diff)))
            if scale == 0.0:
                return 0.0
            if not math.isfinite(scale):
                return None
            dist = scale * float(np.linalg.norm(diff / scale))
    return dist if math.isfinite(dist) else None


def cosine_distance(a: str | None, b: str | None) -> float | None:
    if not isinstance(a, str) or not isinstance(b, str):
        return None
    u = _parse(a)
    v = _parse(b)
    if u is None or v is None or u.shape != v.shape:
        return None

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        uu = float(np.inner(u, u))
        vv = float(np.inner(v, v))
        uv = float(np.inner(u, v))
        if (
            uu > 0.0
            and vv > 0.0
            and math.isfinite(uu)
            and math.isfinite(vv)
            and math.isfinite(uv)
        ):
            try:
                denom = math.sqrt(uu * vv)
            except OverflowError:
                denom = math.inf
            if not math.isfinite(denom) or denom <= 0.0:
                denom = math.sqrt(uu) * math.sqrt(vv)
            if not math.isfinite(denom) or denom <= 0.0:
                return None
            dist = 1.0 - uv / denom
        else:
            u_unit = _scaled_unit(u)
            v_unit = _scaled_unit(v)
            if u_unit is None or v_unit is None:
                return None
            dist = 1.0 - float(np.inner(u_unit, v_unit))

    if not math.isfinite(dist):
        return None
    return float(max(0.0, min(dist, 2.0)))
