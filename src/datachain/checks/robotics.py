import copy
import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from datachain.checks.spec import CheckSpec
from datachain.checks.types import Check, Finding
from datachain.lib.file import File


def _attr_or_key(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    return out if math.isfinite(out) else None


def _safe_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, str):
        try:
            return int(val)
        except (TypeError, ValueError, OverflowError):
            return None
    try:
        out = int(val)
    except (TypeError, ValueError, OverflowError):
        return None
    return out if out == val else None


def _require_number(name: str, val: Any, *, positive: bool = True) -> float:
    num = _safe_float(val)
    if num is None or (num <= 0 if positive else num < 0):
        bound = "positive" if positive else "non-negative"
        raise ValueError(f"{name} must be a {bound} finite number, got {val!r}")
    return num


def _strict_eq(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(
            _strict_eq(x, y) for x, y in zip(a, b, strict=True)
        )
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_strict_eq(a[k], b[k]) for k in a)
    return bool(a == b)


def _load_lerobot_info(like: str | os.PathLike[str]) -> dict[str, Any]:
    raw = os.fspath(like)
    if "://" in raw:
        target = raw.rstrip("/")
        if not target.endswith("/meta/info.json"):
            target = f"{target}/meta/info.json"
        data = File.at(target).read_bytes()
    else:
        p = Path(raw)
        if p.name != "info.json" or p.parent.name != "meta":
            p = p / "meta" / "info.json"
        data = p.read_bytes()
    parsed = json.loads(data.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(  # noqa: TRY004
            f"expected JSON object in {raw!r}, got {type(parsed).__name__}"
        )
    return parsed


@dataclass
class SensorsCheckSpec(CheckSpec):
    """Validate MCAP topic publication rates against expected Hz within tolerance."""

    col: str = "summary"
    expect: dict[str, float] = field(default_factory=dict)
    tolerance: float = 0.1
    meta_col: str | None = None
    spec_name: str = field(default="checks.sensors", init=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.expect, dict) or not self.expect:
            raise ValueError("expect must be a non-empty dict of {topic: hz}")
        for topic in self.expect:
            if not isinstance(topic, str) or not topic:
                raise ValueError(f"topic name must be a non-empty str, got {topic!r}")
        self.expect = {
            topic: _require_number(f"expected rate for {topic!r}", hz)
            for topic, hz in self.expect.items()
        }
        self.tolerance = _require_number("tolerance", self.tolerance, positive=False)
        if self.meta_col is not None:
            if not isinstance(self.meta_col, str) or not self.meta_col:
                raise ValueError("meta_col must be a non-empty column name")
            if self.meta_col == self.col:
                raise ValueError("col and meta_col must be different columns")

    def input_columns(self) -> list[str]:
        return [self.meta_col] if self.meta_col else [self.col]

    def _check_rates(self, counts: dict[str, int], duration_s: float) -> Check:
        findings: list[Finding] = []
        add = lambda r, d: findings.append(Finding(rule=r, detail=d))  # noqa: E731
        for topic, expected_hz in self.expect.items():
            count = counts.get(topic, 0)
            if topic not in counts or count <= 0:
                add(
                    "missing_topic",
                    f"topic {topic!r} missing or has 0 messages "
                    f"(expected {expected_hz} Hz)",
                )
                continue
            try:
                actual_hz = count / duration_s
            except OverflowError:
                actual_hz = math.inf
            if not math.isfinite(actual_hz) or abs(
                actual_hz - expected_hz
            ) > expected_hz * self.tolerance + 1e-12 * max(expected_hz, actual_hz):
                add(
                    "rate_out_of_tolerance",
                    f"topic {topic!r} rate {actual_hz:.3f} Hz outside "
                    f"{expected_hz} Hz +/- {self.tolerance:.1%}",
                )
        return self._result(findings)

    def _evaluate_meta(self, meta: Any) -> Check:
        if meta is None:
            return self._fail(
                "insufficient_episode_metadata", "episode metadata is None"
            )
        topic_counts = _attr_or_key(meta, "topic_counts")
        start_ns = _safe_int(_attr_or_key(meta, "start_log_time_ns"))
        end_ns = _safe_int(_attr_or_key(meta, "end_log_time_ns"))
        if not isinstance(topic_counts, dict) or start_ns is None or end_ns is None:
            return self._fail(
                "insufficient_episode_metadata",
                "episode metadata must include valid topic_counts, "
                "start_log_time_ns, and end_log_time_ns",
            )
        try:
            duration_s = (end_ns - start_ns) / 1e9
        except OverflowError:
            duration_s = math.inf
        if not math.isfinite(duration_s) or duration_s <= 0:
            return self._fail(
                "insufficient_episode_metadata",
                f"non-positive or non-finite episode duration: {duration_s}s",
            )
        parsed: dict[str, int] = {}
        for k, v in topic_counts.items():
            if (cnt := _safe_int(v)) is None or cnt < 0:
                return self._fail(
                    "insufficient_episode_metadata",
                    f"invalid message count {v!r} for topic {k!r}",
                )
            parsed[str(k)] = cnt
        return self._check_rates(parsed, duration_s)

    def evaluate(self, value: Any) -> Check:
        if self.meta_col is not None:
            return self._evaluate_meta(value)
        if value is None:
            return self._fail(
                "no_summary", "MCAP summary is missing and no episode metadata provided"
            )
        raw_dur = _attr_or_key(value, "duration")
        if (duration_s := _safe_float(raw_dur)) is None or duration_s <= 0:
            return self._fail(
                "invalid_duration",
                f"non-positive or invalid summary duration: {raw_dur!r}",
            )
        counts: dict[str, int] = defaultdict(int)
        for ch in _attr_or_key(value, "topics", ()) or ():
            t_name = _attr_or_key(ch, "topic")
            t_msgs = _safe_int(_attr_or_key(ch, "messages", 0))
            if t_msgs is None or t_msgs < 0:
                return self._fail(
                    "invalid_summary", f"invalid message count for topic {t_name!r}"
                )
            if t_name is not None:
                counts[str(t_name)] += t_msgs
        return self._check_rates(dict(counts), duration_s)


@dataclass
class CompatibleCheckSpec(CheckSpec):
    """Validate LeRobot/robotics source metadata against an expected spec."""

    col: str = "source"
    like: str | None = None
    robot_type: str | None = None
    fps: float | None = None
    features: dict[str, dict[str, Any]] | None = None
    spec_name: str = field(default="checks.compatible", init=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.like is not None:
            self.like = os.fspath(self.like)
            info = _load_lerobot_info(self.like)
            if self.robot_type is None and info.get("robot_type") is not None:
                self.robot_type = info["robot_type"]
            if self.fps is None and info.get("fps") is not None:
                self.fps = _require_number(f"fps in like={self.like!r}", info["fps"])
            if self.features is None and info.get("features") is not None:
                self.features = info["features"]
        if self.features is not None:
            if (
                not isinstance(self.features, dict)
                or not self.features
                or not all(isinstance(v, dict) for v in self.features.values())
            ):
                raise ValueError(
                    "features must be a non-empty dict of feature spec dicts"
                )
            self.features = copy.deepcopy(self.features)
        if self.robot_type is None and self.fps is None and self.features is None:
            raise ValueError(
                "checks.compatible() requires at least one non-empty expectation "
                "(robot_type=, fps=, features=, or a populated like= info.json)"
            )
        if self.fps is not None:
            self.fps = _require_number("fps", self.fps)

    def _parse_features(
        self, src: Any, findings: list[Finding]
    ) -> dict[str, Any] | None:
        add = lambda d: findings.append(Finding(rule="invalid_features_json", detail=d))  # noqa: E731
        raw = _attr_or_key(src, "features_json")
        if isinstance(raw, str) and raw:
            try:
                parsed = json.loads(raw)
            except ValueError as exc:
                add(f"failed to parse features_json: {exc}")
                return None
            if isinstance(parsed, dict):
                return parsed
            add("features_json must decode to a JSON object")
            return None
        direct = _attr_or_key(src, "features")
        if isinstance(direct, dict):
            return direct
        add("source lacks features_json or features dict")
        return None

    def _check_features(self, actual: dict[str, Any], findings: list[Finding]) -> None:
        assert self.features is not None
        add = lambda r, d: findings.append(Finding(rule=r, detail=d))  # noqa: E731
        for feat_name, exp in self.features.items():
            if feat_name not in actual:
                add("missing_feature", f"missing required feature {feat_name!r}")
                continue
            act = actual[feat_name]
            if not isinstance(act, dict):
                add("invalid_feature_spec", f"feature {feat_name!r} spec is not a dict")
                continue
            for attr in ("dtype", "shape", "names"):
                if attr not in exp or (attr == "names" and exp[attr] is None):
                    continue
                exp_val, act_val = exp[attr], act.get(attr)
                ok = (
                    _strict_eq(act_val, exp_val)
                    if attr in ("shape", "names")
                    else act_val == exp_val
                )
                if not ok:
                    add(
                        f"feature_{attr}_mismatch",
                        f"feature {feat_name!r} expected {attr}={exp_val!r}, "
                        f"got {act_val!r}",
                    )

    def evaluate(self, value: Any) -> Check:
        if value is None:
            return self._fail("missing_source", "source metadata is None")

        findings: list[Finding] = []
        add = lambda r, d: findings.append(Finding(rule=r, detail=d))  # noqa: E731
        if (
            self.robot_type is not None
            and (actual_robot := _attr_or_key(value, "robot_type")) != self.robot_type
        ):
            add(
                "robot_type_mismatch",
                f"expected robot_type={self.robot_type!r}, got {actual_robot!r}",
            )
        if self.fps is not None:
            raw_fps = _attr_or_key(value, "fps")
            actual_fps = _safe_float(raw_fps)
            if actual_fps is None or not math.isclose(
                actual_fps, self.fps, rel_tol=1e-6, abs_tol=1e-6
            ):
                add("fps_mismatch", f"expected fps={self.fps}, got {raw_fps!r}")
        if (
            self.features is not None
            and (actual_features := self._parse_features(value, findings)) is not None
        ):
            self._check_features(actual_features, findings)
        return self._result(findings)


def sensors(
    col: str = "summary",
    *,
    expect: dict[str, float],
    tolerance: float = 0.1,
    meta_col: str | None = None,
) -> CheckSpec:
    """Check MCAP topic publish rates against expected Hz inside `.map()`.

    Compares each topic's observed `messages / duration` rate against `expect`
    locally with no model calls. Reads `col` (MCAP summary) by default, or
    per-episode counts and timestamps from `meta_col` when set.

    Args:
        col: MCAP summary column name (default `"summary"`).
        expect: Mapping of `{topic: expected_hz}`.
        tolerance: Allowed relative error (default `0.1`, i.e. ±10%).
        meta_col: Optional episode metadata column (e.g. `"meta"`).

    Returns:
        A `Check` column on the chain with `passed: bool` and
        `findings: list[Finding]` (rules: `"missing_topic"`,
        `"rate_out_of_tolerance"`, `"no_summary"`, `"invalid_duration"`, etc.).

    Example:
        ```py
        import datachain as dc
        from datachain import checks

        chain = dc.read_values(
            summary=[
                {"duration": 10.0, "topics": [{"topic": "/cam/rgb", "messages": 300}]},
                {"duration": 10.0, "topics": [{"topic": "/cam/rgb", "messages": 120}]},
            ]
        )
        checked = chain.map(
            rates=checks.sensors("summary", expect={"/cam/rgb": 30.0}, tolerance=0.1)
        )
        print(checked.to_values("rates"))
        # [
        #     Check(passed=True, findings=[], source="checks.sensors"),
        #     Check(
        #         passed=False,
        #         findings=[Finding(rule="rate_out_of_tolerance", detail="...", ...)],
        #         source="checks.sensors",
        #     ),
        # ]
        ```
    """
    return SensorsCheckSpec(
        col=col, expect=expect, tolerance=tolerance, meta_col=meta_col
    )


def compatible(
    col: str = "source",
    *,
    like: str | os.PathLike[str] | None = None,
    robot_type: str | None = None,
    fps: float | None = None,
    features: dict[str, dict[str, Any]] | None = None,
) -> CheckSpec:
    """Check that a dataset source matches expected robot type, fps, and features.

    Validates LeRobot/robotics source metadata locally inside `.map()`. Pass
    `like` to load expectations from a reference LeRobot dataset's
    `meta/info.json`, or pass `robot_type`, `fps`, and `features` directly.

    Args:
        col: Source metadata column name (default `"source"`).
        like: Optional path or URI to a reference LeRobot dataset root.
        robot_type: Expected robot type string (e.g. `"so101"`).
        fps: Expected frame rate in Hz.
        features: Expected feature specs (`{name: {"dtype": ..., "shape": ...}}`).

    Returns:
        A `Check` column on the chain with `passed: bool` and
        `findings: list[Finding]` (rules: `"robot_type_mismatch"`,
        `"fps_mismatch"`, `"missing_feature"`, `"feature_shape_mismatch"`, etc.).

    Example:
        ```py
        import datachain as dc
        from datachain import checks

        chain = dc.read_values(
            source=[
                {"robot_type": "so101", "fps": 30.0},
                {"robot_type": "aloha", "fps": 30.0},
            ]
        )
        checked = chain.map(
            compat=checks.compatible("source", robot_type="so101", fps=30.0)
        )
        print(checked.to_values("compat"))
        # [
        #     Check(passed=True, findings=[], source="checks.compatible"),
        #     Check(
        #         passed=False,
        #         findings=[Finding(rule="robot_type_mismatch", detail="...", ...)],
        #         source="checks.compatible",
        #     ),
        # ]
        ```
    """
    return CompatibleCheckSpec(
        col=col,
        like=os.fspath(like) if like is not None else None,
        robot_type=robot_type,
        fps=fps,
        features=features,
    )
