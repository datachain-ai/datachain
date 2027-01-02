"""Synthetic ROS 2 CDR encoder for MCAP tests."""

import struct
from collections.abc import Sequence

CDR_BE = 0x00
CDR_LE = 0x01
PL_CDR_BE = 0x02
PL_CDR_LE = 0x03


def with_encapsulation(data: bytes, kind: int) -> bytes:
    return bytes([0x00, kind]) + data[2:]


class CdrWriter:
    """Plain CDR (XCDR1) writer; parameter-list kinds aren't supported."""

    def __init__(self, kind: int = CDR_LE, pad: int = 0):
        if kind not in (CDR_BE, CDR_LE):
            raise ValueError(f"unsupported encapsulation kind {kind}")
        self.buf = bytearray([0x00, kind, 0x00, 0x00])
        self.prefix = "<" if kind & 1 else ">"
        self.pad = pad

    def align(self, size: int) -> None:
        self.buf += bytes([self.pad]) * (-(len(self.buf) - 4) % size)

    def _pack(self, fmt: str, size: int, *values) -> None:
        if values:
            self.align(size)
        self.buf += struct.pack(f"{self.prefix}{len(values)}{fmt}", *values)

    def uint8(self, v: int) -> None:
        self.buf.append(v)

    def int32(self, v: int) -> None:
        self._pack("i", 4, v)

    def uint32(self, v: int) -> None:
        self._pack("I", 4, v)

    def float64s(self, values: Sequence[float]) -> None:
        self._pack("d", 8, *values)

    def string(self, s: str) -> None:
        raw = s.encode() + b"\x00"
        self.uint32(len(raw))
        self.buf += raw

    def float64_seq(self, values: Sequence[float]) -> None:
        self.uint32(len(values))
        self.float64s(values)

    def string_seq(self, values: Sequence[str]) -> None:
        self.uint32(len(values))
        for v in values:
            self.string(v)

    def bytes_seq(self, data: bytes) -> None:
        self.uint32(len(data))
        self.buf += data

    def header(self, sec: int, nanosec: int, frame_id: str) -> None:
        self.int32(sec)
        self.uint32(nanosec)
        self.string(frame_id)

    def getvalue(self) -> bytes:
        return bytes(self.buf)


def joint_state(
    sec: int = 1,
    nanosec: int = 2,
    frame_id: str = "base",
    name: Sequence[str] = ("j1", "j2"),
    position: Sequence[float] = (0.5, -1.25),
    velocity: Sequence[float] = (1.0, 2.0),
    effort: Sequence[float] = (),
    **kw,
) -> bytes:
    w = CdrWriter(**kw)
    w.header(sec, nanosec, frame_id)
    w.string_seq(name)
    w.float64_seq(position)
    w.float64_seq(velocity)
    w.float64_seq(effort)
    return w.getvalue()


ORIENTATION_COVARIANCE = tuple(0.01 * i for i in range(9))
ANGULAR_VELOCITY_COVARIANCE = tuple(0.02 * i for i in range(9))
LINEAR_ACCELERATION_COVARIANCE = tuple(0.03 * i for i in range(9))


def imu(
    sec: int = 3,
    nanosec: int = 4,
    frame_id: str = "imu_link",
    orientation: Sequence[float] = (0.0, 0.0, 0.7071, 0.7071),
    angular_velocity: Sequence[float] = (0.1, 0.2, 0.3),
    linear_acceleration: Sequence[float] = (0.0, 0.0, 9.81),
    orientation_covariance: Sequence[float] = ORIENTATION_COVARIANCE,
    angular_velocity_covariance: Sequence[float] = ANGULAR_VELOCITY_COVARIANCE,
    linear_acceleration_covariance: Sequence[float] = LINEAR_ACCELERATION_COVARIANCE,
    **kw,
) -> bytes:
    w = CdrWriter(**kw)
    w.header(sec, nanosec, frame_id)
    w.float64s(orientation)
    w.float64s(orientation_covariance)
    w.float64s(angular_velocity)
    w.float64s(angular_velocity_covariance)
    w.float64s(linear_acceleration)
    w.float64s(linear_acceleration_covariance)
    return w.getvalue()


def image(
    height: int,
    width: int,
    encoding: str,
    step: int,
    data: bytes,
    sec: int = 5,
    nanosec: int = 6,
    frame_id: str = "camera",
    **kw,
) -> bytes:
    w = CdrWriter(**kw)
    w.header(sec, nanosec, frame_id)
    w.uint32(height)
    w.uint32(width)
    w.string(encoding)
    w.uint8(0)
    w.uint32(step)
    w.bytes_seq(data)
    return w.getvalue()


def _status(w: CdrWriter, level, name, message, hardware_id, values) -> None:
    w.uint8(level)
    w.string(name)
    w.string(message)
    w.string(hardware_id)
    w.uint32(len(values))
    for key, value in values:
        w.string(key)
        w.string(value)


DEFAULT_STATUSES = (
    (0, "motor", "ok", "hw-1", (("temp", "41.5"), ("rpm", "1200"))),
    (2, "battery", "low voltage", "", ()),
)


def diagnostic_array(
    statuses=DEFAULT_STATUSES,
    sec: int = 7,
    nanosec: int = 8,
    frame_id: str = "",
    **kw,
) -> bytes:
    w = CdrWriter(**kw)
    w.header(sec, nanosec, frame_id)
    w.uint32(len(statuses))
    for status in statuses:
        _status(w, *status)
    return w.getvalue()


def diagnostic_status(status=DEFAULT_STATUSES[0], **kw) -> bytes:
    w = CdrWriter(**kw)
    _status(w, *status)
    return w.getvalue()


# 3x2 bgr8 image, rows padded from 9 to 12 bytes with 0xEE garbage
BGR_PADDED_PIXELS = [
    [(255, 0, 0), (0, 255, 0), (0, 0, 255)],
    [(10, 20, 30), (40, 50, 60), (70, 80, 90)],
]


def bgr_padded_data(pad: bytes = b"\xee\xee\xee") -> bytes:
    rows = []
    for row in BGR_PADDED_PIXELS:
        rows.append(bytes(c for r, g, b in row for c in (b, g, r)) + pad)
    return b"".join(rows)
