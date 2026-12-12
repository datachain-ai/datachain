import base64
import math
import mimetypes
from collections.abc import Sequence
from dataclasses import dataclass
from io import BytesIO
from typing import Any, Literal, get_args

from pydantic import BaseModel

from datachain.lib.file import (
    AudioFile,
    File,
    ImageFile,
    TextFile,
    VideoFile,
    VideoFragment,
    VideoFrame,
)
from datachain.llm.engine import LLMConfigError, LLMError

Media = Literal["text", "image", "document"]
MEDIA_VALUES = get_args(Media)

DEFAULT_FRAMES = 8
DEFAULT_MAX_EDGE = 768
JPEG_QUALITY = 85

ContentPart = dict[str, Any]


def validate_sampling(frames: int, max_edge: int) -> None:
    for name, value in (("frames", frames), ("max_edge", max_edge)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive int, got {value!r}")


def _data_uri(data: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


@dataclass(frozen=True)
class Text:
    text: str

    def as_part(self) -> ContentPart:
        return {"type": "text", "text": self.text}


@dataclass(frozen=True)
class Image:
    data: bytes
    mime: str

    def as_part(self) -> ContentPart:
        return {
            "type": "image_url",
            "image_url": {"url": _data_uri(self.data, self.mime)},
        }


@dataclass(frozen=True)
class Document:
    data: bytes
    mime: str

    def as_part(self) -> ContentPart:
        uri = _data_uri(self.data, self.mime)
        return {"type": "file", "file": {"file_data": uri, "format": self.mime}}


Content = Text | Image | Document


def _path_image_mime(file: File) -> str | None:
    mime = mimetypes.guess_type(file.path)[0]
    return mime if mime and mime.startswith("image/") else None


def _sniff_image_mime(data: bytes) -> str | None:
    from PIL import Image as PILImage

    try:
        with PILImage.open(BytesIO(data)) as img:
            fmt = img.format
    except Exception:  # noqa: BLE001 - any open failure just means "not an image"
        return None
    return f"image/{fmt.lower()}" if fmt else None


def _binary_error(what: str, suggest_type: bool) -> LLMError:
    fix = (
        "set type='image'/'document', or decode it to text first"
        if suggest_type
        else "decode it to text first"
    )
    return LLMError(f"cannot read {what} as text (it looks binary); {fix}")


def _read_text(file: File, suggest_type: bool = True) -> str:
    try:
        return file.read_text()
    except UnicodeDecodeError as e:
        raise _binary_error(f"'{file.path}'", suggest_type) from e


def _decode(data: bytes, suggest_type: bool = True) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as e:
        raise _binary_error("the bytes", suggest_type) from e


def _reject_direct_media(value: Any) -> None:
    if isinstance(value, (AudioFile, VideoFile)):
        raise LLMConfigError(
            f"{type(value).__name__} cannot be sent to the model directly; decode it "
            "first (e.g. a VideoFragment from video.get_fragment(start, end), video "
            "frames, or an audio transcript) and pass that column"
        )


def _as_text(value: Any, suggest_type: bool = True) -> Text:
    _reject_direct_media(value)
    if isinstance(value, ImageFile):
        raise LLMConfigError(f"cannot send {type(value).__name__} as text")
    if isinstance(value, File):
        return Text(_read_text(value, suggest_type))
    if isinstance(value, BaseModel):
        return Text(value.model_dump_json())
    if isinstance(value, bytes):
        return Text(_decode(value, suggest_type))
    return Text(str(value))


def _as_image(value: Any) -> Image:
    if isinstance(value, VideoFrame):
        return Image(value.read_bytes(format="jpg"), "image/jpeg")
    if isinstance(value, TextFile) or not isinstance(value, (File, bytes)):
        raise LLMConfigError(f"cannot send {type(value).__name__} as an image")
    data = value.read_bytes() if isinstance(value, File) else value
    mime = _path_image_mime(value) if isinstance(value, File) else None
    mime = mime or _sniff_image_mime(data)
    if mime is None:
        raise LLMError("the value is not a recognized image format")
    return Image(data, mime)


def _as_document(value: Any) -> Document:
    if isinstance(value, (ImageFile, TextFile)) or not isinstance(value, (File, bytes)):
        raise LLMConfigError(f"cannot send {type(value).__name__} as a document")
    data = value.read_bytes() if isinstance(value, File) else value
    if not data.startswith(b"%PDF-"):
        raise LLMError(
            "type='document' expects a PDF, but the value is not a PDF "
            "(convert it to PDF, or extract its text first)"
        )
    return Document(data, "application/pdf")


def resolve(
    value: Any, type_: Media | None = None, *, suggest_type: bool = True
) -> Content:
    """Resolve a column value to the modality the model receives.

    With no ``type_``, the value's type decides: image types become images and
    everything else becomes text. ``type_`` overrides the modality for raw
    ``bytes`` or an untyped ``File``.
    """
    _reject_direct_media(value)
    if type_ == "image":
        return _as_image(value)
    if type_ == "document":
        return _as_document(value)
    if type_ == "text":
        return _as_text(value, suggest_type=suggest_type)
    if isinstance(value, (ImageFile, VideoFrame)):
        return _as_image(value)
    return _as_text(value, suggest_type=suggest_type)


def _jpeg(array: Any, max_edge: int) -> Image:
    from PIL import Image as PILImage

    img = PILImage.fromarray(array)
    img.thumbnail((max_edge, max_edge))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=JPEG_QUALITY)
    return Image(buf.getvalue(), "image/jpeg")


def _video_content(
    fragment: VideoFragment,
    *,
    frames: int = DEFAULT_FRAMES,
    max_edge: int = DEFAULT_MAX_EDGE,
    label: str | None = None,
) -> list[Content]:
    """Sample ``frames`` evenly spaced frames from a ``VideoFragment``.

    Locates frames by presentation timestamp (handling variable frame rates
    and non-zero start times), resizes each to ``max_edge`` px JPEG, skips
    duplicate frames, and prefixes each with ``[label t=<seconds>s]``.
    Raises ``LLMError`` when ``start`` is past the video stream duration (when
    duration metadata is present).
    """
    from datachain.lib.video import _PastEOFError, _video_frames_at

    validate_sampling(frames, max_edge)
    start, end = fragment.start, fragment.end
    if not (math.isfinite(start) and math.isfinite(end)) or start < 0 or end <= start:
        raise LLMError(
            f"invalid video fragment range [{start}, {end}) for '{fragment.video.path}'"
        )
    step = (end - start) / frames
    stamps = [start + (i + 0.5) * step for i in range(frames)]
    label = label or "video"

    try:
        decoded = _video_frames_at(fragment.video, stamps, not_after=start)
    except _PastEOFError as exc:
        raise LLMError(
            f"video fragment range [{start}, {end}) is past the end of "
            f"'{fragment.video.path}' (duration {exc.duration:.2f}s)"
        ) from exc

    parts: list[Content] = []
    seen: set[float] = set()
    for time, array in decoded:
        if (key := round(time, 6)) in seen:
            continue
        seen.add(key)
        parts.append(Text(f"[{label} t={time:.2f}s]"))
        parts.append(_jpeg(array, max_edge))
    return parts


def resolve_parts(
    value: Any,
    type_: Media | None = None,
    *,
    frames: int = DEFAULT_FRAMES,
    max_edge: int = DEFAULT_MAX_EDGE,
    label: str | None = None,
) -> list[Content]:
    """Resolve a column value to content parts; ``VideoFragment`` expands to
    sampled frames when ``type_`` is unset. When ``label`` is given, text is
    prefixed with ``[label]`` and non-video media is preceded by ``[label]``."""
    if type_ is not None:
        return [resolve(value, type_)]
    if isinstance(value, VideoFragment):
        return _video_content(value, frames=frames, max_edge=max_edge, label=label)
    part = resolve(value, suggest_type=label is None)
    if label is None:
        return [part]
    if isinstance(part, Text):
        return [Text(f"[{label}]\n{part.text}")]
    return [Text(f"[{label}]"), part]


def to_text(value: Any) -> str:
    return _as_text(value, suggest_type=False).text


def _single_user_message(parts: list[ContentPart]) -> list[dict[str, Any]]:
    if all(p["type"] == "text" for p in parts):
        content: Any = "\n\n".join(p["text"] for p in parts)
        if not content.strip():
            raise LLMError(
                "cannot send an empty message; the input column rendered to "
                "empty text and there is no prompt"
            )
    else:
        content = parts
    return [{"role": "user", "content": content}]


def _format_messages(
    prompt: str | None,
    resolved: Sequence[Content],
    context: Any = None,
) -> list[dict[str, Any]]:
    parts: list[ContentPart] = []
    if prompt:
        parts.append(Text(prompt).as_part())
    parts.extend(p.as_part() for p in resolved)
    if context is not None and (ctx := to_text(context)):
        parts.append(Text(f"Context:\n{ctx}").as_part())
    return _single_user_message(parts)


def build_messages(
    prompt: str | None,
    value: Any,
    type_: Media | None = None,
    context: Any = None,
    *,
    frames: int = DEFAULT_FRAMES,
    max_edge: int = DEFAULT_MAX_EDGE,
) -> list[dict[str, Any]]:
    """Build a single-user-message chat payload, collapsing to plain text when
    nothing multimodal is present."""
    resolved = resolve_parts(value, type_, frames=frames, max_edge=max_edge)
    return _format_messages(prompt, resolved, context)


def build_multi_messages(
    prompt: str | None,
    items: Sequence[tuple[str, Any]],
    context: Any = None,
    *,
    frames: int = DEFAULT_FRAMES,
    max_edge: int = DEFAULT_MAX_EDGE,
) -> list[dict[str, Any]]:
    """Build a single-user-message chat payload from ordered ``(label, value)``
    inputs, skipping ``None`` entries."""
    resolved: list[Content] = []
    has_content = bool(prompt and prompt.strip())
    for label, value in items:
        if value is None:
            continue
        parts = resolve_parts(value, frames=frames, max_edge=max_edge, label=label)
        prefix = f"[{label}]\n"
        if any(
            not isinstance(p, Text) or p.text.removeprefix(prefix).strip()
            for p in parts
        ):
            has_content = True
        resolved.extend(parts)
    if not has_content and not (context is not None and to_text(context).strip()):
        raise LLMError(
            "cannot send an empty message; the input column rendered to "
            "empty text and there is no prompt"
        )
    return _format_messages(prompt, resolved, context)
