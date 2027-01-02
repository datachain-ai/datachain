"""
To install the required dependencies:

  pip install "datachain[examples]"

Extract IPTC, EXIF, and XMP metadata from images in cloud storage using
`prefetch=0` and a typed Pydantic `BaseModel`.
"""

from typing import Any

from PIL import ExifTags, Image, IptcImagePlugin, TiffImagePlugin
from pydantic import BaseModel, Field

import datachain as dc


def cast(v: Any) -> Any:  # to JSON serializable types
    if isinstance(v, TiffImagePlugin.IFDRational):
        return float(v)
    if isinstance(v, tuple):
        return tuple(cast(t) for t in v)
    if isinstance(v, bytes):
        return v.decode(encoding="utf-8", errors="ignore")
    if isinstance(v, dict):
        return {kk: cast(vv) for kk, vv in v.items()}
    if isinstance(v, list):
        return [cast(kk) for kk in v]
    return v


class ImageDescription(BaseModel):
    xmp: dict[str, Any] = Field(default_factory=dict)
    exif: dict[str, Any] = Field(default_factory=dict)
    iptc: dict[str, Any] = Field(default_factory=dict)
    error: str = ""


def image_description(file: dc.ImageFile) -> ImageDescription:
    xmp: dict[str, Any] = {}
    exif: dict[str, Any] = {}
    iptc: dict[str, Any] = {}
    try:
        with file.open() as fd:
            img = Image.open(fd)
            xmp = img.getxmp() or {}
            img_exif = img.getexif()
            img_iptc = IptcImagePlugin.getiptcinfo(img)
    except Exception as err:  # noqa: BLE001
        return ImageDescription(error=str(err))

    if img_iptc:
        for k, v in img_iptc.items():
            iptc[str(k)] = cast(v)

    if img_exif:
        for k, v in img_exif.items():
            v = cast(v)
            if k in ExifTags.TAGS:
                exif[ExifTags.TAGS[k]] = v
            if k in ExifTags.GPSTAGS:
                exif[ExifTags.GPSTAGS[k]] = v

    return ImageDescription(xmp=xmp, exif=exif, iptc=iptc)


if __name__ == "__main__":
    (
        dc.read_storage("gs://datachain-demo/open-images-v6/", type="image", anon=True)
        .filter(dc.C("file.path").glob("*.jpg"))
        .limit(5000)
        .settings(parallel=True, prefetch=0)
        .map(description=image_description)
        .filter(
            (dc.C("description.xmp") != "{}")
            | (dc.C("description.exif") != "{}")
            | (dc.C("description.iptc") != "{}")
        )
        .show()
    )
