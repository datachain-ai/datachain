"""Extract bounding boxes from Open Images JPG + JSON file pairs.

Demonstrates joining paired image and annotation files with
`.merge(..., validate="1:1")` and expanding per-image detections with
`.flat_map(..., index="detect_idx")` while keeping real `ImageFile`
references intact.
"""

import json
from collections.abc import Iterator

import datachain as dc
from datachain import model

SOURCE = "gs://datachain-demo/openimages-v6-test-jsonpairs/"


def extract_bboxes(
    file: dc.ImageFile,
    right_file: dc.TextFile,
) -> Iterator[model.BBox]:
    img = file.read()
    detections = json.loads(right_file.read()).get("detections", [])

    for detect in detections:
        yield model.BBox.from_albumentations(
            [detect[k] for k in ("XMin", "YMin", "XMax", "YMax")],
            img_size=(img.width, img.height),
        )


if __name__ == "__main__":
    images = dc.read_storage(SOURCE, type="image", anon=True).filter(
        dc.C("file.path").glob("*.jpg")
    )
    annotations = dc.read_storage(SOURCE, type="text", anon=True).filter(
        dc.C("file.path").glob("*.json")
    )

    (
        images.merge(
            annotations,
            on=dc.func.path.file_stem(images.c("file.path")),
            right_on=dc.func.path.file_stem(annotations.c("file.path")),
            inner=True,
            validate="1:1",
        )
        .settings(cache=True, parallel=True)
        .flat_map(bbox=extract_bboxes, index="detect_idx")
        .select("file", "detect_idx", "bbox")
        .show()
    )
