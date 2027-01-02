from ultralytics import YOLO

import datachain as dc
from datachain.model.ultralytics import YoloBBoxes


def process_bboxes(yolo: YOLO, file: dc.ImageFile) -> YoloBBoxes:
    results = yolo(file.read(), verbose=False)
    return YoloBBoxes.from_results(results)


(
    dc.read_storage(
        "gs://datachain-demo/openimages-v6-test-jsonpairs/",
        type="image",
        anon=True,
    )
    .filter(dc.C("file.path").glob("*.jpg"))
    .limit(20)
    .setup(yolo=lambda: YOLO("yolo11n.pt"))
    .map(boxes=process_bboxes)
    .show()
)
