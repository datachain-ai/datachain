# TimeWindow

`TimeWindow` is an immutable [`DataModel`](index.md#datachain.lib.data_model.DataModel)
representing an evidence interval `[start_s, end_s)` in a recording or dataset, with an
explicit clock domain (`"episode"`, `"log_ns"`, `"header_stamp"`, or `"utc_epoch"`).
Build windows directly or from [`McapSlice`](mcapfile.md#datachain.lib.mcap.McapSlice)
and [`VideoFragment`](videofile.md#datachain.lib.file.VideoFragment), then hand them off
to [Foxglove Studio](https://foxglove.dev) via `foxglove_url()` or export to
[Rerun](https://rerun.io) `.rrd` files via `to_rerun()`.

```python
import datachain as dc
from datachain.lib.time_window import to_rerun

win = dc.TimeWindow(
    uid="ep_001",
    source="https://example.com/logs/ep_001.mcap",
    start_s=1700000010.0,
    end_s=1700000014.5,
    clock="utc_epoch",
    streams=["/cam_front/image_raw"],
    reason="frozen_camera",
    severity="fail",
)

# Deep-link to the exact timestamp in Foxglove Studio
url = win.foxglove_url()

# Export one or more windows to a Rerun .rrd recording (requires `pip install rerun-sdk`)
win.to_rerun("ep_001_findings.rrd")
to_rerun([win], "campaign_findings.rrd")
```

::: datachain.lib.time_window.TimeWindow

::: datachain.lib.time_window.to_rerun
