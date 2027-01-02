# TimeWindow

`TimeWindow` is a shallowly frozen [`DataModel`](index.md#datachain.lib.data_model.DataModel)
representing an evidence interval `[start_s, end_s)` in a recording or dataset, with an
explicit clock domain (`"episode"`, `"log_ns"`, `"header_stamp"`, or `"utc_epoch"`).
Build windows directly or from [`McapSlice`](mcapfile.md#datachain.lib.mcap.McapSlice)
and [`VideoFragment`](videofile.md#datachain.lib.file.VideoFragment), then hand them off
to [Foxglove Studio](https://foxglove.dev) via `foxglove_url()` or export to
[Rerun](https://rerun.io) `.rrd` files via `to_rerun()`.

```python
import datachain as dc
from datachain.lib.mcap import McapSlice
from datachain.lib.time_window import to_rerun

mcap = dc.read_mcap("s3://my-bucket/logs/").to_values("mcap")[0]
sl = McapSlice(
    mcap=mcap,
    start=1_700_000_010_000_000_000,
    end=1_700_000_014_500_000_000,
    topics=["/cam_front/image_raw"],
)
win = dc.TimeWindow.from_mcap_slice(
    sl,
    reason="frozen_camera",
    severity="fail",
    measurements={"luma_delta": 0.0},
)

# Deep-link to the exact timestamp in Foxglove Studio (presigns cloud files automatically)
url = win.foxglove_url()

# Export one or more windows to a Rerun .rrd recording (requires `pip install rerun-sdk`)
win.to_rerun("ep_001_findings.rrd")
to_rerun([win], "campaign_findings.rrd")
```

!!! note "Diffing `TimeWindow` chains"
    `file` is optional (`File | None`), so `diff(..., deleted=True)` rejects keying on a subfield like `"win.file.path"`. Key on required fields such as `on=["win.uid", "win.start_s", "win.end_s", "win.reason"]`, or pass `deleted=False` / use `subtract()`. Deleted rows carry only the key fields, so read them by field (`win.uid`): reading `win` itself raises `ValidationError`.

::: datachain.lib.time_window.TimeWindow

::: datachain.lib.time_window.to_rerun
