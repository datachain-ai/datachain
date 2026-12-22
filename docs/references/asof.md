# ASOF Alignment

`datachain.lib.asof` aligns multi-rate sensor streams (such as IMU, joint state, or
camera timestamps) within a single episode inside `.map()` or UDFs, summarizes clock
drift, and emits [`TimeWindow`](data-types/timewindow.md) gap intervals.

> **Note:** This module is a temporary in-memory Python/NumPy workaround while
> DataChain's SQLite backend lacks native `ASOF JOIN`.

```python
import numpy as np
from datachain.lib.asof import asof_align

cam_ts = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
imu_ts = np.array([0.0, 0.08, 0.39])
imu_vals = np.array([1.0, 2.0, 3.0])

aligned = asof_align(
    cam_ts,
    imu_ts,
    imu_vals,
    direction="backward",
    tolerance=0.05,
)

summary = aligned.summary()
gaps = aligned.gap_windows(
    min_gap_duration=0.1,
    clock="episode",
    streams="imu",
    uid="ep_001",
)
```

::: datachain.lib.asof.asof_align

::: datachain.lib.asof.AsofAlignment

::: datachain.lib.asof.AsofDriftSummary

::: datachain.lib.asof.asof_drift_summary

::: datachain.lib.asof.asof_gap_windows
