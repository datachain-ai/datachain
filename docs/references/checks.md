# Checks

`datachain.checks` catches everyday data issues—leaked secrets, PII, benchmark
canaries, custom regex rules, JSON that fails a Pydantic schema, and broken
media files—fast, in parallel, and without an LLM.

Checking every row with a model is slow and expensive. Run zero-token checks
first, filter millions of saved rows at database speed, and save LLM calls
for rows that actually need judgment in [`datachain.evals`](evals.md) or
[`datachain.llm`](llm.md).

Pass any check to `.map()` to get a `Check` column (`status`, `rules`,
`details`, `error`).

```python
import datachain as dc

checked = (
    dc.read_values(text=["Normal reply", "Oops: sk-live1234567890abcdefghij"])
    .settings(parallel=True)
    .map(leak=dc.checks.secrets("text"))
    .save("checked")
)
# [Check(status="pass", rules=[], details=[], error=None),
#  Check(status="fail", rules=["openai"], details=["openai@offset 6"], error=None)]

# Filter by status or matched rule at database speed, then grade clean rows:
openai_leaks = checked.filter(dc.func.array.contains("leak.rules", "openai"))
failed = checked.filter(dc.C("leak.status") == "fail")
errors = checked.filter(dc.C("leak.status") == "error")
flagged_or_error = checked.filter(dc.C("leak.status") != "pass")
scored = (
    checked.filter(dc.C("leak.status") == "pass")
    .settings(llm="openai/gpt-4o-mini")
    .map(grade=dc.evals.judge("text", "Is the reply helpful?"))
)
```

::: datachain.checks.Check

::: datachain.checks.CheckSpec

::: datachain.checks.secrets

::: datachain.checks.canary

::: datachain.checks.pii

::: datachain.checks.patterns

::: datachain.checks.schema

::: datachain.checks.media

## Robotics Checks

`dc.checks.robotics()` runs deterministic, episode-clock QA over robotics
recordings (no LLM required) and adds a `RoboticsCheck` column to your chain
(or call `dc.checks.check_episode()` directly on one episode).

```python
import datachain as dc

checked = (
    dc.read_lerobot("hf://datasets/lerobot/pusht")
    .settings(parallel=True)
    .map(qa=dc.checks.robotics(max_vel=10.0, min_frozen_s=1.0))
    .save("pusht_qa")
)
checked.show(3)
```

```text
    uid      qa.status  qa.rules           qa.abstained            qa.total_windows  qa.windows
0   ep_0001  pass       []                 []                      0                 []
1   ep_0002  fail       ["frozen_camera"]  []                      1                 [TimeWindow(reason="frozen_camera", start_s=4.0, end_s=6.5, ...)]
2   ep_0003  pass       []                 ["gripper_noop: ..."]   0                 []
```

- **`qa.status`:** `"fail"` if any check emitted a failing [`TimeWindow`](data-types/timewindow.md), `"error"` if a check errored with no findings, `"pass"` otherwise.
- **`qa.windows` / `qa.total_windows`:** Failing time intervals with stream names and source `File` pointers (`windows` capped at 64 per episode; `total_windows` is the uncapped count).
- **`qa.abstained`:** Checks that could not run on that row (e.g. missing optional signal or too few samples). They do **not** flip `status` to `"fail"`, so require `array.length("qa.abstained") == 0` when you need full check coverage:

```python
passed = checked.filter(
    (dc.C("qa.status") == "pass") & (dc.func.array.length("qa.abstained") == 0)
)
frozen = checked.filter(dc.func.array.contains("qa.rules", "frozen_camera"))
```

### Built-in checks

When `checks=None`, all 9 checks run if both `frames_col` and `videos_col` are
set (only camera checks if `frames_col=None`; only signal checks if
`videos_col=None`).

| Check | Input | What it detects (default threshold) |
|---|---|---|
| `frozen_camera` | `videos` | Consecutive sampled frames with near-zero pixel diff (`frozen_threshold=1.0`, `min_frozen_s=1.0`) |
| `black_camera` | `videos` | Dark / dead camera frames below mean luma (`black_threshold=10.0`, `min_black_s=0.5`) |
| `blur_camera` | `videos` | Out-of-focus / motion-blurred frames below Laplacian variance (`blur_threshold=50.0`, `min_blur_s=0.0`) |
| `idle_head` | `frames` (`observation.state`, `action`, `timestamp`) | Leading stagnant segment where state & action barely move (`min_idle_s=1.0`) |
| `idle_tail` | `frames` (`observation.state`, `action`, `timestamp`) | Trailing stagnant segment at episode end (`min_idle_s=1.0`) |
| `gripper_noop` | `frames` (`observation.state`, `action`, `timestamp`) | Commanded gripper change with no matching state response (`gripper_index=-1`, or `gripper_state_col` / `gripper_action_col`) |
| `timestamp_drift` | `frames` (`timestamp`) | Non-monotonic timestamps, large gaps, or duration mismatch (`max_dt_ratio=2.5`, `max_duration_mismatch_s=0.5`) |
| `joint_spikes` | `frames` (`observation.state`, `timestamp`) | Joint velocity spikes (`max_vel=10.0`) or out-of-range values (`joint_limits=(lo, hi)`) |
| `action_chunk_boundary` | `frames` (`action`, `timestamp`) | Discontinuities at `chunk_size=16` action-chunk boundaries |

**What it does not check:** semantic task success, grasp quality, or
instruction following (use [`datachain.evals`](evals.md) /
[`datachain.llm`](llm.md) for semantic grading). Camera sampling defaults to
adaptive `num_frames=None` (minimum 16 frames, scaled per camera to cover the
smallest positive `min_*_s` threshold up to 512 frames).

::: datachain.checks.RoboticsCheck

::: datachain.checks.RoboticsCheckSpec

::: datachain.checks.robotics

::: datachain.checks.check_episode
