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

Run deterministic, episode-clock QA over robotics recordings—catching frozen,
black, or blurry cameras, idle episode heads/tails, gripper no-ops, timestamp
drift, joint spikes, and action-chunk boundary jumps—without an LLM.

Pass `dc.checks.robotics()` to `.map()` to get a `RoboticsCheck` column
(`status`, `rules`, `details`, `windows`, `total_windows`, `abstained`, `error`), or call
`dc.checks.check_episode()` directly on a single episode. Camera sampling
defaults to adaptive `num_frames=None` (minimum 16 frames, scaled per camera to
cover the smallest positive `min_*_s` threshold up to 512 frames).

```python
import datachain as dc

checked = (
    dc.read_lerobot("hf://datasets/lerobot/pusht")
    .settings(parallel=True)
    .map(qa=dc.checks.robotics(max_vel=10.0, min_frozen_s=1.0))
    .save("pusht_qa")
)

passed = checked.filter(
    (dc.C("qa.status") == "pass") & (dc.func.array.length("qa.abstained") == 0)
)
frozen = checked.filter(dc.func.array.contains("qa.rules", "frozen_camera"))
```

::: datachain.checks.RoboticsCheck

::: datachain.checks.RoboticsCheckSpec

::: datachain.checks.robotics

::: datachain.checks.check_episode
