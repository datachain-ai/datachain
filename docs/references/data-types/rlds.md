# RldsEpisode

`RldsEpisode` is a metadata and lazy step accessor for a single episode in an RLDS/OXE
TFRecord shard, produced by
[`read_rlds`](../datachain.md#datachain.lib.dc.rlds.read_rlds).
It uses a pure-Python TFRecord reader (no TensorFlow required) with CRC32C verification.
Filter on episode metadata in SQL, then call `ep.read_steps(...)` to decode only the
requested step features on demand.

```python
import datachain as dc

episodes = dc.read_rlds("s3://bucket/droid_100/", anon=True)
for (ep,) in (
    episodes.filter(dc.C("episode.num_steps") > 50).limit(1).to_iter("episode")
):
    steps = ep.read_steps(columns=["action", "reward", "observation/state"])
```

::: datachain.lib.rlds.RldsEpisode
