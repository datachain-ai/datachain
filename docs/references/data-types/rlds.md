# RldsEpisode

`RldsEpisode` is a metadata and lazy step accessor for a single episode in an RLDS/OXE
TFRecord shard, produced by
[`read_rlds`](../datachain.md#datachain.lib.dc.rlds.read_rlds).
It reads TensorFlow TFRecord files (`tf.train.Example` and `tf.train.SequenceExample`)
with masked CRC32C verification in pure Python with zero TensorFlow dependency.
Call `read_steps()` to seek directly to the episode's byte offset and decode only the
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
