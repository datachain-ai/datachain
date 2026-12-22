# Hdf5Episode

`Hdf5Episode` represents one episode group inside an HDF5 file (`*.h5`, `*.hdf5`),
created by [`read_hdf5`](../datachain.md#datachain.lib.dc.hdf5.read_hdf5) (requires
`pip install 'datachain[hdf5]'`). It supports auto-detected `aloha`, `robomimic`,
`isaac_lab`, and `generic` layouts, storing only episode metadata in the chain while
`read_dataset()` performs lazy hyperslab reads on demand without holding open file
handles.

```python
import datachain as dc

episodes = dc.read_hdf5("s3://bucket/robomimic/", profile="robomimic")
for (ep,) in episodes.limit(1).to_iter("episode"):
    actions = ep.read_dataset("actions", start=0, stop=10)
```

::: datachain.lib.hdf5.Hdf5Episode

::: datachain.lib.hdf5.Hdf5DatasetMeta
