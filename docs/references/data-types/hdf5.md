# Hdf5Group

`Hdf5Group` represents one group inside an HDF5 file (`*.h5`, `*.hdf5`),
created by [`read_hdf5`](../datachain.md#datachain.lib.dc.hdf5.read_hdf5) (requires
`pip install 'datachain[hdf5]'`). It supports general-purpose HDF5 groups
(`generic`, root `/` or subgroups via `group=`) as well as auto-detected
`aloha`, `robomimic`, and `isaac_lab` layouts, storing only group and dataset
metadata in the chain while `read_dataset()` performs lazy hyperslab reads on
demand without holding open file handles.

```python
import datachain as dc

groups = dc.read_hdf5("s3://bucket/experiments/", group="/runs")
for (grp,) in groups.limit(1).to_iter("hdf5"):
    values = grp.read_dataset("measurements", start=0, stop=100)
```

::: datachain.lib.hdf5.Hdf5Group

::: datachain.lib.hdf5.Hdf5DatasetMeta
