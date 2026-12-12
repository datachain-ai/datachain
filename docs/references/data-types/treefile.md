# TreeFile

`TreeFile` is a [`File`](file.md) with a relative export path (`relpath`), optional POSIX `mode`, and optional SHA-256 `digest`.
Build one with [`File.as_tree_file`](file.md#datachain.lib.file.File.as_tree_file) and export with [`DataChain.to_storage`](../datachain.md#datachain.lib.dc.DataChain.to_storage) (which defaults to `placement="relpath"` for `TreeFile` signals):

```python
import datachain as dc
from datachain import File, TreeFile


def to_tree(file: File) -> TreeFile:
    relpath = file.path.removeprefix("tasks/demo/")
    mode = 0o755 if relpath.endswith(".sh") else 0o644
    return file.as_tree_file(relpath, mode=mode, digest=file.content_digest())


dc.read_storage("s3://bucket/tasks/demo/").map(tree=to_tree).to_storage(
    "./out", signal="tree"
)
```

::: datachain.lib.tree_file.TreeFile
