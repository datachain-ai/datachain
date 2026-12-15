# ZipVFile

`ZipVFile` reads files inside a ZIP archive using byte ranges, without
downloading the whole archive. If an HTTP server does not support byte ranges,
reading falls back to downloading the archive (enable `.settings(cache=True)`
to avoid re-downloading it per member).

Use `process_zip` in a `gen()` step to turn a ZIP `File` into virtual `File`
rows backed by `ZipVFile`:

```python
import datachain as dc
from datachain.lib.zip import process_zip

entries = (
    dc.read_storage("s3://bucket/archives/*.zip")
    .settings(prefetch=0)
    .gen(file=process_zip)
)
```

::: datachain.lib.file.ZipVFile

::: datachain.lib.zip.process_zip
