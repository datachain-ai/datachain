# ZipVFile

`ZipVFile` reads files inside a ZIP archive using byte ranges, without
downloading the whole archive.

Use `process_zip` in a `gen()` step to turn a ZIP `File` into virtual `File`
rows backed by `ZipVFile`.

::: datachain.lib.file.ZipVFile

::: datachain.lib.zip.process_zip
