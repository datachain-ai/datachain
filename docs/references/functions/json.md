# JSON Functions

Functions for extracting typed values from JSON string columns.

`func.json_extract` is available directly on `datachain.func` as an alias for
`func.json.extract`.

!!! note
    In Studio, JSON documents containing integer literals outside 64-bit bounds
    (`[-2**63, 2**64 - 1]`) are rejected as invalid JSON and return `None`.

::: datachain.func.json
