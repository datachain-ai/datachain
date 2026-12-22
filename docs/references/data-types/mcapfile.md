# McapFile

`McapFile` is a [`File`](file.md) holding an [MCAP](https://mcap.dev) robotics log.
`McapFile` and `McapSlice` rows are created by
[`read_mcap`](../datachain.md#datachain.lib.dc.mcap.read_mcap).

::: datachain.lib.mcap.McapFile

::: datachain.lib.mcap.McapSlice

::: datachain.lib.mcap.McapSummary

::: datachain.lib.mcap.McapTopic

::: datachain.lib.mcap.McapMetadata

::: datachain.lib.mcap.McapMessage

**Schema compatibility:** Saved `McapMessage@v1` datasets auto-upgrade on read
to `@v2` (including `map`, `merge`, `agg`, and re-save). Unioning an older `@v1`
dataset directly with `@v2` rows raises `UnionSchemaMismatchError` until the
`@v1` dataset is re-saved.

## ROS 2 sensor models

`McapFile.messages()` and `McapSlice.messages()` skip eager decoding by default
(`decoder_factories=()`) so message scans and counts have zero decoding overhead.
Standard ROS 2 CDR sensor types convert on demand to typed models in
`datachain.lib.mcap_ros2` via `to_joint_state()`, `to_imu()`, `to_image()`, and
`to_diagnostics()`, or pass `decoder_factories=None` for best-effort ROS 2
auto-decoding. Only plain CDR payloads of channels with a `ros2msg`, `ros2idl`
or empty schema encoding are decoded. `RosImage` persists only lightweight
image metadata (including `data_len`) to SQL so raw pixel blobs are never
written into metadata tables; decode pixels in memory with
`msg.to_image().to_rgb()`. `decode_ros2()` decodes a message on demand into a
full Python dict (including byte buffers and non-finite floats) without
mutating `McapMessage`, while `msg.decoded` returns the JSON-parsed payload
consistently before and after `.save()`.

::: datachain.lib.mcap_ros2.RosJointState

::: datachain.lib.mcap_ros2.RosImu

::: datachain.lib.mcap_ros2.RosImage

::: datachain.lib.mcap_ros2.RosDiagnosticArray

::: datachain.lib.mcap_ros2.RosDiagnosticStatus

::: datachain.lib.mcap_ros2.Ros2CdrDecoderFactory
