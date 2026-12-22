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

!!! note "Diffing `McapMessage` and `RosImage` chains"
    `mcap` is optional (`McapFile | None`) on both `McapMessage` and `RosImage`, so `diff(..., deleted=True)` rejects keying on a subfield like `"msg.mcap.path"` or `"frame.mcap.path"`. Key on required fields — `on=["msg.topic", "msg.log_time"]` for `McapMessage` or `on=["frame.topic", "frame.log_time", "frame.message_index"]` for `RosImage` (paired with a top-level file key if combining multiple recordings) — or pass `deleted=False` / use `subtract()`. Deleted rows carry only the key fields, so read them by field (`msg.topic`): reading `msg` or `frame` itself raises `ValidationError`.

## ROS 2 sensor models

`messages()` skips eager decoding by default (`decoder_factories=()`). Convert
standard ROS 2 CDR messages on demand via `to_joint_state()`, `to_imu()`,
`to_image()`, `to_diagnostics()`, or `decode_ros2()`, or pass
`decoder_factories=None` for best-effort ROS 2 auto-decoding. `RosImage`
persists lightweight metadata and a pointer back to the source `McapFile`
(never raw pixel blobs), so `to_rgb()` works both in memory and lazily after
`.map()`, `.gen()`, or `.save()` / `read_dataset()`.

::: datachain.lib.mcap_ros2.RosJointState

::: datachain.lib.mcap_ros2.RosImu

::: datachain.lib.mcap_ros2.RosImage

::: datachain.lib.mcap_ros2.RosDiagnosticArray

::: datachain.lib.mcap_ros2.RosDiagnosticStatus

::: datachain.lib.mcap_ros2.RosKeyValue

::: datachain.lib.mcap_ros2.Ros2CdrDecoderFactory
