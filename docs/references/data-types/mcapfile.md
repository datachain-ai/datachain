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

## ROS 2 sensor models

`McapFile.messages()` and `McapSlice.messages()` skip eager decoding by default
(`decoder_factories=()`) so message scans and counts have zero decoding overhead.
Standard ROS 2 CDR sensor types convert on demand to typed models that save with a
dataset via `to_joint_state()`, `to_imu()`, `to_image()`, and `to_diagnostics()`,
or pass `decoder_factories=None` for best-effort ROS 2 auto-decoding. Only plain CDR
payloads of channels with a `ros2msg`, `ros2idl` or empty schema encoding are decoded.
`decode_ros2()` decodes a message on demand and fills its unset saved `decoded_json`,
`header_stamp_ns` and `frame_id`. If the message
already holds a custom decoder's output, `decoded` keeps it and each call decodes the
bytes again. A message of an unsupported type that only has `decoded_json` (e.g. read from
a saved dataset) returns the parsed JSON directly, without filling the header fields.

::: datachain.lib.mcap_ros2.RosJointState

::: datachain.lib.mcap_ros2.RosImu

::: datachain.lib.mcap_ros2.RosImage

::: datachain.lib.mcap_ros2.RosDiagnosticArray

::: datachain.lib.mcap_ros2.RosDiagnosticStatus

::: datachain.lib.mcap_ros2.Ros2CdrDecoderFactory
