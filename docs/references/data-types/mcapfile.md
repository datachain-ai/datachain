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

`messages()` skips eager decoding by default (`decoder_factories=()`). Convert
standard ROS 2 CDR messages on demand via `to_joint_state()`, `to_imu()`,
`to_image()`, `to_diagnostics()`, or `decode_ros2()`, or pass
`decoder_factories=None` for best-effort ROS 2 auto-decoding. `RosImage`
persists only image metadata to SQL; decode pixel arrays in memory with
`msg.to_image().to_rgb()`.

::: datachain.lib.mcap_ros2.RosJointState

::: datachain.lib.mcap_ros2.RosImu

::: datachain.lib.mcap_ros2.RosImage

::: datachain.lib.mcap_ros2.RosDiagnosticArray

::: datachain.lib.mcap_ros2.RosDiagnosticStatus

::: datachain.lib.mcap_ros2.Ros2CdrDecoderFactory
