---
title: API Reference
---

# API Reference

DataChain's API is organized into several modules:

- [DataChain](./datachain.md) - Core chain operations and dataset management
- [Data Types](./data-types/index.md) - Supported data types and schema definitions
    - [File](./data-types/file.md) - File handling and storage operations
    - [TreeFile](./data-types/treefile.md) - File in a directory tree
    - [TextFile](./data-types/textfile.md) - Text file
    - [ImageFile](./data-types/imagefile.md) - Image file
    - [VideoFile](./data-types/videofile.md) - Video file
    - [AudioFile](./data-types/audiofile.md) - Audio file
    - [TarVFile](./data-types/tarvfile.md) - Virtual file model for files extracted from tar archives
    - [ZipVFile](./data-types/zipvfile.md) - Virtual file reader for members inside ZIP archives
    - [ZarrStore](./data-types/zarrstore.md) - Zarr store, array, and lazy selection models
    - [McapFile](./data-types/mcapfile.md) - MCAP robotics recording file and slice models
    - [LeRobot](./data-types/lerobot.md) - LeRobot robotics episode source and frame models
    - [Hdf5Group](./data-types/hdf5.md) - HDF5 group and dataset metadata models
    - [RldsEpisode](./data-types/rlds.md) - RLDS / TFRecord robotics episode metadata and lazy step accessor
    - [ArrowRow](./data-types/arrowrow.md) - Working with Arrow-supported file
    - [BBox](./data-types/bbox.md) - Bounding box data type
    - [Pose](./data-types/pose.md) - Pose data type
    - [Segment](./data-types/segment.md) - Segment data type
    - [TimeWindow](./data-types/timewindow.md) - Evidence time window with Foxglove and Rerun viewer handoff
- [Python Operations](./udf.md) - Python functions and class-based operations
- [Functions](./func.md) - Built-in functions for data manipulation and analysis
- [LLM](./llm.md) - LLM operations over chain columns
- [Evals](./evals.md) - LLM judges, evaluation models, and eval analytics
- [Checks](./checks.md) - Fast deterministic data and safety checks
- [Torch](./torch.md) - PyTorch data loading utilities
- [Toolkit](./toolkit.md) - Functions for common DS/ML operations
