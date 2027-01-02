#!/usr/bin/env python
"""
File Generator Script using DataChain Delta

This script demonstrates:
1. Creating numbered text files in a 'test' directory
2. Using DataChain's delta flag for incremental dataset processing

Each execution:
- Creates a new numbered file in the 'test' directory
- Updates a DataChain dataset to track these files incrementally
"""

import time

from utils import generate_next_file

import datachain as dc


def process_file(file: dc.TextFile) -> tuple[str, str]:
    """Read file content and record processing timestamp in a single UDF pass."""
    return file.read(), time.strftime("%Y-%m-%d %H:%M:%S")


def process_files_with_delta() -> None:
    """
    Process files in the test directory using DataChain with delta mode.
    This demonstrates incremental processing - only new files are processed.
    """
    # Extract metadata (file_number) directly in SQL — or pass params=["file.path"]
    # to a metadata-only UDF — to avoid downloading file contents unnecessarily.
    # Collapse content reading and timestamping into a single .map() pass.
    chain = (
        dc.read_storage(
            "test/", type="text", update=True, delta=True, delta_on="file.path"
        )
        .filter(dc.C("file.path").glob("*.txt"))
        .mutate(
            file_number=dc.func.cast(
                dc.func.string.replace(
                    dc.func.path.file_stem("file.path"), "file-", ""
                ),
                int,
            )
        )
        .map(process_file, output=("content", "processed_at"))
        .save(name="test_files")
    )

    # Show information about the dataset
    print(f"\nProcessed files. Total records: {chain.count()}")
    print("\nDataset versions:")
    test_dataset = dc.datasets().filter(dc.C("name") == "test_files")

    for version in test_dataset.to_values("version"):
        print(f"- Version: {version}")

    # Show the last 3 records to demonstrate the incremental processing
    print("\nLatest files processed:")
    chain.order_by("file_number", descending=True).limit(3).show()


if __name__ == "__main__":
    # Generate a new file
    new_file = generate_next_file()
    print(f"Created new file: {new_file}")

    # Process all new files with delta update
    process_files_with_delta()
