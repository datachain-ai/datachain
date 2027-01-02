# Create and Run Jobs

Write and execute DataChain scripts directly in Studio to process data from your connected storage.

## Prerequisites

- Connected storage (S3, GCS, Azure Blob Storage, or other supported storage)
- Storage credentials configured in account settings
- Access to DataChain Studio workspace

## Writing Your Script

### 1. Access the Editor

In DataChain Studio, open the code editor through `Data` tab in the topbar to write your DataChain script. You'll see connected storages listed in the left sidebar.

### 2. Write DataChain Code

Write your data processing script using DataChain operations:

```python
import datachain as dc

# Process data from connected storage
dc.read_storage("gs://datachain-demo").save("datachain-demo")
```

### Basic Operations Example

```python
import datachain as dc

# Read from storage and process
chain = (
    dc.read_storage("s3://my-bucket/images/")
    .filter(dc.C("file.size") > 1000)
    .mutate(ext=dc.func.path.file_ext("file.path"))
    .save("processed_images")
)

print(f"Processed {chain.count()} files")
```

### Working with Multiple Storages

```python
import datachain as dc

# Access different connected storages
source_data = dc.read_storage("s3://source-bucket/data/")
reference_data = dc.read_json("gs://reference-bucket/metadata/*.json")

# Process and combine by matching file stem to metadata id
result = source_data.merge(
    reference_data,
    on=dc.func.path.file_stem("file.path"),
    right_on="id",
).save("combined_data")
```

## Configuring Run Settings

Click the run settings button to configure your job execution parameters.

### Python Version

Select the Python version for your job environment:
- Python 3.13 (default)
- Python 3.12
- Python 3.11

### Max Workers

The largest number of workers (machines) the job can use while it runs.

A job starts on one worker, unless its script header or the `DATACHAIN_JOB_WORKERS` environment variable sets a different start count. When a Python operation asks for more with `settings(workers=...)`, the job adds workers up to this number, as far as the cluster has room.

With the field empty, the job keeps the workers it started with. The value cannot be higher than the worker limit of the compute cluster.

See [Distributed Execution](../../../guide/scaling.md#distributed-execution) for how workers, tasks and `parallel` work together.

### Priority

Set job queue priority:
- **0-5**: Lower numbers run first when several jobs are queued; 0 is the highest priority
- **5**: Default priority
- Use a lower number for time-sensitive jobs

### Requirements.txt

Specify additional Python packages needed for your job:

```text
pandas==2.0.0
pillow>=9.0.0
requests
torch==2.0.1
```

### Environment Variables

Set environment variables for your script:

```text
AWS_REGION=us-east-1
BATCH_SIZE=1000
LOG_LEVEL=INFO
MODEL_VERSION=v2.1
```

### Override Credentials

By default, jobs use team credentials for storage access. You can override with:
- **Using team defaults**: Use configured team credentials
- **Custom credentials**: Select specific credentials for this job

### Attached Files

Upload additional files needed by your job (currently disabled in standard plan).

## Running Your Job

### Submit for Execution

1. Write your DataChain script in the editor
2. Click the run settings button (gear icon)
3. Configure Python version, max workers, and priority
4. Add any required packages or environment variables
5. Click `Apply settings`
6. Click the run button to execute

Your job will be queued and executed with the specified configuration.

### Execution Process

1. **QUEUED**: Job enters the execution queue based on priority
2. **INIT**: Python environment is set up with specified version and requirements
3. **RUNNING**: Your DataChain script executes on its workers
4. **COMPLETE**: Results are saved and available in the data table

## Viewing Results

After job completion:

### Data Table

Results appear in the data table below your script:
- View processed files and their properties
- Sort and filter results
- Examine file paths, sizes, and metadata
- Download data if needed

### Saved Datasets

Access saved datasets by name:
```python
import datachain as dc

# Later access to saved results
saved_dc = dc.read_dataset("processed_images")
```

## Common Patterns

### Processing Images

```python
import datachain as dc
from pydantic import BaseModel


class ImageSummary(BaseModel):
    path: str
    size: int
    extension: str


def summarize_image(path: str, size: int) -> ImageSummary:
    return ImageSummary(
        path=path,
        size=size,
        extension=path.rsplit(".", 1)[-1],
    )


chain = (
    dc.read_storage("s3://images/", type="image")
    .filter((dc.C("file.path").glob("*.jpg")) | (dc.C("file.path").glob("*.png")))
    .map(summary=summarize_image, params=["file.path", "file.size"])
    .save("image_catalog")
)
```

### Data Quality Checks

```python
from datetime import datetime, timezone
import datachain as dc

chain = (
    dc.read_storage("gs://data-lake/")
    .filter(dc.C("file.size") > 0)  # Non-empty files
    .filter(
        dc.C("file.last_modified") > datetime(2024, 1, 1, tzinfo=timezone.utc)
    )  # Recent files
    .save("validated_data")
)
```

### Batch Processing

```python
import datachain as dc


def transform_batch(file: list[dc.File]) -> list[str]:
    return [transform_function(f) for f in file]


# Process data in batches with batch_map()
processed = (
    dc.read_storage("s3://large-dataset/")
    .batch_map(result=transform_batch, batch=1000)
    .save("processed_dataset")
)
print(f"Processed {processed.count()} files")
```

### Skipping Execution

Call `dc.skip_execution()` to end a job early when it has nothing to do, for example when no new data arrived since the last run:

```python
import datachain as dc

if not has_new_data():
    dc.skip_execution("No new data since the last run")
```

The rest of the script doesn't run, and the job completes instead of failing, with the message shown as the reason. Datasets the job saved before that are kept. Call it from the script itself, not from a UDF. Inside a `try` block that catches `Exception`, it doesn't skip the job.

In a pipeline, every job that depends on the skipped job, directly or through other jobs, is skipped too, even if it also depends on jobs that completed. The other jobs keep running, and the run completes unless one of them fails or is canceled.

`dc.skip_execution()` raises `dc.DataChainSkipException`. A script can do the same by exiting with code 99, for example `exit 99` in a shell script.

## Troubleshooting

### Common Issues

#### Package Import Errors
- Add missing packages to `requirements.txt`
- Verify package names and versions are correct
- Check for compatible package versions

#### Storage Access Errors
- Verify storage credentials are configured
- Check storage paths are correct and accessible
- Ensure team has necessary permissions

#### Memory Errors
- Reduce batch size in your processing
- Ask for more workers with `settings(workers=...)` to spread the load
- Process data in smaller chunks

#### Timeout Errors
- Optimize your processing code
- Reduce amount of data being processed
- Consider splitting into multiple jobs

### Debugging Tips

1. **Start Simple**: Test with small data samples first
2. **Check Logs**: Review job logs in the monitor tab
3. **Verify Storage**: Ensure connected storage is accessible
4. **Test Locally**: Test scripts locally when possible
5. **Use Print Statements**: Add logging to track progress

## Next Steps

- Learn how to [monitor running jobs](monitor-jobs.md)
- Set up a [team](../teams/index.md)
- Explore [DataChain operations](../../../references/datachain.md)
