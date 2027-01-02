
# Using DataChain Commands



DataChain is a command-line tool for wrangling unstructured AI data at scale. Use `datachain -h` to list all available commands.



## Typical DataChain Workflow



1.  **Authentication with Studio**


	- Use [`datachain auth login`](auth/login.md) to authenticate with Studio

	- Set your default team with [`datachain auth team`](auth/team.md)

	- View your token with [`datachain auth token`](auth/token.md)

	- List your saved tokens with [`datachain auth list`](auth/list.md)

	- Log out from Studio with [`datachain auth logout`](auth/logout.md)



2.  **Job Management**

	- Run jobs in Studio with [`datachain job run`](job/run.md)

	- Monitor job logs with [`datachain job logs`](job/logs.md)

	- Cancel running jobs with [`datachain job cancel`](job/cancel.md)

	- Check the compute clusters available for jobs, and the machine, region and capacity of each, with [`datachain job clusters`](job/clusters.md)


3.  **Datasets**

	- Inspect a saved dataset's versions, dependencies and script with [`datachain dataset describe`](dataset/describe.md)

	- Register existing Parquet, Lance, or CSV/TSV files as a versioned dataset with [`datachain dataset register`](dataset/register.md)


4.  **Maintenance**

	- Clean up temporary tables, failed versions, and outdated checkpoints with [`datachain gc`](gc.md)

	- Migrate legacy SQLite datasets to Parquet and reclaim disk space with [`datachain migrate`](migrate.md)
