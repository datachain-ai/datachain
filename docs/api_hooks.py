# ruff: noqa: INP001
def on_pre_build(**kwargs):
    import os

    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    # Skip if files already exist
    if os.path.exists("docs/openapi.json") and os.path.exists(
        "docs/studio/api/index.md"
    ):
        print("API docs already exist, skipping generation")
        return

    # Download OpenAPI spec
    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=1,
        respect_retry_after_header=False,
        status_forcelist=[408, 429, 500, 502, 503, 504],
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    response = session.get("https://studio.datachain.ai/api/openapi.json", timeout=30)
    response.raise_for_status()

    # Write to file
    print("Writing OpenAPI spec to docs/openapi.json")
    with open("docs/openapi.json", "w") as f:
        f.write(response.text)

    # Generate API docs using widdershins
    print("Generating API docs using widdershins")
    cmd = [
        "npx --yes widdershins@4.0.1",
        "docs/openapi.json",
        "-o docs/studio/api/index.md",
        "--language_tabs 'python:Python'",
        "--language_tabs 'shell:curl'",
        "--expandBody true",
        "--summary",
        "--shallowSchemas",
        "--omitBody",
        "--resolve",
        "--httpsnippet",
        "-u docs/templates",
        "--omitHeader",
    ]
    os.system(" ".join(cmd))  # noqa: S605
