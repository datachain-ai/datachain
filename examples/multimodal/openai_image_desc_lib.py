"""Describe images from cloud storage using `datachain.llm`.

Uses `dc.read_storage(..., type="image")` with `.settings(llm=...)` and
`dc.llm.complete(..., on_error="null")` + `dc.llm.usage()` to generate image
descriptions and track token usage without manual base64 encoding or SDK setup.

Requires: an OPENAI_API_KEY in the environment.
"""

import os
import sys

import datachain as dc

if not os.getenv("OPENAI_API_KEY"):
    print("This example requires an OpenAI API key")
    print("Add your key using the OPENAI_API_KEY environment variable.")
    sys.exit(1)

if __name__ == "__main__":
    (
        dc.read_storage("gs://datachain-demo/dogs-and-cats/", type="image", anon=True)
        .filter(dc.C("file.path").glob("*cat*.jpg"))
        .limit(10)
        .settings(llm="openai/gpt-4o", cache=True)
        .map(
            description=dc.llm.complete(
                "file",
                "What is in this image?",
                on_error="null",
            ),
            cost=dc.llm.usage(),
        )
        .save("cat-descriptions")
        .select("file.source", "file.path", "description", "cost")
        .show()
    )
