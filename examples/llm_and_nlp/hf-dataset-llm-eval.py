"""Evaluate chatbot dialogues from a Hugging Face dataset with `dc.evals.judge`.

Demonstrates reading a Hugging Face CSV dataset, running an LLM-as-judge pass with
token usage tracking, saving the results as a file-backed Parquet dataset via
`.save("hf-dialog-eval", to=...)`, and querying failures back from the saved dataset.

Requires: an ANTHROPIC_API_KEY in the environment (and optionally HF_TOKEN for
higher Hugging Face Hub rate limits).
"""

import os
import sys
import tempfile
from pathlib import Path

import datachain as dc

if not os.environ.get("ANTHROPIC_API_KEY"):
    print("This example requires an Anthropic API key")
    print("Add your key using the ANTHROPIC_API_KEY environment variable.")
    sys.exit(1)

MODEL = "anthropic/claude-haiku-4-5"
PROMPT = """
Was the bot's response helpful and successful in addressing the user's request?
Mark as pass if the bot gave a relevant, actionable answer; mark as fail if it
refused unnecessarily, missed the question, or ended prematurely.
"""


def main() -> None:
    with (
        tempfile.TemporaryDirectory() as tmpdir,
        dc.Session("hfdialogeval", in_memory=True),
    ):
        out_path = Path(tmpdir) / "hf-dialog-eval.parquet"

        # Evaluate dialogs from Hugging Face and save directly to a file-backed
        # Parquet dataset (versions, schema, and Score model are preserved).
        result = (
            dc.read_csv(
                "hf://datasets/infinite-dataset-hub/MobilePlanAssistant/data.csv",
                source=False,
            )
            .limit(10)
            .settings(llm=MODEL)
            .map(
                grade=dc.evals.judge(
                    "bot_response",
                    PROMPT,
                    context="user_input",
                    kind="pass_fail",
                ),
                cost=dc.llm.usage(),
            )
            .save("hf-dialog-eval", to=out_path)
        )

        errors = result.filter(dc.C("grade.status") == "error")
        if result.count() == errors.count():
            for (reason,) in errors.limit(3).to_iter("grade.reason"):
                print(reason)
            raise RuntimeError("All LLM judge requests failed.")

        # Read back from the registered file-backed dataset and inspect failures.
        saved = dc.read_dataset("hf-dialog-eval")
        failures = saved.filter(
            (dc.C("grade.status") == "ok") & (dc.C("grade.value") == 0.0)
        )
        print(f"Evaluated {saved.count()} dialogs ({failures.count()} failures)")
        failures.select("user_input", "grade.value", "grade.reason", "cost").show(3)


if __name__ == "__main__":
    main()
