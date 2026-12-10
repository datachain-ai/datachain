from typing import ClassVar

from pydantic import BaseModel


class Usage(BaseModel):
    """Token counts and model name for a single LLM call.

    Emitted as a second column when ``include_usage=True``.
    ``output_tokens`` is always 0 for embeddings. ``model`` is the provider's
    reported model name (shows which ``fallback`` answered), or ``""``.
    """

    _version: ClassVar[int] = 1

    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
