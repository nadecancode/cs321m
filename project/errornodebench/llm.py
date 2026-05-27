"""Thin wrapper around litellm for structured-output calls.

We route through litellm so the benchmark can compare consolidators / judges
across providers (Anthropic, OpenAI, Gemini, etc.) without changing call
sites. The pattern is: build messages, hand a pydantic class to
`response_format`, parse the JSON returned in the first text block.

The `LLMConfig` adds per-call `api_base` / `api_key` overrides so a local
OpenAI-compatible proxy (e.g. ../mgpt serving `gpt-5.5` at
`http://localhost:8080/v1`) can be used by passing
`LLMConfig(model="openai/gpt-5.5", api_base="http://localhost:8080/v1")`.

The mgpt-served names (`gpt-5.5`, `gpt-5.4`, `gpt-5.3-codex`,
`gpt-5.3-codex-spark`) are auto-detected: if you pass one of them as a bare
string or with the `openai/` prefix, `MGPT_BASE_URL` is used as the base URL.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Optional, Type, TypeVar

import litellm
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


# Client-facing slot names mgpt accepts on /v1/chat/completions.
# Keep in sync with mgpt/src/mgpt/config.py:961 (map_model).
MGPT_MODELS = {
    "gpt-5.5",
    "gpt-5.4",
    "gpt-5.3-codex",
    "gpt-5.3-codex-spark",
}


@dataclass
class LLMConfig:
    """Per-call routing config — model + optional base URL + key.

    `model` follows litellm's provider-prefixed format (e.g.
    `openai/gpt-5.5`, `anthropic/claude-opus-4-7`). If you pass a bare mgpt
    slot name like `gpt-5.5`, we auto-prefix `openai/` and use
    `MGPT_BASE_URL` from the environment.
    """

    model: str
    api_base: Optional[str] = None
    api_key: Optional[str] = None

    @classmethod
    def resolve(cls, model: str) -> "LLMConfig":
        # bare mgpt slot? e.g. "gpt-5.5"
        if model in MGPT_MODELS:
            return cls(
                model=f"openai/{model}",
                api_base=os.environ.get("MGPT_BASE_URL"),
                # mgpt doesn't auth /v1/chat/completions, but litellm
                # insists on a non-empty key.
                api_key=os.environ.get("OPENAI_API_KEY") or "mgpt-local",
            )
        # already-prefixed mgpt slot? e.g. "openai/gpt-5.5"
        m = re.match(r"^openai/(.+)$", model)
        if m and m.group(1) in MGPT_MODELS:
            return cls(
                model=model,
                api_base=os.environ.get("MGPT_BASE_URL"),
                api_key=os.environ.get("OPENAI_API_KEY") or "mgpt-local",
            )
        # everything else — litellm reads provider keys from the env
        return cls(model=model)


def _strip_code_fence(raw: str) -> str:
    """Some providers wrap JSON in ```json ... ``` fences."""
    s = raw.strip()
    if s.startswith("```"):
        s = s.removeprefix("```")
        if s.lower().startswith("json"):
            s = s[4:]
        s = s.lstrip()
        if s.endswith("```"):
            s = s[: -3]
    return s.strip()


def _build_schema_prompt(user: str, response_model: Type[BaseModel]) -> str:
    """Inline the JSON schema into the prompt so providers that don't honor
    `response_format=json_schema` (notably the upstream ChatGPT API that mgpt
    proxies for) still produce the exact field names we need."""
    schema = response_model.model_json_schema()
    return (
        f"{user}\n\n"
        "Reply with ONLY a JSON object — no prose, no markdown fences — "
        "matching this JSON Schema exactly. Use the field names from "
        "the schema verbatim; do not invent synonyms.\n\n"
        f"{json.dumps(schema, indent=2)}"
    )


def structured_call(
    *,
    model: str,
    system: str,
    user: str,
    response_model: Type[T],
    temperature: float = 0.0,
    max_tokens: int = 4000,
    max_retries: int = 1,
    seed: int | None = None,
) -> T:
    """Call `model` and parse the response as `response_model`.

    We send `response_format={"type": "json_object"}` (the lowest common
    denominator that mgpt's upstream honors) and inline the schema in the
    prompt. On a validation failure we retry once with the pydantic error
    fed back in — this catches the common "model renamed `steps` to
    `trajectory`" failure mode without aborting the whole run.
    """
    cfg = LLMConfig.resolve(model)
    schema_user = _build_schema_prompt(user, response_model)

    last_error: str | None = None
    last_raw: str | None = None
    for attempt in range(max_retries + 1):
        user_msg = schema_user
        if last_error is not None:
            user_msg = (
                f"{schema_user}\n\n"
                "Your previous reply failed validation:\n"
                f"  raw: {last_raw[:600] if last_raw else '(empty)'}\n"
                f"  error: {last_error}\n"
                "Return a JSON object that matches the schema exactly."
            )

        kwargs: dict = dict(
            model=cfg.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_msg},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
        if cfg.api_base:
            kwargs["api_base"] = cfg.api_base
        if cfg.api_key:
            kwargs["api_key"] = cfg.api_key
        if seed is not None:
            kwargs["seed"] = seed

        resp = litellm.completion(**kwargs)
        raw = resp.choices[0].message.content or ""
        last_raw = raw
        try:
            data = json.loads(_strip_code_fence(raw))
            return response_model.model_validate(data)
        except (json.JSONDecodeError, Exception) as e:
            last_error = f"{type(e).__name__}: {e}"
            if attempt == max_retries:
                raise RuntimeError(
                    f"structured_call failed after {attempt + 1} attempts. "
                    f"Last error: {last_error}\nLast raw: {raw[:1000]}"
                ) from e

    # unreachable — the loop either returns or raises
    raise RuntimeError("structured_call: unreachable")
