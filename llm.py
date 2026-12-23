"""Shared LLM call: JSON-schema output plus a log line for every call.

Uses the Bedrock Converse API, which works for any Bedrock model. The default
model, Nova 2 Lite, doesn't accept Converse's outputConfig, so structured
output is done the portable way: one tool whose input schema is the JSON schema,
with toolChoice forcing the model to call it. The client is passed in, so unit
tests use a fake one with no AWS.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import Settings, aws_client

# Errors that a retry cannot fix (per Bedrock's error guidance).
NON_RETRYABLE = {"AccessDeniedException", "ValidationException", "ResourceNotFoundException"}


class LLMError(RuntimeError):
    def __init__(self, message: str, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


def make_bedrock_client(settings: Settings) -> Any:
    return aws_client(settings, "bedrock-runtime")


def log_call(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


def structured_call(client: Any, **kwargs: Any) -> dict[str, Any]:
    """One request whose reply must be a tool call matching `schema`. Raises LLMError otherwise."""
    return structured_call_with_usage(client, **kwargs)[0]


def structured_call_with_usage(
    client: Any,
    *,
    model: str,
    system: str,
    user: str,
    schema: dict[str, Any],
    max_tokens: int,
    purpose: str,
    log_path: Path,
    tool_name: str = "record_result",
    tool_description: str = "Record the result.",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Like structured_call, but also returns the log record (tokens, latency) for the answer log."""
    started = time.perf_counter()
    record: dict[str, Any] = {"ts": datetime.now(timezone.utc).isoformat(), "purpose": purpose, "model": model}
    try:
        try:
            response = client.converse(
                modelId=model,
                system=[{"text": system}],
                messages=[{"role": "user", "content": [{"text": user}]}],
                # Temperature 0 so eval runs and tagging are repeatable.
                inferenceConfig={"maxTokens": max_tokens, "temperature": 0},
                toolConfig={
                    "tools": [{"toolSpec": {"name": tool_name, "description": tool_description, "inputSchema": {"json": schema}}}],
                    "toolChoice": {"tool": {"name": tool_name}},
                },
            )
        except Exception as e:
            code = getattr(e, "response", {}).get("Error", {}).get("Code", "")
            raise LLMError(f"{purpose}: {code or type(e).__name__}: {e}", retryable=code not in NON_RETRYABLE) from e

        usage = response.get("usage", {})
        record.update(
            stop_reason=response.get("stopReason"),
            input_tokens=usage.get("inputTokens"),
            output_tokens=usage.get("outputTokens"),
        )
        if response.get("stopReason") != "tool_use":
            # max_tokens cuts the JSON off; content_filtered / guardrail_intervened carry none.
            raise LLMError(f"{purpose}: stopReason={response.get('stopReason')}")
        for block in response["output"]["message"]["content"]:
            tool = block.get("toolUse")
            if tool and tool.get("name") == tool_name:
                if not isinstance(tool.get("input"), dict):
                    raise LLMError(f"{purpose}: tool input is not an object")
                record["ok"] = True
                record["latency_ms"] = round((time.perf_counter() - started) * 1000)
                return tool["input"], record
        raise LLMError(f"{purpose}: no {tool_name} call in reply")
    except LLMError as e:
        record.update(ok=False, error=str(e)[:300])
        raise
    finally:
        record["latency_ms"] = round((time.perf_counter() - started) * 1000)
        log_call(log_path, record)
