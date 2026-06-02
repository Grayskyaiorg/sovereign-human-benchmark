"""Async API adapters for all 5 LLM providers, with reasoning disabled.

URL construction convention:
  OpenAI / X.ai / Fireworks  — base_url ends at /v1, we append /chat/completions
  Anthropic                  — base_url is host only, we append /v1/messages
  Gemini                     — base_url is host only, we build /v1beta/models/{id}:generateContent
"""
from __future__ import annotations

import asyncio
import logging
from typing import Callable, Optional

import httpx

from .models import ModelConfig, ProviderType

logger = logging.getLogger("llm_bench.adapters")

ANTHROPIC_VERSION = "2023-06-01"
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


# ── Retry wrapper ─────────────────────────────────────────────────────

async def _retry_request(
    func,
    retries: int = 2,
    timeout: float = 60.0,
    log_cb: Optional[Callable[[str], None]] = None,
):
    last_exc = None
    for attempt in range(1 + retries):
        try:
            return await asyncio.wait_for(func(), timeout=timeout)
        except (httpx.HTTPStatusError, httpx.TimeoutException, asyncio.TimeoutError) as e:
            last_exc = e
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status and status not in RETRYABLE_STATUS:
                raise
            wait = min(2 ** attempt * 1.5, 30)
            msg = f"  Attempt {attempt+1} failed ({e}), retrying in {wait:.1f}s..."
            logger.warning(msg)
            if log_cb:
                log_cb(msg)
            await asyncio.sleep(wait)
    raise last_exc  # type: ignore[misc]


# ── OpenAI Chat Completions (also X.ai and Fireworks) ─────────────────
#
# Docs:
#   OpenAI:    https://api.openai.com/v1/chat/completions
#   X.ai:      https://api.x.ai/v1/chat/completions
#   Fireworks: https://api.fireworks.ai/inference/v1/chat/completions
#
# base_url should end at /v1  →  we append /chat/completions

async def _send_openai_compat(
    client: httpx.AsyncClient,
    config: ModelConfig,
    messages: list[dict],
    retries: int = 2,
    timeout: float = 60.0,
    log_cb: Optional[Callable[[str], None]] = None,
) -> str:
    """OpenAI-compatible chat completions — reasoning OFF.

    For vanilla OpenAI / X.ai: no reasoning params sent (GPT-4.1, Grok-3 have
    no built-in reasoning to disable).

    For Fireworks.ai: explicitly sends reasoning_effort="none" to disable
    thinking on models that default to reasoning-on (DeepSeek, Qwen3, etc.).
    Docs: https://docs.fireworks.ai/api-reference/post-completions
    """
    url = config.base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {config.api_key}",
        "Content-Type": "application/json",
    }
    body: dict = {
        "model": config.model_id,
        "messages": messages,
        "temperature": config.temperature,
        "top_p": config.top_p,
    }

    # OpenAI GPT-5+ series requires max_completion_tokens and rejects max_tokens.
    # GPT-4o also accepts max_completion_tokens, so it's safe for all OpenAI models.
    # X.ai and Fireworks still use max_tokens (OpenAI-compat).
    if config.provider_type == ProviderType.OPENAI.value:
        body["max_completion_tokens"] = config.max_tokens
    else:
        body["max_tokens"] = config.max_tokens

    # Fireworks: explicitly disable reasoning/thinking.
    # reasoning_effort="none" is the canonical disable; boolean false is
    # normalized to "none" internally.  We also send the Anthropic-compat
    # thinking param as belt-and-suspenders for models that use that path.
    if config.provider_type == ProviderType.FIREWORKS.value:
        body["reasoning_effort"] = "none"

    async def _do():
        resp = await client.post(url, json=body, headers=headers, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]

    return await _retry_request(_do, retries=retries, timeout=timeout, log_cb=log_cb)


# ── Anthropic Messages ────────────────────────────────────────────────
#
# Docs: POST https://api.anthropic.com/v1/messages
# base_url is host only → we append /v1/messages
# No thinking param included → extended thinking stays OFF

async def _send_anthropic(
    client: httpx.AsyncClient,
    config: ModelConfig,
    messages: list[dict],
    retries: int = 2,
    timeout: float = 60.0,
    log_cb: Optional[Callable[[str], None]] = None,
    thinking: bool = False,
    thinking_budget: int = 10000,
) -> str:
    """Anthropic Messages API.

    thinking=False (default): reasoning/thinking OFF — no thinking param sent.
    thinking=True: extended thinking ON — forces temperature=1, adds beta header
                   and thinking config.  Used by the grader.
    """
    url = config.base_url.rstrip("/") + "/v1/messages"
    headers = {
        "x-api-key": config.api_key,
        "anthropic-version": ANTHROPIC_VERSION,
        "Content-Type": "application/json",
    }
    system_text = ""
    conv_messages = []
    for msg in messages:
        if msg["role"] == "system":
            system_text = msg["content"]
        else:
            conv_messages.append({"role": msg["role"], "content": msg["content"]})

    body: dict = {
        "model": config.model_id,
        "messages": conv_messages,
        "max_tokens": config.max_tokens,
        # NOTE: Claude 4+ models reject temperature AND top_p together.
        # We send only temperature.
    }

    if thinking:
        headers["anthropic-beta"] = "interleaved-thinking-2025-05-14"
        body["temperature"] = 1  # MUST be 1 when thinking is enabled
        body["thinking"] = {
            "type": "enabled",
            "budget_tokens": thinking_budget,
        }
    else:
        body["temperature"] = config.temperature

    if system_text:
        body["system"] = system_text

    async def _do():
        resp = await client.post(url, json=body, headers=headers, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        texts = [b["text"] for b in data["content"] if b["type"] == "text"]
        return "\n".join(texts)

    return await _retry_request(_do, retries=retries, timeout=timeout, log_cb=log_cb)


# ── Google Gemini (native REST API) ───────────────────────────────────
#
# Docs: POST https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent
# base_url is host only → we build the full path
# Ref: https://ai.google.dev/gemini-api/docs/thinking
#
# Thinking config varies by model family:
#   Gemini 2.5 models: use thinkingBudget (integer token count)
#   Gemini 3.x+ models: use thinkingLevel (LOW / MEDIUM / HIGH)
#   Mixing them causes a 400 error.
#
# Pro models CANNOT fully disable thinking — minimum is LOW / small budget.
# Flash models CAN disable thinking with thinkingBudget=0.

def _gemini_thinking_config(model_id: str, thinking: bool) -> dict:
    """Build the correct thinkingConfig for a Gemini model.

    thinking=False: minimize thinking (for benchmarked test models).
    thinking=True:  maximize thinking (for grading).
    """
    model_lower = model_id.lower()
    is_pro = "pro" in model_lower

    # Detect model generation: "3.1", "3" → thinkingLevel; "2.5" → thinkingBudget
    # Gemini 3.x+ uses thinkingLevel; Gemini 2.5 uses thinkingBudget
    uses_thinking_level = True  # default for newer models
    if "2.5" in model_lower or "2.0" in model_lower:
        uses_thinking_level = False

    if uses_thinking_level:
        # Gemini 3.x+: thinkingLevel = LOW | MEDIUM | HIGH
        if thinking:
            return {"thinkingLevel": "HIGH"}
        elif is_pro:
            return {"thinkingLevel": "LOW"}  # Pro can't disable, use minimum
        else:
            return {"thinkingBudget": 0}  # Flash 3.x: can still use budget=0 to disable
    else:
        # Gemini 2.5: thinkingBudget (integer)
        if thinking:
            return {"thinkingBudget": 24576}  # generous budget for grading
        elif is_pro:
            return {"thinkingBudget": 1024}  # Pro can't disable, use small budget
        else:
            return {"thinkingBudget": 0}  # Flash: disable entirely


async def _send_gemini(
    client: httpx.AsyncClient,
    config: ModelConfig,
    messages: list[dict],
    retries: int = 2,
    timeout: float = 60.0,
    log_cb: Optional[Callable[[str], None]] = None,
    thinking: bool = False,
) -> str:
    """Google Gemini generateContent API.

    thinking=False (default): minimize thinking for benchmarked models.
    thinking=True: enable full thinking for grading.
    """
    base = config.base_url.rstrip("/")
    url = f"{base}/v1beta/models/{config.model_id}:generateContent"
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": config.api_key,
    }

    # Build contents array (Gemini uses "model" not "assistant")
    system_text = ""
    contents = []
    for msg in messages:
        if msg["role"] == "system":
            system_text = msg["content"]
        else:
            role = "model" if msg["role"] == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": msg["content"]}]})

    thinking_config = _gemini_thinking_config(config.model_id, thinking)

    body: dict = {
        "contents": contents,
        "generationConfig": {
            "temperature": config.temperature,
            "topP": config.top_p,
            "maxOutputTokens": config.max_tokens,
            "thinkingConfig": thinking_config,
        },
    }
    if system_text:
        body["systemInstruction"] = {"parts": [{"text": system_text}]}

    async def _do():
        resp = await client.post(url, json=body, headers=headers, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()

        # Defensive parsing — Gemini responses can vary in structure
        candidates = data.get("candidates", [])
        if not candidates:
            # Check for prompt-level errors (safety blocks, etc.)
            block_reason = data.get("promptFeedback", {}).get("blockReason", "")
            if block_reason:
                raise RuntimeError(f"Gemini blocked prompt: {block_reason}")
            raise RuntimeError(f"Gemini returned no candidates. Response: {str(data)[:300]}")

        candidate = candidates[0]
        finish_reason = candidate.get("finishReason", "")

        content = candidate.get("content", {})
        parts = content.get("parts", [])
        if not parts:
            raise RuntimeError(
                f"Gemini response has no content parts. "
                f"finishReason={finish_reason}. "
                f"This may mean maxOutputTokens ({config.max_tokens}) is too low "
                f"for the model's mandatory thinking overhead."
            )

        # Filter out thinking parts (marked with "thought": true)
        texts = [
            p["text"] for p in parts
            if "text" in p and not p.get("thought", False)
        ]
        if not texts:
            raise RuntimeError(
                f"Gemini returned only thinking parts, no text output. "
                f"Increase maxOutputTokens (currently {config.max_tokens})."
            )
        return "\n".join(texts)

    return await _retry_request(_do, retries=retries, timeout=timeout, log_cb=log_cb)


# ── Router ────────────────────────────────────────────────────────────

async def send_message(
    client: httpx.AsyncClient,
    config: ModelConfig,
    messages: list[dict],
    retries: int = 2,
    timeout: float = 60.0,
    log_cb: Optional[Callable[[str], None]] = None,
    thinking: bool = False,
    thinking_budget: int = 10000,
) -> str:
    """Route to the correct provider adapter.

    thinking/thinking_budget: used by Anthropic and Gemini; ignored for other providers.
    """
    pt = config.provider_type
    if pt == ProviderType.ANTHROPIC.value:
        return await _send_anthropic(
            client, config, messages, retries, timeout, log_cb,
            thinking=thinking, thinking_budget=thinking_budget,
        )
    elif pt == ProviderType.GEMINI.value:
        return await _send_gemini(
            client, config, messages, retries, timeout, log_cb,
            thinking=thinking,
        )
    elif pt in (ProviderType.OPENAI.value, ProviderType.XAI.value, ProviderType.FIREWORKS.value):
        return await _send_openai_compat(client, config, messages, retries, timeout, log_cb)
    else:
        raise ValueError(f"Unknown provider_type: {pt}")


# ── Connection test ───────────────────────────────────────────────────

async def test_connection(config: ModelConfig, timeout: float = 30.0) -> str:
    """Send a tiny ping prompt to verify connectivity.

    Uses a minimal config: no system message (avoids sending full rubrics),
    higher max_tokens (Gemini Pro needs room for mandatory thinking tokens).
    """
    test_messages = [{"role": "user", "content": "Say OK"}]

    # For Gemini Pro, thinking can't be disabled and eats into max_tokens.
    # Use a generous limit so the model has room for both thinking + response.
    is_gemini_pro = (
        config.provider_type == ProviderType.GEMINI.value
        and "pro" in config.model_id.lower()
    )
    max_tok = 1024 if is_gemini_pro else 50

    test_config = ModelConfig(
        display_name=config.display_name,
        provider_type=config.provider_type,
        model_id=config.model_id,
        base_url=config.base_url,
        system_message="",  # skip rubric for ping test
        api_key=config.api_key,
        temperature=0.5,
        top_p=1.0,
        max_tokens=max_tok,
    )
    try:
        async with httpx.AsyncClient() as client:
            reply = await send_message(client, test_config, test_messages, retries=0, timeout=timeout)
            return f"OK — {reply[:80]}"
    except Exception as e:
        return f"ERROR — {e}"
