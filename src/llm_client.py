"""
Thin wrapper around OpenAI chat completions used by all phases.
Drop-in replacement for the anthropic client used in earlier code.
"""
from __future__ import annotations

import json
import re
import time
from typing import Optional

from loguru import logger
from openai import OpenAI, AsyncOpenAI, RateLimitError, APIError

import config

_client: Optional[OpenAI] = None
_async_client: Optional[AsyncOpenAI] = None


def get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=config.OPENAI_API_KEY)
    return _client


def get_async_client() -> AsyncOpenAI:
    global _async_client
    if _async_client is None:
        _async_client = AsyncOpenAI(api_key=config.OPENAI_API_KEY)
    return _async_client


def chat(
    prompt: str,
    system: str = "",
    model: str = None,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    max_retries: int = 3,
) -> str:
    """Synchronous chat completion. Returns the response text."""
    model = model or config.SCORER_MODEL
    client = get_client()
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            return resp.choices[0].message.content or ""
        except RateLimitError:
            wait = 60 * (attempt + 1)
            logger.warning("Rate limited, backing off {}s", wait)
            time.sleep(wait)
        except APIError as e:
            logger.error("OpenAI API error: {}", e)
            if attempt == max_retries - 1:
                raise
            time.sleep(5)

    raise RuntimeError("All retries exhausted")


async def achat(
    prompt: str,
    system: str = "",
    model: str = None,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    max_retries: int = 3,
) -> str:
    """Async chat completion. Returns the response text."""
    import asyncio
    model = model or config.EXTRACTION_MODEL
    client = get_async_client()
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    for attempt in range(max_retries):
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            return resp.choices[0].message.content or ""
        except RateLimitError:
            wait = 60 * (attempt + 1)
            logger.warning("Rate limited, backing off {}s", wait)
            await asyncio.sleep(wait)
        except APIError as e:
            logger.error("OpenAI API error: {}", e)
            if attempt == max_retries - 1:
                raise
            await asyncio.sleep(5)

    raise RuntimeError("All retries exhausted")


def parse_json_response(raw: str) -> dict:
    """Strip markdown fences and parse JSON from LLM response."""
    text = raw.strip()
    text = re.sub(r'^```(?:json)?\s*', '', text)
    text = re.sub(r'\s*```$', '', text)
    return json.loads(text.strip())
