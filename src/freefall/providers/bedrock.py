"""Amazon Bedrock through its OpenAI-compatible Chat Completions endpoint.

    bedrock:us.openai.gpt-6-luna          bedrock:qwen.qwen3-vl-235b-a22b

The endpoint is https://bedrock-runtime.<region>.amazonaws.com/openai/v1,
authenticated with a Bedrock API key as a bearer token
(AWS_BEARER_TOKEN_BEDROCK, the variable the AWS SDKs read). The region comes
from FREEFALL_BEDROCK_REGION, AWS_REGION or AWS_DEFAULT_REGION, else
us-east-1. FREEFALL_BEDROCK_BASE_URL (or base_urls.bedrock in the user
config) replaces the whole URL, e.g. the bedrock-mantle endpoint.

What differs from a plain OpenAI-compatible server, as measured against
bedrock-runtime in December 2026:
- OpenAI GPT models (openai.gpt-5.x, openai.gpt-6.x) are reasoning models:
  they refuse `max_tokens` and any temperature but the default, and take
  `max_completion_tokens` instead. Reasoning is turned off
  (`reasoning_effort: none`) to keep the first command fast, like the
  OpenRouter adapter does.
- Qwen3 VL points on a 0-1000 grid, like Gemini.
- Anthropic Claude models are not served on Chat Completions on Bedrock;
  they answer 404 model_not_found. Use a GPT or Qwen VL model here.
- Most on-demand models need an inference profile id (us.<model>, eu.<model>,
  global.<model>); a bare model id answers 400 with that hint.
"""
from __future__ import annotations

import os
import re
from typing import Sequence

from ..commands import NORM1000, model_space
from ..config import check_base_url
from .base import Frame, Message, ProviderError
from .openai_compatible import OpenAICompatibleProvider

DEFAULT_REGION = "us-east-1"
REGION_ENVS = ("FREEFALL_BEDROCK_REGION", "AWS_REGION", "AWS_DEFAULT_REGION")
REGION = re.compile(r"^[a-z]{2}(-gov)?-[a-z]+-\d$")
# openai.gpt-5.4, us.openai.gpt-6-luna, global.openai.gpt-6.1-terra; not gpt-oss.
REASONING_GPT = re.compile(r"(^|\.)openai\.gpt-\d")
GRID_MODELS = re.compile(r"qwen[\d.]*-vl", re.I)


def region() -> str:
    for name in REGION_ENVS:
        value = (os.environ.get(name) or "").strip()
        if value:
            if not REGION.match(value):
                raise ValueError(f"{name} is not an AWS region name")
            return value
    return DEFAULT_REGION


def default_base_url() -> str:
    return f"https://bedrock-runtime.{region()}.amazonaws.com/openai/v1"


def coordinate_space(model: str) -> str:
    return NORM1000 if GRID_MODELS.search(model) else model_space(model)


class BedrockProvider(OpenAICompatibleProvider):
    vendor = "bedrock"

    def __init__(self, model: str, api_key: str | None, base_url: str):
        super().__init__(model, api_key, base_url)
        self.coordinate_space = coordinate_space(model)
        self.reasoning = bool(REASONING_GPT.search(model))

    def headers(self) -> dict[str, str]:
        if not self._key:
            raise ProviderError(
                "no Amazon Bedrock API key (set AWS_BEARER_TOKEN_BEDROCK to a Bedrock API key)")
        return super().headers()

    def payload(self, messages: list[Message], images: Sequence[Frame], max_tokens: int) -> dict:
        p = super().payload(messages, images, max_tokens)
        if self.reasoning:
            p["max_completion_tokens"] = p.pop("max_tokens")
            p.pop("temperature", None)
            p["reasoning_effort"] = "none"
        return p


def create(model: str, config) -> BedrockProvider:
    url = config.base_url("bedrock")
    if not url:
        url = default_base_url()
        check_base_url("bedrock", url)
    return BedrockProvider(model, config.api_key("bedrock"), url)
