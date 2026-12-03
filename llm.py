"""The only place that calls a model. Model names and prices live here too."""

# Copied from curriculum/workshop-kit. Edit it there, then sync it.
import base64
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import litellm
from dotenv import load_dotenv
from pydantic import BaseModel

# Only this folder's settings. A search up the tree could pick up another project's model.
SETTINGS = Path(__file__).resolve().parent / ".env"
load_dotenv(SETTINGS)

HAIKU = "anthropic/claude-haiku-5-5"
FAST = os.getenv("LITELLM_MODEL") or HAIKU
STRONG = os.getenv("LITELLM_STRONG_MODEL") or "anthropic/claude-sonnet-5-5"
# Claude has no embedding or image model, so these two go through OpenRouter.
EMBEDDER = os.getenv("LITELLM_EMBEDDING_MODEL") or "openrouter/openai/text-embedding-3-small"
EMBEDDING_SIZE = 1536
PAINTER = os.getenv("LITELLM_IMAGE_MODEL") or "openrouter/google/gemini-3.1-flash-lite-image"

# US dollars per million tokens (input, output). Used for an estimate, not a bill.
PRICES = {
    HAIKU: (0.10, 0.50),
    "anthropic/claude-sonnet-5-5": (2.00, 10.00),
    "openrouter/openai/text-embedding-3-small": (0.02, 0.0),
    "openrouter/google/gemini-3.1-flash-lite-image": (0.25, 1.50),
}

DEFAULT_CAP_USD = 1.00
TRIES = 3
# Errors that a short wait can fix. LiteLLM's own num_retries needs one more package, so the loop is here.
PASSING = (
    litellm.RateLimitError,
    litellm.InternalServerError,
    litellm.ServiceUnavailableError,
    litellm.APIConnectionError,
    litellm.Timeout,
)


class SpendCapReached(RuntimeError):
    pass


class SetupError(RuntimeError):
    pass


class Refused(RuntimeError):
    pass


def _keeping_strict(mapper):
    def wrapper(config, tool):
        mapped, server = mapper(config, tool)
        if mapped is not None and tool.get("function", {}).get("strict"):
            mapped["strict"] = True
        return mapped, server

    wrapper.keeps_strict = True
    return wrapper


def _patch_strict() -> bool:
    """LiteLLM drops a tool's `strict` flag on the way to Claude. Put it back.

    This reaches into a private LiteLLM function. An upgrade can move it, and then
    a strict tool raises SetupError instead of losing the flag without a word.
    """
    try:
        from litellm.llms.anthropic.chat.transformation import AnthropicConfig

        mapper = AnthropicConfig._map_tool_helper
    except (ImportError, AttributeError):
        return False
    if not getattr(mapper, "keeps_strict", False):
        AnthropicConfig._map_tool_helper = _keeping_strict(mapper)
    return True


STRICT_PATCHED = _patch_strict()


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0

    def minus(self, earlier: "Usage") -> "Usage":
        return Usage(
            self.calls - earlier.calls,
            self.input_tokens - earlier.input_tokens,
            self.output_tokens - earlier.output_tokens,
            self.cost_usd - earlier.cost_usd,
        )

    def copy(self) -> "Usage":
        return Usage(self.calls, self.input_tokens, self.output_tokens, self.cost_usd)


METER = Usage()


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class Reply:
    text: str
    tool_calls: list[ToolCall]
    message: dict  # append this to your messages before you send tool results
    data: Any = None  # the parsed object when you pass schema=
    cached_tokens: int = 0
    thinking: str = ""  # a summary of the reasoning, when you ask for it
    input_tokens: int = 0
    output_tokens: int = 0


def chat(
    prompt: str | None = None,
    *,
    system: str | None = None,
    messages: list[dict] | None = None,
    tools: list[dict] | None = None,
    schema: type[BaseModel] | None = None,
    model: str = FAST,
    max_tokens: int = 2000,
    **extra: Any,
) -> Reply:
    """Send one request. Pass a prompt, or a full list of messages."""
    request = _request(prompt, system, messages, model, max_tokens, extra)
    if tools:
        request["tools"] = tools
    if schema:
        request["response_format"] = schema
    response = _send(litellm.completion, request)
    choice = response.choices[0]
    message = choice.message
    if choice.finish_reason == "content_filter":
        why = getattr(message, "refusal", None) or "It gave no reason."
        raise Refused(f"The model refused this request. {why}")
    calls = [
        ToolCall(call.id, call.function.name, json.loads(call.function.arguments or "{}"))
        for call in message.tool_calls or []
    ]
    text = message.content or ""
    data = schema.model_validate_json(text) if schema else None
    return Reply(
        text,
        calls,
        message.model_dump(exclude_none=True),
        data,
        _cached(response.usage),
        getattr(message, "reasoning_content", None) or "",
        response.usage.prompt_tokens,
        response.usage.completion_tokens,
    )


def stream(
    prompt: str | None = None,
    *,
    system: str | None = None,
    messages: list[dict] | None = None,
    model: str = FAST,
    max_tokens: int = 2000,
):
    """Yield the answer in small pieces, as the model writes it."""
    request = _request(prompt, system, messages, model, max_tokens, {})
    request |= {"stream": True, "stream_options": {"include_usage": True}}
    for chunk in _send(litellm.completion, request):
        if getattr(chunk, "usage", None):
            _count(chunk.usage, model)
        piece = chunk.choices[0].delta.content if chunk.choices else None
        if piece:
            yield piece


def embed(texts: list[str], *, model: str = EMBEDDER) -> list[list[float]]:
    """Turn each text into a list of numbers. Texts with close meaning get close numbers."""
    response = _send(litellm.embedding, {"model": model, "input": list(texts)})
    return [row["embedding"] for row in response.data]


def image(prompt: str, path: str | Path, *, model: str = PAINTER) -> Path:
    """Draw one picture and save it. The file ending follows what the model sent back."""
    request = {"model": model, "messages": [{"role": "user", "content": prompt}]}
    response = _send(litellm.completion, request | {"modalities": ["image", "text"]})
    pictures = getattr(response.choices[0].message, "images", None)
    if not pictures:
        raise SetupError(f"The model '{model}' sent no picture back.")
    content = base64.b64decode(pictures[0]["image_url"]["url"].split(",", 1)[1])
    target = Path(path).with_suffix("." + _kind(content).replace("jpeg", "jpg"))
    target.write_bytes(content)
    return target


def image_part(path: str | Path) -> dict:
    """A local picture, ready to put inside a message."""
    content = Path(path).read_bytes()
    encoded = base64.b64encode(content).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/{_kind(content)};base64,{encoded}"}}


def tool(name: str, description: str, /, **parameters: dict) -> dict:
    """Describe one tool. Every parameter is required."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": parameters,
                "required": list(parameters),
                "additionalProperties": False,
            },
        },
    }


def tool_result(call: ToolCall, content: Any) -> dict:
    """The message that answers one tool call."""
    text = content if isinstance(content, str) else json.dumps(content)
    return {"role": "tool", "tool_call_id": call.id, "content": text}


def _kind(content: bytes) -> str:
    """Read the picture type from the file itself. The file name can be wrong."""
    if content.startswith(b"\xff\xd8"):
        return "jpeg"
    if content.startswith(b"GIF8"):
        return "gif"
    if content[8:12] == b"WEBP":
        return "webp"
    return "png"


def _request(prompt, system, messages, model, max_tokens, extra) -> dict:
    sent = list(messages) if messages is not None else [{"role": "user", "content": prompt}]
    if system:
        sent.insert(0, {"role": "system", "content": system})
    return {"model": model, "messages": sent, "max_tokens": max_tokens, **extra}


def _send(call, request: dict) -> Any:
    model = request["model"]
    if model.startswith("anthropic/") and not os.getenv("ANTHROPIC_API_KEY"):
        raise SetupError("No key found. Run: cp env.example .env  then paste your key into it.")
    if model.startswith("openrouter/") and not os.getenv("OPENROUTER_API_KEY"):
        raise SetupError("This step needs OPENROUTER_API_KEY in your settings file.")
    for attempt in range(1, TRIES + 1):
        try:
            return call(timeout=90, **request)
        except (litellm.NotFoundError, litellm.AuthenticationError) as error:
            raise SetupError(
                f"The provider refused the model '{model}' or your key. "
                "Check the model and the key in your settings file."
            ) from error
        except PASSING:
            if attempt == TRIES:
                raise
            time.sleep(2**attempt)


def _cached(usage: Any) -> int:
    details = getattr(usage, "prompt_tokens_details", None)
    return getattr(details, "cached_tokens", 0) or 0


def _count(usage: Any, model: str) -> None:
    """Add one response to the meter."""
    cached = _cached(usage)
    input_price, output_price = PRICES.get(model, (0.0, 0.0))
    written = getattr(usage, "cache_creation_input_tokens", 0) or 0
    read = getattr(usage, "prompt_tokens", 0) or 0
    wrote = getattr(usage, "completion_tokens", 0) or 0
    # A cache read costs a tenth of normal input. A cache write costs a quarter more.
    paid_input = read - cached + cached * 0.1 + written * 0.25
    cost = (paid_input * input_price + wrote * output_price) / 1e6
    METER.calls += 1
    METER.input_tokens += read
    METER.output_tokens += wrote
    METER.cost_usd += cost
    log = os.getenv("LWP_METER_FILE")
    if log:
        with open(log, "a") as handle:
            handle.write(json.dumps({"model": model, "cost_usd": cost}) + "\n")


def _metered(call):
    """Count and tidy every request, also the ones a library such as LlamaIndex sends."""

    def wrapper(*args: Any, **request: Any) -> Any:
        cap = float(os.getenv("SPEND_CAP_USD") or DEFAULT_CAP_USD)
        if METER.cost_usd >= cap:
            raise SpendCapReached(f"Spent ${METER.cost_usd:.4f}, the cap is ${cap:.2f}.")
        model = request.get("model") or (args[0] if args else "")
        if "claude" in model:
            # Current Claude models reject sampling settings.
            request.pop("temperature", None)
            request.pop("top_p", None)
            tools = request.get("tools") or []
            if not STRICT_PATCHED and any(t.get("function", {}).get("strict") for t in tools):
                raise SetupError(
                    "This LiteLLM version would drop the strict flag of your tool. "
                    "Run uv sync to get the locked version."
                )
        if model == HAIKU and not request.keys() & {"thinking", "reasoning_effort"}:
            # Short answers, low cost. The other Claude models reject this setting.
            request["thinking"] = {"type": "disabled"}
        response = call(*args, **request)
        if not request.get("stream") and getattr(response, "usage", None):
            _count(response.usage, model)
        return response

    wrapper.metered = True
    return wrapper


# Import this module before any library that calls litellm, so the library gets these too.
for _name in ("completion", "embedding"):
    if not getattr(getattr(litellm, _name), "metered", False):
        setattr(litellm, _name, _metered(getattr(litellm, _name)))
