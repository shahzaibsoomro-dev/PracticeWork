# Package for LLM abstractions

"""Top‑level package for LLM helper functions.
It provides a thin, provider‑agnostic interface:

* `llm_call` – synchronous call
* `async_llm_call` – async call returning full response
* `stream_llm_call` – async generator yielding streamed text

The default provider is **openai**; additional providers can be added to the
`_PROVIDERS` registry.
"""

from typing import List, Dict, AsyncGenerator

# Registry of provider modules – currently only OpenAI
from ..providers import openai as openai_provider

_PROVIDERS = {
    "openai": openai_provider,
    # future providers can be added here, e.g. "anthropic": anthropic_provider
}


def _resolve_provider(provider: str = "openai"):
    """Return the module implementing the requested provider.

    Raises:
        ValueError: if the provider name is unknown.
    """
    try:
        return _PROVIDERS[provider]
    except KeyError as exc:
        raise ValueError(f"Unsupported provider '{provider}'. Available: {list(_PROVIDERS)}") from exc


def llm_call(
    model: str,
    messages: List[Dict[str, str]],
    *,
    provider: str = "openai",
    max_tokens: int = 1024,
    temperature: float = 0.7,
) -> Dict:
    """Synchronous LLM call.

    Delegates to the selected provider's synchronous function.
    """
    mod = _resolve_provider(provider)
    return mod.llm_call(model, messages, max_tokens=max_tokens, temperature=temperature)


async def async_llm_call(
    model: str,
    messages: List[Dict[str, str]],
    *,
    provider: str = "openai",
    max_tokens: int = 1024,
    temperature: float = 0.7,
) -> Dict:
    """Asynchronous LLM call returning the full JSON response."""
    mod = _resolve_provider(provider)
    return await mod.async_llm_call(model, messages, max_tokens=max_tokens, temperature=temperature)


async def stream_llm_call(
    model: str,
    messages: List[Dict[str, str]],
    *,
    provider: str = "openai",
    max_tokens: int = 1024,
    temperature: float = 0.7,
) -> AsyncGenerator[str, None]:
    """Async generator yielding streamed text chunks from the LLM.

    The generator yields raw string fragments (the `delta.content` field).
    """
    mod = _resolve_provider(provider)
    async for chunk in mod.stream_llm_call(model, messages, max_tokens=max_tokens, temperature=temperature):
        yield chunk
