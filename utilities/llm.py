"""
Generic LLM Utilities

Provides a unified interface for multiple LLM providers including OpenAI, Anthropic, Groq, and Google Gemini.
"""

import os
import re
import json
import uuid
import base64
import asyncio
import inspect
import datetime
import vertexai
from groq import AsyncGroq
from openai import AsyncOpenAI
from anthropic import AsyncAnthropic
from google.oauth2 import service_account
from vertexai.generative_models import GenerativeModel, GenerationConfig


def extract_json(text):
    match = re.search(r"```json(.*?)```", text, re.DOTALL)
    return match.group(1) if match else text


def decode_base64(base64_string: str) -> str:
    return base64.b64decode(base64_string).decode("utf-8")


async def log_llm_call(
    postgres_insert_fn,
    messages: list[dict[str, str]],
    provider: str,
    response_object: object,
    file_name: str,
    function_name: str,
    system_message: str = None,
):
    if not os.getenv("ENVIRONMENT"):
        return

    try:
        dt = datetime.datetime.now(datetime.timezone.utc)
        dt = dt.replace(tzinfo=datetime.timezone.utc)
        time_stamp = int(dt.timestamp())

        if provider == "openai":
            usage_object = response_object.usage

            id = response_object.id
            time_stamp = response_object.created
            api_key = os.getenv("OPENAI_API_KEY")
            model = response_object.model
            provider = provider
            environment = os.getenv("ENVIRONMENT")
            messages = messages
            input_tokens_cached = usage_object.prompt_tokens_details.get("cached", 0)
            input_tokens_uncached = usage_object.prompt_tokens - input_tokens_cached
            output_tokens = usage_object.completion_tokens
            llm_response = response_object.choices[0].message.content

        elif provider == "anthropic":
            if system_message:
                messages.insert(0, {"role": "system", "content": system_message})

            usage_object = response_object.usage

            id = response_object.id
            time_stamp = time_stamp
            api_key = os.getenv("ANTHROPIC_KEY")
            model = response_object.model
            provider = provider
            environment = os.getenv("ENVIRONMENT")
            messages = messages
            input_tokens_uncached = usage_object.input_tokens
            input_tokens_cached = 0
            output_tokens = usage_object.output_tokens
            llm_response = response_object.content[0].text

        elif provider == "groq":
            usage_object = response_object.usage

            id = response_object.id
            time_stamp = response_object.created
            api_key = os.getenv("GROQ_API_KEY")
            model = response_object.model
            provider = provider
            environment = os.getenv("ENVIRONMENT")
            messages = messages
            input_tokens_cached = 0
            input_tokens_uncached = usage_object.prompt_tokens
            output_tokens = usage_object.completion_tokens
            llm_response = response_object.choices[0].message.content

        elif provider == "google":
            usage_object = response_object.usage_metadata

            id = uuid.uuid4()
            time_stamp = time_stamp
            api_key = os.getenv("CLIENT_EMAIL")
            model = response_object._raw_response.model_version
            provider = provider
            environment = os.getenv("ENVIRONMENT")
            messages = messages
            input_tokens_cached = 0
            input_tokens_uncached = usage_object.prompt_token_count
            output_tokens = usage_object.candidates_token_count
            llm_response = response_object.text

        llm_response = llm_response.replace("'", "''")
        messages = [
            {k: v.replace("'", "''") for k, v in message.items()}
            for message in messages
        ]

        insert_query = f"insert into llm_call_logs (id, timestamp, api_key, model, provider, environment, messages, input_tokens_uncached, input_tokens_cached, output_tokens, llm_response, file_name, function_name)\n"
        insert_query += f"values ('{id}', {time_stamp}, '{api_key}', '{model}', '{provider}', '{environment}', '{json.dumps(messages)}', {input_tokens_uncached}, {input_tokens_cached}, {output_tokens}, '{llm_response}', '{file_name}', '{function_name}')"

        await postgres_insert_fn(insert_query)

    except:
        pass


async def asynchronous_llm(
    messages,
    temperature=0.7,
    model=None,
    provider="openai",
    fallback_openai_model=None,
    fallback_anthropic_model=None,
    fallback_groq_model=None,
    fallback_gemini_model=None,
    verbose=False,
    max_tokens=2048,
    postgres_insert_fn=None,
    **kwargs,
):
    """
    Asynchronous function to interact with different LLM providers.

    Requirements:
      - Default models:
          OpenAI => "gpt-4o-mini"
          Anthropic => "claude-3-5-haiku-latest"
          Groq => "llama-3.1-8b-instant"
          Google => "gemini-1.5-flash"
      - If the primary provider call fails, fall back to the other provider.
      - The fallback tries up to 2 times, with a 0.5-second async sleep between attempts.
      - The fallback models are parametrized (fallback_openai_model, fallback_anthropic_model, fallback_groq_model, fallback_gemini_model),
        but default to the same as each provider's default if not specified.

    Parameters:
    - messages: List of message dictionaries for the LLM
    - temperature: Sampling temperature (default: 0.7)
    - model: Specific model to use (if None, uses provider-specific default)
    - provider: LLM provider ("openai", "anthropic", "groq", or "google")
    - fallback_openai_model: Model to use if primary provider fails and we switch to OpenAI
    - fallback_anthropic_model: Model to use if primary provider fails and we switch to Anthropic
    - fallback_groq_model: Model to use if primary provider fails and we switch to Groq
    - fallback_gemini_model: Model to use if primary provider fails and we switch to Google (Gemini)
    - verbose: Whether to return full response object (default: False)
    - max_tokens: Maximum tokens to generate (default: 2048)
    - **kwargs: Additional parameters to pass to the LLM API

    Returns:
    - LLM response (either full response object or content, depending on 'verbose')
    """

    caller_frame = inspect.stack()[1]
    file_name = caller_frame.filename
    function_name = caller_frame.function

    DEFAULT_MODELS = {
        "openai": "gpt-4o-mini",
        "anthropic": "claude-3-5-haiku-latest",
        "groq": "llama-3.1-8b-instant",
        "google": "gemini-1.5-flash",
    }

    if model is None:
        model = DEFAULT_MODELS.get(provider, DEFAULT_MODELS["openai"])

    if fallback_openai_model is None:
        fallback_openai_model = DEFAULT_MODELS["openai"]
    if fallback_anthropic_model is None:
        fallback_anthropic_model = DEFAULT_MODELS["anthropic"]
    if fallback_groq_model is None:
        fallback_groq_model = DEFAULT_MODELS["groq"]
    if fallback_gemini_model is None:
        fallback_gemini_model = DEFAULT_MODELS["google"]

    max_tokens_param = {
        "openai": "max_tokens",
        "anthropic": "max_tokens",
        "groq": "max_completion_tokens",
        "google": "max_output_tokens",
    }

    if provider == "openai":
        try:
            openai_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            openai_object = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }

            openai_object.update(kwargs)

            response = await openai_client.chat.completions.create(**openai_object)
            if postgres_insert_fn:
                asyncio.create_task(
                    log_llm_call(
                        postgres_insert_fn,
                        messages,
                        "openai",
                        response,
                        file_name,
                        function_name,
                    )
                )
            if not verbose:
                return response.choices[0].message.content
            return response

        except Exception as e:
            anthropic_client = AsyncAnthropic(api_key=os.getenv("ANTHROPIC_KEY"))
            last_exception = e

            system = None
            for index, message in enumerate(messages):
                if message["role"] == "system":
                    system = message["content"]
                    messages.pop(index)
                    break

            for attempt in range(2):
                try:
                    anthropic_object = {
                        "model": fallback_anthropic_model,
                        "messages": messages,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                    }
                    if system:
                        anthropic_object.update({"system": system})

                    if "response_format" in kwargs:
                        prefill_string = "```json"
                        if attempt == 0:
                            messages.append(
                                {"role": "assistant", "content": prefill_string}
                            )
                            del kwargs["response_format"]
                    else:
                        prefill_string = ""

                    anthropic_object.update(kwargs)

                    response = await anthropic_client.messages.create(**anthropic_object)

                    if prefill_string:
                        response.content[0].text = extract_json(
                            prefill_string + response.content[0].text
                        )

                    if postgres_insert_fn:
                        asyncio.create_task(
                            log_llm_call(
                                postgres_insert_fn,
                                messages,
                                "anthropic",
                                response,
                                file_name,
                                function_name,
                                system,
                            )
                        )

                    if not verbose:
                        return response.content[0].text
                    return response

                except Exception as e2:
                    last_exception = e2
                    if attempt < 1:
                        await asyncio.sleep(0.5)

            try:
                groq_client = AsyncGroq(api_key=os.getenv("GROQ_API_KEY"))

                if system:
                    messages.insert(0, {"role": "system", "content": system})

                groq_object = {
                    "model": fallback_groq_model,
                    "messages": messages,
                    "temperature": temperature,
                }

                groq_object[max_tokens_param["groq"]] = max_tokens

                if "response_format" in kwargs:
                    groq_object["response_format"] = kwargs["response_format"]

                groq_object.update(
                    {
                        k: v
                        for k, v in kwargs.items()
                        if k != "max_tokens" and k != "response_format"
                    }
                )

                response = await groq_client.chat.completions.create(**groq_object)

                if postgres_insert_fn:
                    asyncio.create_task(
                        log_llm_call(
                            postgres_insert_fn,
                            messages,
                            "groq",
                            response,
                            file_name,
                            function_name,
                        )
                    )

                if not verbose:
                    return response.choices[0].message.content
                return response

            except Exception as e3:
                raise last_exception

    elif provider == "anthropic":
        system_message = None
        try:
            anthropic_client = AsyncAnthropic(api_key=os.getenv("ANTHROPIC_KEY"))
            system = None
            for index, message in enumerate(messages):
                if message["role"] == "system":
                    system = message["content"]
                    system_message = messages.pop(index)
                    break

            anthropic_object = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if system:
                anthropic_object.update({"system": system})

            anthropic_object.update(kwargs)

            response = await anthropic_client.messages.create(**anthropic_object)

            if postgres_insert_fn:
                asyncio.create_task(
                    log_llm_call(
                        postgres_insert_fn,
                        messages,
                        "anthropic",
                        response,
                        file_name,
                        function_name,
                        system,
                    )
                )

            if not verbose:
                return response.content[0].text
            return response

        except Exception as e:
            openai_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            last_exception = e

            if system_message:
                messages.insert(0, system_message)

            for attempt in range(2):
                try:
                    openai_object = {
                        "model": fallback_openai_model,
                        "messages": messages,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                    }
                    openai_object.update(kwargs)

                    response = await openai_client.chat.completions.create(
                        **openai_object
                    )

                    if postgres_insert_fn:
                        asyncio.create_task(
                            log_llm_call(
                                postgres_insert_fn,
                                messages,
                                "openai",
                                response,
                                file_name,
                                function_name,
                            )
                        )

                    if not verbose:
                        return response.choices[0].message.content
                    return response

                except Exception as e2:
                    last_exception = e2
                    if attempt < 1:
                        await asyncio.sleep(0.5)

            try:
                groq_client = AsyncGroq(api_key=os.getenv("GROQ_API_KEY"))

                groq_object = {
                    "model": fallback_groq_model,
                    "messages": messages,
                    "temperature": temperature,
                }

                groq_object[max_tokens_param["groq"]] = max_tokens

                if "response_format" in kwargs:
                    groq_object["response_format"] = kwargs["response_format"]

                groq_object.update(
                    {
                        k: v
                        for k, v in kwargs.items()
                        if k != "max_tokens" and k != "response_format"
                    }
                )

                response = await groq_client.chat.completions.create(**groq_object)

                if postgres_insert_fn:
                    asyncio.create_task(
                        log_llm_call(
                            postgres_insert_fn,
                            messages,
                            "groq",
                            response,
                            file_name,
                            function_name,
                        )
                    )

                if not verbose:
                    return response.choices[0].message.content
                return response

            except Exception as e3:
                raise last_exception

    elif provider == "groq":
        try:
            groq_client = AsyncGroq(api_key=os.getenv("GROQ_API_KEY"))

            groq_object = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
            }

            groq_object[max_tokens_param["groq"]] = max_tokens

            if "response_format" in kwargs:
                groq_object["response_format"] = kwargs["response_format"]

            groq_object.update(
                {
                    k: v
                    for k, v in kwargs.items()
                    if k != "max_tokens" and k != "response_format"
                }
            )

            response = await groq_client.chat.completions.create(**groq_object)

            if postgres_insert_fn:
                asyncio.create_task(
                    log_llm_call(
                        postgres_insert_fn,
                        messages,
                        "groq",
                        response,
                        file_name,
                        function_name,
                    )
                )

            if not verbose:
                return response.choices[0].message.content
            return response

        except Exception as e:
            openai_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            last_exception = e

            for attempt in range(2):
                try:
                    openai_object = {
                        "model": fallback_openai_model,
                        "messages": messages,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                    }
                    openai_object.update(kwargs)

                    response = await openai_client.chat.completions.create(
                        **openai_object
                    )

                    if postgres_insert_fn:
                        asyncio.create_task(
                            log_llm_call(
                                postgres_insert_fn,
                                messages,
                                "openai",
                                response,
                                file_name,
                                function_name,
                            )
                        )

                    if not verbose:
                        return response.choices[0].message.content
                    return response

                except Exception as e2:
                    last_exception = e2
                    if attempt < 1:
                        await asyncio.sleep(0.5)

            anthropic_client = AsyncAnthropic(api_key=os.getenv("ANTHROPIC_KEY"))

            system = None
            messages_copy = messages.copy()
            for index, message in enumerate(messages_copy):
                if message["role"] == "system":
                    system = message["content"]
                    messages_copy.pop(index)
                    break

            try:
                anthropic_object = {
                    "model": fallback_anthropic_model,
                    "messages": messages_copy,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                if system:
                    anthropic_object.update({"system": system})

                if "response_format" in kwargs:
                    prefill_string = "```json"
                    messages_copy.append(
                        {"role": "assistant", "content": prefill_string}
                    )
                    anthropic_kwargs = {
                        k: v for k, v in kwargs.items() if k != "response_format"
                    }
                else:
                    prefill_string = ""
                    anthropic_kwargs = kwargs

                anthropic_object.update(anthropic_kwargs)

                response = await anthropic_client.messages.create(**anthropic_object)

                if prefill_string:
                    response.content[0].text = extract_json(
                        prefill_string + response.content[0].text
                    )

                if postgres_insert_fn:
                    asyncio.create_task(
                        log_llm_call(
                            postgres_insert_fn,
                            messages_copy,
                            "anthropic",
                            response,
                            file_name,
                            function_name,
                            system,
                        )
                    )

                if not verbose:
                    return response.content[0].text
                return response

            except Exception as e3:
                raise last_exception

    elif provider == "google":
        try:
            if not os.getenv("GOOGLE_CLOUD_PROJECT"):
                raise ValueError("GOOGLE_CLOUD_PROJECT environment variable not set")

            vertexai.init(project=os.getenv("GOOGLE_CLOUD_PROJECT"))

            gen_model = GenerativeModel(model)

            # Convert messages to Google format
            google_messages = []
            for msg in messages:
                if msg["role"] == "user":
                    google_messages.append({"role": "user", "parts": [{"text": msg["content"]}]})
                elif msg["role"] == "assistant":
                    google_messages.append({"role": "model", "parts": [{"text": msg["content"]}]})

            generation_config = GenerationConfig(
                temperature=temperature,
                max_output_tokens=max_tokens,
                **kwargs
            )

            response = await gen_model.generate_content_async(
                google_messages,
                generation_config=generation_config
            )

            if postgres_insert_fn:
                asyncio.create_task(
                    log_llm_call(
                        postgres_insert_fn,
                        messages,
                        "google",
                        response,
                        file_name,
                        function_name,
                    )
                )

            if not verbose:
                return response.text
            return response

        except Exception as e:
            openai_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            last_exception = e

            for attempt in range(2):
                try:
                    openai_object = {
                        "model": fallback_openai_model,
                        "messages": messages,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                    }
                    openai_object.update(kwargs)

                    response = await openai_client.chat.completions.create(
                        **openai_object
                    )

                    if postgres_insert_fn:
                        asyncio.create_task(
                            log_llm_call(
                                postgres_insert_fn,
                                messages,
                                "openai",
                                response,
                                file_name,
                                function_name,
                            )
                        )

                    if not verbose:
                        return response.choices[0].message.content
                    return response

                except Exception as e2:
                    last_exception = e2
                    if attempt < 1:
                        await asyncio.sleep(0.5)

            try:
                anthropic_client = AsyncAnthropic(api_key=os.getenv("ANTHROPIC_KEY"))

                system = None
                messages_copy = messages.copy()
                for index, message in enumerate(messages_copy):
                    if message["role"] == "system":
                        system = message["content"]
                        messages_copy.pop(index)
                        break

                anthropic_object = {
                    "model": fallback_anthropic_model,
                    "messages": messages_copy,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                if system:
                    anthropic_object.update({"system": system})

                anthropic_object.update(kwargs)

                response = await anthropic_client.messages.create(**anthropic_object)

                if postgres_insert_fn:
                    asyncio.create_task(
                        log_llm_call(
                            postgres_insert_fn,
                            messages_copy,
                            "anthropic",
                            response,
                            file_name,
                            function_name,
                            system,
                        )
                    )

                if not verbose:
                    return response.content[0].text
                return response

            except Exception as e3:
                raise last_exception

    else:
        raise ValueError(f"Unsupported provider: {provider}")


async def asynchronous_streaming_llm(
    messages,
    temperature=0.7,
    model=None,
    provider="openai",
    max_tokens=2048,
    **kwargs,
):
    """
    Asynchronous streaming function to interact with different LLM providers.

    Parameters:
    - messages: List of message dictionaries for the LLM
    - temperature: Sampling temperature (default: 0.7)
    - model: Specific model to use (if None, uses provider-specific default)
    - provider: LLM provider ("openai", "anthropic", or "groq")
    - max_tokens: Maximum tokens to generate (default: 2048)
    - **kwargs: Additional parameters to pass to the LLM API

    Yields:
    - Text chunks as they are generated
    """

    DEFAULT_MODELS = {
        "openai": "gpt-4o-mini",
        "anthropic": "claude-3-5-haiku-latest",
        "groq": "llama-3.1-8b-instant",
    }

    if model is None:
        model = DEFAULT_MODELS.get(provider, DEFAULT_MODELS["openai"])

    async def _stream_openai(msgs, mdl):
        openai_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        openai_object = {
            "model": mdl,
            "messages": msgs,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        openai_object.update(kwargs)

        stream = await openai_client.chat.completions.create(**openai_object)
        async for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    async def _stream_anthropic(msgs, mdl):
        anthropic_client = AsyncAnthropic(api_key=os.getenv("ANTHROPIC_KEY"))
        anthropic_object = {
            "model": mdl,
            "messages": msgs,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        anthropic_object.update(kwargs)

        stream = await anthropic_client.messages.create(**anthropic_object)
        async with stream as response:
            async for chunk in response:
                if chunk.type == "content_block_delta":
                    yield chunk.delta.text

    async def _stream_groq(msgs, mdl):
        groq_client = AsyncGroq(api_key=os.getenv("GROQ_API_KEY"))
        groq_object = {
            "model": mdl,
            "messages": msgs,
            "temperature": temperature,
            "max_completion_tokens": max_tokens,
            "stream": True,
        }
        groq_object.update(kwargs)

        stream = await groq_client.chat.completions.create(**groq_object)
        async for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    try:
        if provider == "openai":
            async for chunk in _stream_openai(messages, model):
                yield chunk
        elif provider == "anthropic":
            async for chunk in _stream_anthropic(messages, model):
                yield chunk
        elif provider == "groq":
            async for chunk in _stream_groq(messages, model):
                yield chunk
        else:
            raise ValueError(f"Streaming not supported for provider: {provider}")
    except Exception as e:
        raise Exception(f"Streaming failed for {provider}: {e}")


async def asynchronous_streaming_llm_websearch(messages):
    """
    Asynchronous streaming function specifically for web search enabled models.
    Currently only supports OpenAI's web search models.
    """
    try:
        openai_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        
        # Use a web search enabled model
        model = "gpt-4o-search-preview"
        
        openai_object = {
            "model": model,
            "messages": messages,
            "stream": True,
        }

        stream = await openai_client.chat.completions.create(**openai_object)
        async for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
                
    except Exception as e:
        raise Exception(f"Web search streaming failed: {e}") 