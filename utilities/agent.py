"""
Agent Utilities

This module provides agent functionality including the main agent_call function
and tool execution orchestration.
"""

import os
from typing import Any, Dict, List, Optional, Union
import inspect
from dotenv import load_dotenv
from openai import AsyncOpenAI, OpenAIError
from anthropic import AsyncAnthropic, Anthropic, APIStatusError as AnthropicError
from .llm import asynchronous_llm
from .caching import CacheManager
from .database import DatabaseManager
from .websearch import WebSearchManager
from .slack import SlackNotifier
from .tools import tools_ref, format_tool_messages

load_dotenv()

# Constants
DEFAULT_MAX_TOKENS = 2048
OPENAI_PREFIX = "gpt-"
ANTHROPIC_PREFIX = "claude-"


# Client initialization
openai_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
anthropic_client = AsyncAnthropic(api_key=os.getenv("ANTHROPIC_KEY"))


async def agent_call(
    model: str,
    messages: List[Dict[str, Any]],
    tool_defs: List[Dict[str, Any]] = None,
    **kwargs,
) -> Dict[str, Union[str, Dict, List]]:
    """
    Makes an API call to either OpenAI or Anthropic along with there tools

    Args:
        model: The model identifier (must start with 'gpt-' or 'claude-')
        messages: List of message dictionaries for the conversation
        tool_defs: List of tool definitions (optional)
        **kwargs: Additional parameters for the API call

    Returns:
        Dictionary containing either:
        - chat_response: str
        - tool_call/tool_calls: Dict/List
        - error: str if an error occurred

    Raises:
        ValueError: For invalid input parameters
    """
    if not messages or not isinstance(messages, list):
        raise ValueError("Invalid `messages` - must be a non-empty list")
    if not model or not isinstance(model, str):
        raise ValueError("Invalid `model` - must be a non-empty string")

    tool_defs = tool_defs or []
    provider = (
        "openai"
        if model.startswith(OPENAI_PREFIX)
        else "anthropic" if model.startswith(ANTHROPIC_PREFIX) else None
    )

    if provider is None:
        raise ValueError(
            f"Unsupported model prefix - must start with '{OPENAI_PREFIX}' or '{ANTHROPIC_PREFIX}'"
        )

    # Convert tool schemas
    tools = []
    if tool_defs:
        if provider == "openai":
            tools = [
                {
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "description": tool.get("description", ""),
                        "parameters": tool["parameters"],
                    },
                }
                for tool in tool_defs
            ]
        elif provider == "anthropic":
            tools = [
                {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "input_schema": tool["parameters"],
                }
                for tool in tool_defs
            ]

    try:
        # ------------------ OPENAI ------------------
        if provider == "openai":
            response = await openai_client.chat.completions.create(
                model=model,
                messages=messages,
                tools=tools if tools else None,
                tool_choice=kwargs.get("tool_choice", "auto") if tools else None,
                max_tokens=kwargs.get("max_tokens", DEFAULT_MAX_TOKENS),
            )

            message = response.choices[0].message

            if hasattr(message, "tool_calls") and message.tool_calls:
                return {
                    "tool_call": message.tool_calls[0],
                    "tool_calls": message.tool_calls,
                }

            return {"chat_response": message.content}

        # ------------------ ANTHROPIC ------------------
        elif provider == "anthropic":
            system_prompt = "You are a helpful assistant."
            if messages and messages[0].get("role") == "system":
                system_prompt = messages.pop(0)["content"]

            # Auto-detect if last assistant message was a tool_use
            last_msg = messages[-1] if messages else None

            if last_msg and last_msg["role"] == "assistant":
                tool_use_blocks = [
                    b
                    for b in last_msg.get("content", [])
                    if b.get("type") == "tool_use"
                ]
                if tool_use_blocks:
                    has_tool_result = any(
                        m["role"] == "user"
                        and any(
                            b.get("type") == "tool_result" for b in m.get("content", [])
                        )
                        for m in messages
                    )
                    if not has_tool_result:
                        raise ValueError(
                            f"Expected tool_result for tool_use_id(s): {[b['id'] for b in tool_use_blocks]}, "
                            "but no valid tool_result block was found in messages."
                        )

            anthropic_params = {
                "model": model,
                "system": system_prompt,
                "messages": messages,
                "max_tokens": kwargs.get("max_tokens", DEFAULT_MAX_TOKENS),
            }

            if tools:
                anthropic_params["tools"] = tools
                anthropic_params["tool_choice"] = {
                    "type": kwargs.get("tool_choice", "auto")
                }

            response = await anthropic_client.messages.create(**anthropic_params)

            if response.stop_reason == "tool_use":
                tool_uses = [
                    block for block in response.content if block.type == "tool_use"
                ]
                if tool_uses:
                    return {
                        "tool_call": tool_uses[0],
                        "tool_calls": tool_uses,
                    }

            # Default text response if not a tool call
            chat_response = "".join(
                part.text for part in response.content if part.type == "text"
            )
            return {"chat_response": chat_response}

    except (OpenAIError, AnthropicError) as api_err:
        return {"error": f"API error: {str(api_err)}"}
    except Exception as e:
        return {"error": f"Unexpected error: {str(e)}"}


async def execute_tool(
    tool_name: str,
    tool_args: str,
    database_manager: Optional[DatabaseManager] = None,
    websearch_manager: Optional[WebSearchManager] = None,
    slack_manager: Optional[SlackNotifier] = None
) -> str:
    """
    Execute a specific tool based on its name and arguments.
    
    Args:
        tool_name: Name of the tool to execute
        tool_args: Arguments for the tool (JSON string)
        database_manager: Database manager instance
        websearch_manager: Web search manager instance
        slack_manager: Slack manager instance
        
    Returns:
        Tool execution result as string
    """
    try:
        args = json.loads(tool_args) if isinstance(tool_args, str) else tool_args
    except json.JSONDecodeError:
        return f"Error: Invalid JSON arguments for tool {tool_name}"
    
    # Web search tool
    if tool_name == "web_search" and websearch_manager:
        query = args.get("query", "")
        try:
            results = await websearch_manager.search(query, num_results=5)
            return f"Web search results for '{query}': {results}"
        except Exception as e:
            return f"Error performing web search: {str(e)}"
    
    # Database query tool
    elif tool_name == "database_query" and database_manager:
        query = args.get("query", "")
        try:
            result = await database_manager.execute(query)
            return f"Database query result: {result}"
        except Exception as e:
            return f"Error executing database query: {str(e)}"
    
    # Math calculator tool
    elif tool_name == "math_calculator":
        expression = args.get("expression", "")
        try:
            # Safe eval for mathematical expressions
            allowed_names = {
                k: v for k, v in __builtins__.items() 
                if k in ['abs', 'round', 'min', 'max', 'sum']
            }
            allowed_names.update({
                'abs': abs, 'round': round, 'min': min, 'max': max, 'sum': sum
            })
            result = eval(expression, {"__builtins__": {}}, allowed_names)
            return f"Calculation result: {result}"
        except Exception as e:
            return f"Error calculating expression: {str(e)}"
    
    # Slack notification tool
    elif tool_name == "slack_notification" and slack_manager:
        message = args.get("message", "")
        channel = args.get("channel", "general")
        try:
            await slack_manager.send_message(message, channel=channel)
            return f"Message sent to Slack channel {channel}"
        except Exception as e:
            return f"Error sending Slack message: {str(e)}"
    
    # Default response for unknown tools
    else:
        return f"Tool '{tool_name}' is not implemented or not available"


async def simple_agent_call(
    user_message: str,
    tools: Optional[List[Dict[str, Any]]] = None,
    provider: str = "openai",
    model: Optional[str] = None,
    temperature: float = 0.7,
    max_tokens: int = 2048,
    **kwargs
) -> str:
    """
    Simple agent call without complex orchestration.
    
    Args:
        user_message: The user's input message
        tools: Optional list of tools
        provider: LLM provider to use
        model: Model to use
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate
        **kwargs: Additional arguments for LLM call
        
    Returns:
        Generated response as string
    """
    messages = [{"role": "user", "content": user_message}]
    
    if tools:
        response = await asynchronous_llm(
            messages=messages, 
            provider=provider,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            **kwargs
        )
    else:
        response = await asynchronous_llm(
            messages=messages,
            provider=provider,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
    
    return response if isinstance(response, str) else response.get("content", "")


def create_agent_config(
    llm_provider: str = "openai",
    model: str = "gpt-4o-mini",
    max_iterations: int = 5,
    enable_caching: bool = True,
    enable_tools: bool = True
) -> Dict[str, Any]:
    """
    Create a configuration dictionary for agent setup.
    
    Args:
        llm_provider: LLM provider to use
        model: Model to use
        max_iterations: Maximum tool call iterations
        enable_caching: Whether to enable caching
        enable_tools: Whether to enable tools
        
    Returns:
        Configuration dictionary
    """
    return {
        "llm_provider": llm_provider,
        "model": model,
        "max_iterations": max_iterations,
        "enable_caching": enable_caching,
        "enable_tools": enable_tools
    } 