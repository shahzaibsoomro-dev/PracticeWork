"""
Generic Tools Utilities

Provides tool definitions and formatting functions for agent operations.
"""

import json
from typing import Dict, Any, List, Optional


# Generic tool definitions
tools_ref = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for information",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query"
                    },
                    "num_results": {
                        "type": "integer",
                        "description": "Number of results to return",
                        "default": 5
                    }
                },
                "required": ["query"]
            }
        }
    }
]


def format_tool_messages(tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Format tools for LLM consumption.
    
    Args:
        tools: List of tool definitions
        
    Returns:
        Formatted tool messages
    """
    return [
        {
            "role": "system",
            "content": f"You have access to the following tools: {json.dumps(tools, indent=2)}"
        }
    ]


def get_tool_by_name(tool_name: str) -> Optional[Dict[str, Any]]:
    """
    Get a tool definition by name.
    
    Args:
        tool_name: Name of the tool
        
    Returns:
        Tool definition or None if not found
    """
    for tool in tools_ref:
        if tool.get("function", {}).get("name") == tool_name:
            return tool
    return None


def validate_tool_arguments(tool_name: str, arguments: Dict[str, Any]) -> bool:
    """
    Validate tool arguments against the tool definition.
    
    Args:
        tool_name: Name of the tool
        arguments: Arguments to validate
        
    Returns:
        True if valid, False otherwise
    """
    tool = get_tool_by_name(tool_name)
    if not tool:
        return False
    
    required_params = tool.get("function", {}).get("parameters", {}).get("required", [])
    
    for param in required_params:
        if param not in arguments:
            return False
    
    return True

