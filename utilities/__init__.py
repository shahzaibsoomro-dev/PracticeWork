"""
Generic Utilities Package

A collection of reusable utilities for common development tasks:
- Caching: Redis and in-memory caching utilities
- Database: PostgreSQL and Elasticsearch connection utilities
- LLM: Multi-provider language model utilities
- Slack: Notification utilities
- Websearch: Web search and scraping utilities
- Agent: Agent orchestration and tool execution
- Tools: Tool definitions and formatting
- Vectorstore: Vector store ingestion and retrieval utilities
"""

from .caching import CacheManager
from .database import DatabaseManager, PostgresManager, ElasticsearchManager
from .llm import asynchronous_llm, asynchronous_streaming_llm, asynchronous_streaming_llm_websearch, extract_json, decode_base64, log_llm_call
from .slack import SlackNotifier, Environment
from .websearch import WebSearchManager, SearchProvider
from .tools import tools_ref, format_tool_messages
from .agent import agent_call, execute_tool, simple_agent_call, create_agent_config
from .vectorstore import (
    # Text chunking
    chunk_content,
    split_sentence_on_word_boundary,
    chunk_text_by_tokens,
    
    # Embedding functions
    generate_embeddings_batch,
    generate_query_embedding,
    embed_content_in_bulk,
    
    # Vector store ingestion
    create_collection,
    check_collection_exists,
    ingest_data_in_bulk,
    process_and_ingest,
    
    # Vector store retrieval
    retrieve_relevant_chunks,
    retrieve_relevant_chunks_with_filter,
    
    # Collection management
    list_collections,
    delete_collection,
    get_collection_info
)

__version__ = "1.0.0"
__all__ = [
    "CacheManager",
    "DatabaseManager", 
    "PostgresManager",
    "ElasticsearchManager",
    "asynchronous_llm",
    "asynchronous_streaming_llm",
    "asynchronous_streaming_llm_websearch",
    "extract_json",
    "decode_base64",
    "log_llm_call",
    "SlackNotifier",
    "WebSearchManager",
    "tools_ref",
    "format_tool_messages",
    "agent_call",
    "execute_tool",
    "simple_agent_call",
    "create_agent_config",
    # Vectorstore functions
    "chunk_content",
    "split_sentence_on_word_boundary",
    "chunk_text_by_tokens",
    "generate_embeddings_batch",
    "generate_query_embedding",
    "embed_content_in_bulk",
    "create_collection",
    "check_collection_exists",
    "ingest_data_in_bulk",
    "process_and_ingest",
    "retrieve_relevant_chunks",
    "retrieve_relevant_chunks_with_filter",
    "list_collections",
    "delete_collection",
    "get_collection_info"
] 