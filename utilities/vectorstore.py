"""
Vector Store Utilities

This module provides core vector store functionality for general vector operations:
- Text chunking and processing
- Embedding generation
- Vector store ingestion and retrieval
- Collection management
"""

import os
import asyncio
import uuid
import numpy as np
from typing import List, Dict, Any, Optional, Union, Tuple
from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance, Filter, FieldCondition, MatchValue
from dotenv import load_dotenv

load_dotenv()

# Initialize clients
qdrant_client = AsyncQdrantClient(url=os.getenv("QDRANT_URL"))
openai_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# ==================== TEXT CHUNKING FUNCTIONS ====================

async def chunk_content(
    content: str, 
    max_paragraph_length: int = 800, 
    min_chunk_size: int = 40, 
    max_chunks: int = 800
) -> List[str]:
    """
    Split content into chunks for vector storage.
    
    Args:
        content: Text content to chunk
        max_paragraph_length: Maximum length of each chunk
        min_chunk_size: Minimum word count for a chunk
        max_chunks: Maximum number of chunks to create
        
    Returns:
        List of text chunks
    """
    if not content:
        print("No content received for chunking.")
        return []

    paragraphs = content.split("\n\n")
    final_chunks = []

    for paragraph in paragraphs:
        paragraph = paragraph.strip()

        if len(paragraph) > max_paragraph_length:
            sentences = paragraph.replace("\n", " ").split(". ")
            current_chunk = []
            sentence_chunks = []

            for sentence in sentences:
                sentence = sentence.strip()

                if len(sentence) > max_paragraph_length:
                    long_parts = await split_sentence_on_word_boundary(
                        sentence, max_paragraph_length
                    )
                    sentence_chunks.extend(long_parts)
                else:
                    if (
                        len(" ".join(current_chunk) + " " + sentence)
                        > max_paragraph_length
                    ):
                        if current_chunk:
                            sentence_chunks.append(" ".join(current_chunk))
                        current_chunk = [sentence]
                    else:
                        current_chunk.append(sentence)

            if current_chunk:
                sentence_chunks.append(" ".join(current_chunk))
            final_chunks.extend(sentence_chunks)
        else:
            if len(paragraph.split()) > min_chunk_size:
                final_chunks.append(paragraph)

    if len(final_chunks) > max_chunks:
        final_chunks = final_chunks[:max_chunks]

    cleaned_chunks = [
        chunk.strip() for chunk in final_chunks if len(chunk.split()) >= min_chunk_size
    ]

    return cleaned_chunks


async def split_sentence_on_word_boundary(sentence: str, max_paragraph_length: int) -> List[str]:
    """
    Split a long sentence into smaller chunks on word boundaries.
    
    Args:
        sentence: Sentence to split
        max_paragraph_length: Maximum length of each chunk
        
    Returns:
        List of sentence chunks
    """
    words = sentence.split()
    current_chunk = []
    sentence_chunks = []
    current_length = 0

    for word in words:
        # Handle words longer than max length
        if len(word) > max_paragraph_length:
            # Finalize the current chunk
            if current_chunk:
                sentence_chunks.append(" ".join(current_chunk))
                current_chunk = []
                current_length = 0
            # Split the long word into smaller chunks
            for i in range(0, len(word), max_paragraph_length):
                sentence_chunks.append(word[i : i + max_paragraph_length])
            continue

        # Add word to current chunk if it fits
        if current_length + len(word) + 1 > max_paragraph_length:
            sentence_chunks.append(" ".join(current_chunk))
            current_chunk = []
            current_length = 0

        current_chunk.append(word)
        current_length += len(word) + 1

    # Finalize the last chunk
    if current_chunk:
        sentence_chunks.append(" ".join(current_chunk))

    return sentence_chunks


def chunk_text_by_tokens(text: str, max_tokens: int = 200) -> List[str]:
    """
    Chunk text based on token count using tiktoken.
    
    Args:
        text: Text to chunk
        max_tokens: Maximum tokens per chunk
        
    Returns:
        List of text chunks
    """
    try:
        import tiktoken
        
        tokenizer = tiktoken.encoding_for_model("text-embedding-ada-002")
        words = [word for word in text.split() if word.strip()]
        chunks = []
        current_chunk = []

        for word in words:
            current_chunk.append(word)
            tokenized_len = len(tokenizer.encode(" ".join(current_chunk)))
            if tokenized_len > max_tokens:
                chunk = " ".join(current_chunk[:-1]).strip()
                if chunk:
                    chunks.append(chunk)
                current_chunk = [word]

        # Add remaining chunk
        final_chunk = " ".join(current_chunk).strip()
        if final_chunk:
            chunks.append(final_chunk)

        return chunks
    except ImportError:
        print("tiktoken not available, falling back to character-based chunking")
        return chunk_content(text, max_paragraph_length=max_tokens * 4)


# ==================== EMBEDDING FUNCTIONS ====================

async def generate_embeddings_batch(
    texts: List[str], 
    model: str = "text-embedding-3-small", 
    timeout: int = 120
) -> np.ndarray:
    """
    Generate embeddings for a batch of texts.
    
    Args:
        texts: List of texts to embed
        model: Embedding model to use
        timeout: Request timeout in seconds
        
    Returns:
        Array of embeddings
    """
    try:
        response = await asyncio.wait_for(
            openai_client.embeddings.create(input=texts, model=model), 
            timeout=timeout
        )
        return np.array([np.array(embedding.embedding) for embedding in response.data])
    except Exception as e:
        print(f"Error generating embeddings: {e}")
        return np.array([])


async def generate_query_embedding(
    query: str, 
    model: str = "text-embedding-3-small", 
    timeout: int = 120
) -> Optional[np.ndarray]:
    """
    Generate embedding for a single query.
    
    Args:
        query: Query text to embed
        model: Embedding model to use
        timeout: Request timeout in seconds
        
    Returns:
        Query embedding or None if failed
    """
    try:
        response = await asyncio.wait_for(
            openai_client.embeddings.create(input=[query], model=model), 
            timeout=timeout
        )
        return np.array(response.data[0].embedding)
    except Exception as e:
        print(f"Error generating query embedding: {e}")
        return None


async def embed_content_in_bulk(
    chunks: List[str], 
    batch_size: int = 10, 
    model: str = "text-embedding-3-small", 
    timeout: int = 120
) -> np.ndarray:
    """
    Generate embeddings for content chunks in parallel batches.
    
    Args:
        chunks: List of text chunks
        batch_size: Number of chunks to process in parallel
        model: Embedding model to use
        timeout: Request timeout in seconds
        
    Returns:
        Array of embeddings
    """
    if not chunks:
        return np.array([])

    all_embeddings = []
    
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        try:
            batch_embeddings = await generate_embeddings_batch(batch, model, timeout)
            if batch_embeddings.size > 0:
                all_embeddings.extend(batch_embeddings)
        except Exception as e:
            print(f"Error processing batch {i//batch_size}: {e}")
            continue

    return np.array(all_embeddings) if all_embeddings else np.array([])


# ==================== VECTOR STORE INGESTION FUNCTIONS ====================

async def create_collection(
    collection_name: str, 
    vector_size: int = 1536, 
    distance: Distance = Distance.COSINE
) -> bool:
    """
    Create a new collection in the vector store.
    
    Args:
        collection_name: Name of the collection
        vector_size: Size of the embedding vectors
        distance: Distance metric for similarity search
        
    Returns:
        True if collection created successfully
    """
    try:
        await qdrant_client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=distance),
        )
        return True
    except Exception as e:
        print(f"Error creating collection {collection_name}: {e}")
        return False


async def check_collection_exists(collection_name: str) -> bool:
    """
    Check if a collection exists.
    
    Args:
        collection_name: Name of the collection
        
    Returns:
        True if collection exists
    """
    try:
        await qdrant_client.get_collection(collection_name)
        return True
    except Exception:
        return False


async def ingest_data_in_bulk(
    data: List[Dict[str, Any]], 
    collection_name: str,
    batch_size: int = 16
) -> bool:
    """
    Ingest data into vector store in batches.
    
    Args:
        data: List of data dictionaries with 'vector' and 'payload' keys
        collection_name: Name of the collection
        batch_size: Size of batches for ingestion
        
    Returns:
        True if ingestion successful
    """
    if not data:
        print("No data to ingest")
        return False

    try:
        # Check if collection exists, create if not
        if not await check_collection_exists(collection_name):
            vector_size = len(data[0]["vector"])
            await create_collection(collection_name, vector_size)

        points = []
        for item in data:
            vector = item["vector"]
            payload = item.get("payload", {})
            point_id = str(uuid.uuid4())
            points.append(PointStruct(id=point_id, vector=vector, payload=payload))

        # Ingest in batches
        for i in range(0, len(points), batch_size):
            batch = points[i : i + batch_size]
            try:
                await qdrant_client.upsert(collection_name=collection_name, points=batch)
            except Exception as e:
                print(f"Error ingesting batch starting at index {i}: {e}")
                return False

        return True
    except Exception as e:
        print(f"Error in bulk ingestion: {e}")
        return False


async def process_and_ingest(
    content: str, 
    collection_name: str,
    metadata: Optional[Dict[str, Any]] = None
) -> bool:
    """
    Process content and ingest into vector store.
    
    Args:
        content: Text content to process and ingest
        collection_name: Name of the collection
        metadata: Additional metadata to include in payload
        
    Returns:
        True if ingestion successful
    """
    try:
        # Chunk the content
        chunks = await chunk_content(content)
        if not chunks:
            print(f"No valid chunks to process for collection {collection_name}")
            return False

        # Generate embeddings
        embeddings = await embed_content_in_bulk(chunks)
        if embeddings.size == 0:
            print(f"No embeddings generated for collection {collection_name}")
            return False

        # Prepare data for ingestion
        data = []
        for embedding, chunk in zip(embeddings, chunks):
            payload = {"text": chunk}
            if metadata:
                payload.update(metadata)
            
            data.append({
                "vector": embedding.tolist(),
                "payload": payload,
            })

        # Ingest into vector store
        return await ingest_data_in_bulk(data, collection_name)

    except Exception as e:
        print(f"Error in process_and_ingest for collection {collection_name}: {e}")
        return False


# ==================== VECTOR STORE RETRIEVAL FUNCTIONS ====================

async def retrieve_relevant_chunks(
    query: str, 
    collection_name: str, 
    top_k: int = 5,
    score_threshold: Optional[float] = None
) -> List[Dict[str, Any]]:
    """
    Retrieve relevant chunks from vector store.
    
    Args:
        query: Search query
        collection_name: Name of the collection
        top_k: Number of results to return
        score_threshold: Minimum similarity score threshold
        
    Returns:
        List of relevant chunks with metadata
    """
    try:
        query_embedding = await generate_query_embedding(query)
        if query_embedding is None:
            return []

        search_results = await qdrant_client.query_points(
            collection_name=collection_name,
            query=query_embedding.tolist(),
            limit=top_k,
            with_payload=True,
            score_threshold=score_threshold
        )

        return [
            {
                "text": result.payload.get("text", ""),
                "score": result.score,
                "metadata": {k: v for k, v in result.payload.items() if k != "text"}
            }
            for result in search_results.points
        ]
    except Exception as e:
        print(f"Error retrieving chunks: {e}")
        return []


async def retrieve_relevant_chunks_with_filter(
    query: str, 
    collection_name: str, 
    filter_conditions: Dict[str, Any],
    top_k: int = 5,
    score_threshold: Optional[float] = None
) -> List[Dict[str, Any]]:
    """
    Retrieve relevant chunks with filter conditions.
    
    Args:
        query: Search query
        collection_name: Name of the collection
        filter_conditions: Filter conditions for the search
        top_k: Number of results to return
        score_threshold: Minimum similarity score threshold
        
    Returns:
        List of relevant chunks with metadata
    """
    try:
        query_embedding = await generate_query_embedding(query)
        if query_embedding is None:
            return []

        # Build filter
        filter_conditions_list = []
        for key, value in filter_conditions.items():
            filter_conditions_list.append(
                FieldCondition(key=key, match=MatchValue(value=value))
            )
        
        search_filter = Filter(must=filter_conditions_list)

        search_results = await qdrant_client.query_points(
            collection_name=collection_name,
            query=query_embedding.tolist(),
            query_filter=search_filter,
            limit=top_k,
            with_payload=True,
            score_threshold=score_threshold
        )

        return [
            {
                "text": result.payload.get("text", ""),
                "score": result.score,
                "metadata": {k: v for k, v in result.payload.items() if k != "text"}
            }
            for result in search_results.points
        ]
    except Exception as e:
        print(f"Error retrieving chunks with filter: {e}")
        return []


# ==================== COLLECTION MANAGEMENT FUNCTIONS ====================

async def list_collections() -> List[str]:
    """
    List all collections in the vector store.
    
    Returns:
        List of collection names
    """
    try:
        collections = await qdrant_client.get_collections()
        return [collection.name for collection in collections.collections]
    except Exception as e:
        print(f"Error listing collections: {e}")
        return []


async def delete_collection(collection_name: str) -> bool:
    """
    Delete a collection from the vector store.
    
    Args:
        collection_name: Name of the collection to delete
        
    Returns:
        True if deletion successful
    """
    try:
        await qdrant_client.delete_collection(collection_name)
        return True
    except Exception as e:
        print(f"Error deleting collection {collection_name}: {e}")
        return False


async def get_collection_info(collection_name: str) -> Optional[Dict[str, Any]]:
    """
    Get information about a collection.
    
    Args:
        collection_name: Name of the collection
        
    Returns:
        Collection information dictionary
    """
    try:
        collection_info = await qdrant_client.get_collection(collection_name)
        return {
            "name": collection_info.name,
            "vectors_count": collection_info.vectors_count,
            "points_count": collection_info.points_count,
            "segments_count": collection_info.segments_count,
            "config": collection_info.config.dict() if collection_info.config else None
        }
    except Exception as e:
        print(f"Error getting collection info for {collection_name}: {e}")
        return None 