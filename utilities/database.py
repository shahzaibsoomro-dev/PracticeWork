"""
Generic Database Utilities

Provides database connection and query utilities for PostgreSQL and Elasticsearch.
"""

import os
import json
import asyncio
import tempfile
import base64
from typing import Any, Dict, List, Optional, Union, Tuple
from contextlib import asynccontextmanager
import psycopg
import asyncpg
from elasticsearch import AsyncElasticsearch
from elasticsearch.exceptions import ConnectionError as ESConnectionError


class DatabaseManager:
    """Base database manager class."""
    
    def __init__(self):
        self._connections = {}
        self._locks = {}
    
    async def _get_lock(self, name: str) -> asyncio.Lock:
        """Get or create a lock for connection management."""
        if name not in self._locks or self._locks[name]._loop != asyncio.get_running_loop():
            self._locks[name] = asyncio.Lock()
        return self._locks[name]
    
    async def close_all(self):
        """Close all database connections."""
        for conn in self._connections.values():
            if hasattr(conn, 'close'):
                await conn.close()
        self._connections.clear()


class PostgresManager(DatabaseManager):
    """PostgreSQL database manager."""
    
    def __init__(self, 
                 host: Optional[str] = None,
                 port: int = 5432,
                 database: Optional[str] = None,
                 username: Optional[str] = None,
                 password: Optional[str] = None,
                 ssl_mode: str = "prefer",
                 ssl_cert: Optional[str] = None,
                 ssl_key: Optional[str] = None,
                 ssl_root_cert: Optional[str] = None):
        """
        Initialize PostgreSQL manager.
        
        Args:
            host: Database host
            port: Database port
            database: Database name
            username: Database username
            password: Database password
            ssl_mode: SSL mode
            ssl_cert: SSL certificate (base64 encoded)
            ssl_key: SSL key (base64 encoded)
            ssl_root_cert: SSL root certificate (base64 encoded)
        """
        super().__init__()
        self.host = host or os.getenv("DB_HOST", "localhost")
        self.port = port
        self.database = database or os.getenv("DB_DATABASE", "postgres")
        self.username = username or os.getenv("DB_USERNAME", "postgres")
        self.password = password or os.getenv("DB_PASSWORD", "")
        self.ssl_mode = ssl_mode or os.getenv("SSL_MODE", "prefer")
        self.ssl_cert = ssl_cert or os.getenv("SSL_CERT")
        self.ssl_key = ssl_key or os.getenv("SSL_KEY")
        self.ssl_root_cert = ssl_root_cert or os.getenv("SSL_ROOT_CERT")
    
    def _decode_base64(self, base64_string: str) -> str:
        """Decode base64 string."""
        padding_needed = len(base64_string) % 4
        if padding_needed:
            base64_string += "=" * (4 - padding_needed)
        return base64.b64decode(base64_string.encode()).decode()
    
    async def _create_ssl_files(self) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """Create temporary SSL certificate files."""
        ssl_cert_path = None
        ssl_key_path = None
        ssl_root_cert_path = None
        
        if self.ssl_cert:
            ssl_cert_file = tempfile.NamedTemporaryFile(suffix=".pem", delete=False)
            ssl_cert_file.write(self._decode_base64(self.ssl_cert).encode())
            ssl_cert_path = ssl_cert_file.name
            ssl_cert_file.close()
        
        if self.ssl_key:
            ssl_key_file = tempfile.NamedTemporaryFile(suffix=".pem", delete=False)
            ssl_key_file.write(self._decode_base64(self.ssl_key).encode())
            ssl_key_path = ssl_key_file.name
            ssl_key_file.close()
        
        if self.ssl_root_cert:
            ssl_root_cert_file = tempfile.NamedTemporaryFile(suffix=".pem", delete=False)
            ssl_root_cert_file.write(self._decode_base64(self.ssl_root_cert).encode())
            ssl_root_cert_path = ssl_root_cert_file.name
            ssl_root_cert_file.close()
        
        return ssl_cert_path, ssl_key_path, ssl_root_cert_path
    
    async def get_connection(self, name: str = "default") -> psycopg.AsyncConnection:
        """Get or create a database connection."""
        async with await self._get_lock(name):
            if name not in self._connections or self._connections[name].closed:
                try:
                    conn_params = {
                        "dbname": self.database,
                        "user": self.username,
                        "password": self.password,
                        "host": self.host,
                        "port": self.port,
                        "sslmode": self.ssl_mode,
                    }
                    
                    # Add SSL parameters if available
                    if any([self.ssl_cert, self.ssl_key, self.ssl_root_cert]):
                        ssl_cert_path, ssl_key_path, ssl_root_cert_path = await self._create_ssl_files()
                        if ssl_cert_path:
                            conn_params["sslcert"] = ssl_cert_path
                        if ssl_key_path:
                            conn_params["sslkey"] = ssl_key_path
                        if ssl_root_cert_path:
                            conn_params["sslrootcert"] = ssl_root_cert_path
                    
                    self._connections[name] = await psycopg.AsyncConnection.connect(**conn_params)
                except Exception as e:
                    raise Exception(f"Failed to connect to PostgreSQL: {e}")
        
        return self._connections[name]
    
    @asynccontextmanager
    async def get_cursor(self, name: str = "default"):
        """Get a database cursor with automatic cleanup."""
        conn = await self.get_connection(name)
        async with conn.cursor() as cursor:
            yield cursor
    
    async def execute(self, query: str, params: Optional[Tuple] = None, name: str = "default") -> Any:
        """Execute a query."""
        async with self.get_cursor(name) as cursor:
            await cursor.execute(query, params)
            return cursor
    
    async def fetch_one(self, query: str, params: Optional[Tuple] = None, name: str = "default") -> Optional[Tuple]:
        """Fetch a single row."""
        async with self.get_cursor(name) as cursor:
            await cursor.execute(query, params)
            return await cursor.fetchone()
    
    async def fetch_all(self, query: str, params: Optional[Tuple] = None, name: str = "default") -> List[Tuple]:
        """Fetch all rows."""
        async with self.get_cursor(name) as cursor:
            await cursor.execute(query, params)
            return await cursor.fetchall()
    
    async def fetch_dict(self, query: str, params: Optional[Tuple] = None, name: str = "default") -> List[Dict]:
        """Fetch all rows as dictionaries."""
        async with self.get_cursor(name) as cursor:
            await cursor.execute(query, params)
            columns = [desc[0] for desc in cursor.description]
            rows = await cursor.fetchall()
            return [dict(zip(columns, row)) for row in rows]
    
    async def insert(self, query: str, params: Optional[Tuple] = None, name: str = "default") -> Any:
        """Insert data and return the result."""
        async with self.get_cursor(name) as cursor:
            await cursor.execute(query, params)
            return cursor
    
    async def delete(self, query: str, params: Optional[Tuple] = None, name: str = "default") -> Any:
        """Delete data and return the result."""
        async with self.get_cursor(name) as cursor:
            await cursor.execute(query, params)
            return cursor
    
    async def transaction(self, name: str = "default"):
        """Get a transaction context manager."""
        conn = await self.get_connection(name)
        return conn.transaction()


class ElasticsearchManager(DatabaseManager):
    """Elasticsearch database manager."""
    
    def __init__(self, 
                 hosts: Optional[List[str]] = None,
                 username: Optional[str] = None,
                 password: Optional[str] = None,
                 api_key: Optional[str] = None,
                 timeout: int = 30):
        """
        Initialize Elasticsearch manager.
        
        Args:
            hosts: List of Elasticsearch hosts
            username: Elasticsearch username
            password: Elasticsearch password
            api_key: Elasticsearch API key
            timeout: Connection timeout
        """
        super().__init__()
        self.hosts = hosts or [os.getenv("ES_HOST", "http://localhost:9200")]
        self.username = username or os.getenv("ES_USERNAME")
        self.password = password or os.getenv("ES_PASSWORD")
        self.api_key = api_key or os.getenv("ES_API_KEY")
        self.timeout = timeout
    
    async def get_client(self, name: str = "default") -> AsyncElasticsearch:
        """Get or create an Elasticsearch client."""
        async with await self._get_lock(name):
            if name not in self._connections:
                try:
                    client_config = {
                        "hosts": self.hosts,
                        "timeout": self.timeout,
                        "retry_on_timeout": True,
                        "max_retries": 3,
                    }
                    
                    if self.api_key:
                        client_config["api_key"] = self.api_key
                    elif self.username and self.password:
                        client_config["basic_auth"] = (self.username, self.password)
                    
                    self._connections[name] = AsyncElasticsearch(**client_config)
                    
                    # Test connection
                    await self._connections[name].info()
                except Exception as e:
                    raise Exception(f"Failed to connect to Elasticsearch: {e}")
        
        return self._connections[name]
    
    async def index_document(self, 
                           index: str, 
                           document: Dict[str, Any], 
                           doc_id: Optional[str] = None,
                           name: str = "default") -> Dict[str, Any]:
        """Index a document."""
        client = await self.get_client(name)
        try:
            response = await client.index(
                index=index,
                document=document,
                id=doc_id
            )
            return response
        except Exception as e:
            raise Exception(f"Failed to index document: {e}")
    
    async def get_document(self, 
                          index: str, 
                          doc_id: str,
                          name: str = "default") -> Optional[Dict[str, Any]]:
        """Get a document by ID."""
        client = await self.get_client(name)
        try:
            response = await client.get(index=index, id=doc_id)
            return response["_source"]
        except Exception as e:
            return None
    
    async def search(self, 
                    index: str, 
                    query: Dict[str, Any],
                    size: int = 10,
                    from_: int = 0,
                    name: str = "default") -> Dict[str, Any]:
        """Search documents."""
        client = await self.get_client(name)
        try:
            response = await client.search(
                index=index,
                body=query,
                size=size,
                from_=from_
            )
            return response
        except Exception as e:
            raise Exception(f"Failed to search: {e}")
    
    async def update_document(self, 
                             index: str, 
                             doc_id: str, 
                             document: Dict[str, Any],
                             name: str = "default") -> Dict[str, Any]:
        """Update a document."""
        client = await self.get_client(name)
        try:
            response = await client.update(
                index=index,
                id=doc_id,
                body={"doc": document}
            )
            return response
        except Exception as e:
            raise Exception(f"Failed to update document: {e}")
    
    async def delete_document(self, 
                             index: str, 
                             doc_id: str,
                             name: str = "default") -> Dict[str, Any]:
        """Delete a document."""
        client = await self.get_client(name)
        try:
            response = await client.delete(index=index, id=doc_id)
            return response
        except Exception as e:
            raise Exception(f"Failed to delete document: {e}")
    
    async def create_index(self, 
                          index: str, 
                          mappings: Optional[Dict[str, Any]] = None,
                          settings: Optional[Dict[str, Any]] = None,
                          name: str = "default") -> Dict[str, Any]:
        """Create an index."""
        client = await self.get_client(name)
        try:
            body = {}
            if mappings:
                body["mappings"] = mappings
            if settings:
                body["settings"] = settings
            
            response = await client.indices.create(index=index, body=body)
            return response
        except Exception as e:
            raise Exception(f"Failed to create index: {e}")
    
    async def delete_index(self, 
                          index: str,
                          name: str = "default") -> Dict[str, Any]:
        """Delete an index."""
        client = await self.get_client(name)
        try:
            response = await client.indices.delete(index=index)
            return response
        except Exception as e:
            raise Exception(f"Failed to delete index: {e}")
    
    async def index_exists(self, 
                          index: str,
                          name: str = "default") -> bool:
        """Check if an index exists."""
        client = await self.get_client(name)
        try:
            return await client.indices.exists(index=index)
        except Exception as e:
            return False 