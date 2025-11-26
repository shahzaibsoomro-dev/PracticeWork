"""
Generic Caching Utilities

Provides caching functionality with support for Redis and in-memory caching.
"""

import json
import pickle
import hashlib
import asyncio
from typing import Any, Optional, Union, Dict
from datetime import datetime, timedelta
from functools import wraps

# Make redis optional
try:
    import redis.asyncio as redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    redis = None


class CacheManager:
    """Generic cache manager supporting Redis and in-memory caching."""
    
    def __init__(self, redis_url: Optional[str] = None, default_ttl: int = 3600):
        """
        Initialize cache manager.
        
        Args:
            redis_url: Redis connection URL (e.g., 'redis://localhost:6379')
            default_ttl: Default time-to-live in seconds
        """
        self.redis_url = redis_url
        self.default_ttl = default_ttl
        self._redis_client = None
        self._memory_cache = {}
        self._memory_cache_timestamps = {}
        
        if redis_url and not REDIS_AVAILABLE:
            print("Warning: Redis URL provided but redis package not installed. Using in-memory cache only.")
        
    async def _get_redis_client(self) -> Optional[redis.Redis]:
        """Get Redis client connection."""
        if not self.redis_url or not REDIS_AVAILABLE:
            return None
            
        if self._redis_client is None:
            try:
                self._redis_client = redis.from_url(self.redis_url)
                await self._redis_client.ping()
            except Exception as e:
                print(f"Redis connection failed: {e}")
                self._redis_client = None
                
        return self._redis_client
    
    def _generate_key(self, key: str, prefix: str = "") -> str:
        """Generate a cache key."""
        if prefix:
            return f"{prefix}:{key}"
        return key
    
    def _serialize_value(self, value: Any) -> str:
        """Serialize value for storage."""
        try:
            return json.dumps(value)
        except (TypeError, ValueError):
            return pickle.dumps(value).hex()
    
    def _deserialize_value(self, value: str) -> Any:
        """Deserialize value from storage."""
        try:
            return json.loads(value)
        except (json.JSONDecodeError, ValueError):
            try:
                return pickle.loads(bytes.fromhex(value))
            except:
                return value
    
    async def get(self, key: str, prefix: str = "") -> Optional[Any]:
        """
        Get value from cache.
        
        Args:
            key: Cache key
            prefix: Optional key prefix
            
        Returns:
            Cached value or None if not found
        """
        cache_key = self._generate_key(key, prefix)
        
        # Try Redis first
        redis_client = await self._get_redis_client()
        if redis_client:
            try:
                value = await redis_client.get(cache_key)
                if value:
                    return self._deserialize_value(value.decode())
            except Exception as e:
                print(f"Redis get error: {e}")
        
        # Fallback to memory cache
        if cache_key in self._memory_cache:
            timestamp = self._memory_cache_timestamps.get(cache_key, 0)
            if datetime.now().timestamp() - timestamp < self.default_ttl:
                return self._memory_cache[cache_key]
            else:
                # Expired, remove from cache
                del self._memory_cache[cache_key]
                del self._memory_cache_timestamps[cache_key]
        
        return None
    
    async def set(self, key: str, value: Any, ttl: Optional[int] = None, prefix: str = "") -> bool:
        """
        Set value in cache.
        
        Args:
            key: Cache key
            value: Value to cache
            ttl: Time-to-live in seconds (uses default if None)
            prefix: Optional key prefix
            
        Returns:
            True if successful, False otherwise
        """
        cache_key = self._generate_key(key, prefix)
        ttl = ttl or self.default_ttl
        serialized_value = self._serialize_value(value)
        
        # Try Redis first
        redis_client = await self._get_redis_client()
        if redis_client:
            try:
                await redis_client.setex(cache_key, ttl, serialized_value)
                return True
            except Exception as e:
                print(f"Redis set error: {e}")
        
        # Fallback to memory cache
        try:
            self._memory_cache[cache_key] = value
            self._memory_cache_timestamps[cache_key] = datetime.now().timestamp()
            return True
        except Exception as e:
            print(f"Memory cache set error: {e}")
            return False
    
    async def delete(self, key: str, prefix: str = "") -> bool:
        """
        Delete value from cache.
        
        Args:
            key: Cache key
            prefix: Optional key prefix
            
        Returns:
            True if successful, False otherwise
        """
        cache_key = self._generate_key(key, prefix)
        
        # Try Redis first
        redis_client = await self._get_redis_client()
        if redis_client:
            try:
                await redis_client.delete(cache_key)
            except Exception as e:
                print(f"Redis delete error: {e}")
        
        # Remove from memory cache
        try:
            if cache_key in self._memory_cache:
                del self._memory_cache[cache_key]
                del self._memory_cache_timestamps[cache_key]
            return True
        except Exception as e:
            print(f"Memory cache delete error: {e}")
            return False
    
    async def clear(self, prefix: str = "") -> bool:
        """
        Clear all cached values with optional prefix.
        
        Args:
            prefix: Optional prefix to clear only specific keys
            
        Returns:
            True if successful, False otherwise
        """
        # Clear Redis keys with prefix
        redis_client = await self._get_redis_client()
        if redis_client and prefix:
            try:
                pattern = f"{prefix}:*"
                keys = await redis_client.keys(pattern)
                if keys:
                    await redis_client.delete(*keys)
            except Exception as e:
                print(f"Redis clear error: {e}")
        
        # Clear memory cache
        try:
            if prefix:
                keys_to_remove = [k for k in self._memory_cache.keys() if k.startswith(f"{prefix}:")]
                for key in keys_to_remove:
                    del self._memory_cache[key]
                    del self._memory_cache_timestamps[key]
            else:
                self._memory_cache.clear()
                self._memory_cache_timestamps.clear()
            return True
        except Exception as e:
            print(f"Memory cache clear error: {e}")
            return False
    
    async def exists(self, key: str, prefix: str = "") -> bool:
        """
        Check if key exists in cache.
        
        Args:
            key: Cache key
            prefix: Optional key prefix
            
        Returns:
            True if key exists, False otherwise
        """
        return await self.get(key, prefix) is not None


def cache_result(ttl: int = 3600, prefix: str = "", key_func=None):
    """
    Decorator to cache function results.
    
    Args:
        ttl: Time-to-live in seconds
        prefix: Cache key prefix
        key_func: Function to generate cache key from function args
        
    Example:
        @cache_result(ttl=1800, prefix="api")
        async def fetch_user_data(user_id: str):
            # Function implementation
            pass
    """
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            # Generate cache key
            if key_func:
                cache_key = key_func(*args, **kwargs)
            else:
                # Default key generation
                key_parts = [func.__name__]
                if args:
                    key_parts.extend([str(arg) for arg in args])
                if kwargs:
                    key_parts.extend([f"{k}={v}" for k, v in sorted(kwargs.items())])
                cache_key = hashlib.md5(":".join(key_parts).encode()).hexdigest()
            
            # Try to get from cache
            cache_manager = CacheManager()
            cached_result = await cache_manager.get(cache_key, prefix)
            if cached_result is not None:
                return cached_result
            
            # Execute function and cache result
            result = await func(*args, **kwargs)
            await cache_manager.set(cache_key, result, ttl, prefix)
            return result
        
        return wrapper
    return decorator 