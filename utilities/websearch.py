"""
Generic Web Search Utilities

Provides web search and scraping functionality with support for multiple search providers.
"""

import os
import json
import asyncio
import re
from typing import Any, Dict, List, Optional, Union
from datetime import datetime
from enum import Enum
import aiohttp
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse, quote_plus
import time
import random


class SearchProvider(str, Enum):
    """Supported search providers."""
    GOOGLE = "google"
    BING = "bing"
    DUCKDUCKGO = "duckduckgo"
    SERPER = "serper"
    SERPAPI = "serpapi"


class WebSearchManager:
    """Generic web search manager supporting multiple providers."""
    
    def __init__(self, 
                 serper_api_key: Optional[str] = None,
                 serpapi_key: Optional[str] = None,
                 default_provider: SearchProvider = SearchProvider.GOOGLE,
                 user_agent: Optional[str] = None,
                 max_retries: int = 3,
                 delay_between_requests: float = 1.0):
        """
        Initialize web search manager.
        
        Args:
            serper_api_key: Serper API key
            serpapi_key: SerpAPI key
            default_provider: Default search provider
            user_agent: Custom user agent
            max_retries: Maximum retry attempts
            delay_between_requests: Delay between requests in seconds
        """
        self.serper_api_key = serper_api_key or os.getenv("SERPER_API_KEY")
        self.serpapi_key = serpapi_key or os.getenv("SERPAPI_KEY")
        self.default_provider = default_provider
        self.user_agent = user_agent or "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        self.max_retries = max_retries
        self.delay_between_requests = delay_between_requests
        
        # Session for making requests
        self._session = None
    
    async def _get_session(self) -> aiohttp.ClientSession:
        """Get or create HTTP session."""
        if self._session is None or self._session.closed:
            headers = {
                "User-Agent": self.user_agent,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.5",
                "Accept-Encoding": "gzip, deflate",
                "Connection": "keep-alive",
            }
            self._session = aiohttp.ClientSession(headers=headers)
        return self._session
    
    async def _search_google(self, query: str, num_results: int = 10) -> List[Dict[str, Any]]:
        """Search using Google (basic scraping)."""
        session = await self._get_session()
        results = []
        
        try:
            # Google search URL
            search_url = f"https://www.google.com/search?q={quote_plus(query)}&num={num_results}"
            
            async with session.get(search_url) as response:
                if response.status == 200:
                    html = await response.text()
                    soup = BeautifulSoup(html, 'html.parser')
                    
                    # Extract search results
                    for result in soup.select('.g'):
                        title_elem = result.select_one('h3')
                        link_elem = result.select_one('a')
                        snippet_elem = result.select_one('.VwiC3b')
                        
                        if title_elem and link_elem:
                            title = title_elem.get_text(strip=True)
                            link = link_elem.get('href', '')
                            snippet = snippet_elem.get_text(strip=True) if snippet_elem else ""
                            
                            # Clean up Google redirect URLs
                            if link.startswith('/url?q='):
                                link = link.split('/url?q=')[1].split('&')[0]
                            
                            results.append({
                                "title": title,
                                "link": link,
                                "snippet": snippet,
                                "provider": SearchProvider.GOOGLE
                            })
                            
                            if len(results) >= num_results:
                                break
                                
        except Exception as e:
            print(f"Google search failed: {e}")
        
        return results
    
    async def _search_serper(self, query: str, num_results: int = 10) -> List[Dict[str, Any]]:
        """Search using Serper API."""
        if not self.serper_api_key:
            raise ValueError("Serper API key not provided")
        
        session = await self._get_session()
        results = []
        
        try:
            url = "https://google.serper.dev/search"
            headers = {
                "X-API-KEY": self.serper_api_key,
                "Content-Type": "application/json"
            }
            payload = {
                "q": query,
                "num": num_results
            }
            
            async with session.post(url, json=payload, headers=headers) as response:
                if response.status == 200:
                    data = await response.json()
                    
                    if "organic" in data:
                        for result in data["organic"]:
                            results.append({
                                "title": result.get("title", ""),
                                "link": result.get("link", ""),
                                "snippet": result.get("snippet", ""),
                                "provider": SearchProvider.SERPER
                            })
                            
                            if len(results) >= num_results:
                                break
                else:
                    print(f"Serper API error: {response.status}")
                    
        except Exception as e:
            print(f"Serper search failed: {e}")
        
        return results
    
    async def _search_serpapi(self, query: str, num_results: int = 10) -> List[Dict[str, Any]]:
        """Search using SerpAPI."""
        if not self.serpapi_key:
            raise ValueError("SerpAPI key not provided")
        
        session = await self._get_session()
        results = []
        
        try:
            url = "https://serpapi.com/search"
            params = {
                "q": query,
                "api_key": self.serpapi_key,
                "num": num_results,
                "engine": "google"
            }
            
            async with session.get(url, params=params) as response:
                if response.status == 200:
                    data = await response.json()
                    
                    if "organic_results" in data:
                        for result in data["organic_results"]:
                            results.append({
                                "title": result.get("title", ""),
                                "link": result.get("link", ""),
                                "snippet": result.get("snippet", ""),
                                "provider": SearchProvider.SERPAPI
                            })
                            
                            if len(results) >= num_results:
                                break
                else:
                    print(f"SerpAPI error: {response.status}")
                    
        except Exception as e:
            print(f"SerpAPI search failed: {e}")
        
        return results
    
    async def search(self, 
                    query: str, 
                    provider: Optional[SearchProvider] = None,
                    num_results: int = 10,
                    fallback_providers: Optional[List[SearchProvider]] = None) -> List[Dict[str, Any]]:
        """
        Perform web search.
        
        Args:
            query: Search query
            provider: Search provider to use
            num_results: Number of results to return
            fallback_providers: List of fallback providers
            
        Returns:
            List of search results
        """
        provider = provider or self.default_provider
        fallback_providers = fallback_providers or []
        
        # Add current provider to fallback list
        all_providers = [provider] + fallback_providers
        
        for current_provider in all_providers:
            try:
                if current_provider == SearchProvider.GOOGLE:
                    results = await self._search_google(query, num_results)
                elif current_provider == SearchProvider.SERPER:
                    results = await self._search_serper(query, num_results)
                elif current_provider == SearchProvider.SERPAPI:
                    results = await self._search_serpapi(query, num_results)
                else:
                    continue
                
                if results:
                    return results
                    
            except Exception as e:
                print(f"Provider {current_provider} failed: {e}")
                if current_provider == all_providers[-1]:  # Last provider
                    raise Exception(f"All search providers failed. Last error: {e}")
                await asyncio.sleep(self.delay_between_requests)
        
        return []
    
    async def scrape_url(self, url: str, timeout: int = 30) -> Optional[Dict[str, Any]]:
        """
        Scrape content from a URL.
        
        Args:
            url: URL to scrape
            timeout: Request timeout in seconds
            
        Returns:
            Scraped content dictionary
        """
        session = await self._get_session()
        
        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=timeout)) as response:
                if response.status == 200:
                    html = await response.text()
                    soup = BeautifulSoup(html, 'html.parser')
                    
                    # Extract title
                    title = ""
                    title_elem = soup.find('title')
                    if title_elem:
                        title = title_elem.get_text(strip=True)
                    
                    # Extract meta description
                    description = ""
                    meta_desc = soup.find('meta', attrs={'name': 'description'})
                    if meta_desc:
                        description = meta_desc.get('content', '')
                    
                    # Extract main content (simplified)
                    content = ""
                    
                    # Try to find main content areas
                    main_selectors = [
                        'main',
                        'article',
                        '.content',
                        '.main-content',
                        '#content',
                        '#main'
                    ]
                    
                    for selector in main_selectors:
                        main_elem = soup.select_one(selector)
                        if main_elem:
                            # Remove script and style elements
                            for script in main_elem(["script", "style"]):
                                script.decompose()
                            content = main_elem.get_text(separator=' ', strip=True)
                            break
                    
                    # If no main content found, get body text
                    if not content:
                        body = soup.find('body')
                        if body:
                            for script in body(["script", "style"]):
                                script.decompose()
                            content = body.get_text(separator=' ', strip=True)
                    
                    # Clean up content
                    content = re.sub(r'\s+', ' ', content).strip()
                    
                    return {
                        "url": url,
                        "title": title,
                        "description": description,
                        "content": content,
                        "timestamp": datetime.now().isoformat()
                    }
                else:
                    print(f"Failed to scrape {url}: HTTP {response.status}")
                    return None
                    
        except Exception as e:
            print(f"Failed to scrape {url}: {e}")
            return None
    
    async def search_and_scrape(self, 
                               query: str, 
                               provider: Optional[SearchProvider] = None,
                               num_results: int = 5,
                               scrape_content: bool = True) -> List[Dict[str, Any]]:
        """
        Search and optionally scrape content from results.
        
        Args:
            query: Search query
            provider: Search provider
            num_results: Number of search results
            scrape_content: Whether to scrape content from URLs
            
        Returns:
            List of search results with optional scraped content
        """
        # Perform search
        search_results = await self.search(query, provider, num_results)
        
        if not scrape_content:
            return search_results
        
        # Scrape content from top results
        enriched_results = []
        for result in search_results:
            enriched_result = result.copy()
            
            if result.get("link"):
                scraped_content = await self.scrape_url(result["link"])
                if scraped_content:
                    enriched_result["scraped_content"] = scraped_content
            
            enriched_results.append(enriched_result)
            
            # Add delay between scraping requests
            await asyncio.sleep(self.delay_between_requests)
        
        return enriched_results
    
    async def close(self):
        """Close the HTTP session."""
        if self._session and not self._session.closed:
            await self._session.close()


class WebScraper:
    """Standalone web scraper for specific use cases."""
    
    def __init__(self, user_agent: Optional[str] = None, timeout: int = 30):
        """
        Initialize web scraper.
        
        Args:
            user_agent: Custom user agent
            timeout: Request timeout
        """
        self.user_agent = user_agent or "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        self.timeout = timeout
        self._session = None
    
    async def _get_session(self) -> aiohttp.ClientSession:
        """Get or create HTTP session."""
        if self._session is None or self._session.closed:
            headers = {"User-Agent": self.user_agent}
            self._session = aiohttp.ClientSession(headers=headers)
        return self._session
    
    async def scrape_text(self, url: str) -> Optional[str]:
        """Extract text content from URL."""
        session = await self._get_session()
        
        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=self.timeout)) as response:
                if response.status == 200:
                    html = await response.text()
                    soup = BeautifulSoup(html, 'html.parser')
                    
                    # Remove script and style elements
                    for script in soup(["script", "style"]):
                        script.decompose()
                    
                    # Get text content
                    text = soup.get_text(separator=' ', strip=True)
                    return re.sub(r'\s+', ' ', text).strip()
                else:
                    return None
                    
        except Exception as e:
            print(f"Failed to scrape text from {url}: {e}")
            return None
    
    async def scrape_links(self, url: str) -> List[str]:
        """Extract all links from URL."""
        session = await self._get_session()
        
        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=self.timeout)) as response:
                if response.status == 200:
                    html = await response.text()
                    soup = BeautifulSoup(html, 'html.parser')
                    
                    links = []
                    for link in soup.find_all('a', href=True):
                        href = link['href']
                        if href.startswith('http'):
                            links.append(href)
                        elif href.startswith('/'):
                            links.append(urljoin(url, href))
                    
                    return links
                else:
                    return []
                    
        except Exception as e:
            print(f"Failed to scrape links from {url}: {e}")
            return []
    
    async def close(self):
        """Close the HTTP session."""
        if self._session and not self._session.closed:
            await self._session.close()


# Convenience functions
async def search_web(query: str, 
                    provider: SearchProvider = SearchProvider.GOOGLE,
                    num_results: int = 10) -> List[Dict[str, Any]]:
    """Perform web search using default manager."""
    manager = WebSearchManager()
    try:
        return await manager.search(query, provider, num_results)
    finally:
        await manager.close()


async def scrape_webpage(url: str) -> Optional[Dict[str, Any]]:
    """Scrape webpage using default manager."""
    manager = WebSearchManager()
    try:
        return await manager.scrape_url(url)
    finally:
        await manager.close()


async def search_and_scrape(query: str, 
                           num_results: int = 5,
                           scrape_content: bool = True) -> List[Dict[str, Any]]:
    """Search and scrape using default manager."""
    manager = WebSearchManager()
    try:
        return await manager.search_and_scrape(query, num_results=num_results, scrape_content=scrape_content)
    finally:
        await manager.close() 