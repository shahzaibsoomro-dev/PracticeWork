"""
Core Configuration

This file contains core application configuration settings.
Add your configuration classes and settings here.
"""

from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application settings"""
    
    # Basic app settings
    app_name: str = "FastAPI App"
    debug: bool = True
    host: str = "0.0.0.0"
    port: int = 8000
    
    # Database settings (if needed)
    database_url: Optional[str] = None
    
    # API settings
    api_key: Optional[str] = None
    
    class Config:
        env_file = ".env"


# Create settings instance
settings = Settings() 