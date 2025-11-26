"""
Greeting Models

Pydantic models for greeting API requests and responses.
"""

from pydantic import BaseModel


class GreetingRequest(BaseModel):
    """Request model for greeting endpoint"""
    name: str


class GreetingResponse(BaseModel):
    """Response model for greeting endpoint"""
    message: str 