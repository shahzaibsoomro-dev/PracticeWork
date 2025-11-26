"""
Data Models and Schemas

This file contains Pydantic models for request/response validation.
Add your data models here.
"""

from pydantic import BaseModel
from typing import Optional, List
from datetime import datetime


class UserBase(BaseModel):
    """Base user model"""
    email: str
    name: str


class UserCreate(UserBase):
    """User creation model"""
    password: str


class UserResponse(UserBase):
    """User response model"""
    id: int
    created_at: datetime
    
    class Config:
        from_attributes = True


class ItemBase(BaseModel):
    """Base item model"""
    title: str
    description: Optional[str] = None


class ItemCreate(ItemBase):
    """Item creation model"""
    pass


class ItemResponse(ItemBase):
    """Item response model"""
    id: int
    owner_id: int
    created_at: datetime
    
    class Config:
        from_attributes = True


class HealthResponse(BaseModel):
    """Health check response model"""
    status: str
    timestamp: str 