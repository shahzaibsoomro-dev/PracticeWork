"""
Main API Router Configuration

This file contains the main API router and includes all sub-routers.
It serves as the central point for organizing all API endpoints.
"""

from fastapi import APIRouter

# Create the main router
router = APIRouter()

# Import sub-routers
from app.routers.greeting import router as greeting_router

# Include sub-routers
router.include_router(greeting_router, prefix="/api", tags=["greeting"])


@router.get("/api")
async def api_info():
    """API information endpoint"""
    return {
        "message": "API is working",
        "endpoints": {
            "greet": "/api/greet"
        }
    }


@router.get("/api/status")
async def api_status():
    """API status endpoint"""
    return {
        "status": "active",
        "version": "1.0.0"
    } 