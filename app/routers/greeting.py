"""
Greeting Router

API routes for greeting operations.
"""

from fastapi import APIRouter
from app.models.greeting import GreetingRequest, GreetingResponse
from app.utils.greeting import greet

# Create router
router = APIRouter()


@router.post("/greet", response_model=GreetingResponse)
async def greeting_endpoint(request: GreetingRequest) -> GreetingResponse:
    """
    Greet a person by name.
    
    Args:
        request (GreetingRequest): The greeting request containing the name
        
    Returns:
        GreetingResponse: A greeting message
    """
    message = greet(request.name)
    return GreetingResponse(message=message) 