"""
Utility Functions

This file contains helper functions and utilities.
Add your utility functions here.
"""

import hashlib
import logging
from typing import Any, Dict
from datetime import datetime

logger = logging.getLogger(__name__)


def generate_hash(text: str) -> str:
    """Generate SHA-256 hash of text"""
    return hashlib.sha256(text.encode()).hexdigest()


def format_timestamp(dt: datetime) -> str:
    """Format datetime to ISO string"""
    return dt.isoformat()


def validate_email(email: str) -> bool:
    """Simple email validation"""
    return "@" in email and "." in email


def log_request(request_data: Dict[str, Any]) -> None:
    """Log request data"""
    logger.info(f"Request received: {request_data}")


def create_response(data: Any, message: str = "Success") -> Dict[str, Any]:
    """Create standardized API response"""
    return {
        "message": message,
        "data": data,
        "timestamp": datetime.utcnow().isoformat()
    } 