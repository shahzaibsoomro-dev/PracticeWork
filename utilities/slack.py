"""
Generic Slack Utilities

Provides Slack notification functionality with environment-aware messaging.
"""

import os
import json
import asyncio
from typing import Any, Dict, List, Optional, Union
from datetime import datetime
import aiohttp
from enum import Enum


class Environment(str, Enum):
    """Environment types."""
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"


class SlackNotifier:
    """Generic Slack notification manager."""
    
    def __init__(self, 
                 webhook_url: Optional[str] = None,
                 default_channel: Optional[str] = None,
                 environment: Optional[Environment] = None,
                 service_name: str = "service"):
        """
        Initialize Slack notifier.
        
        Args:
            webhook_url: Slack webhook URL
            default_channel: Default channel to send messages to
            environment: Current environment
            service_name: Name of the service sending notifications
        """
        self.webhook_url = webhook_url or os.getenv("SLACK_WEBHOOK_URL")
        self.default_channel = default_channel or os.getenv("SLACK_DEFAULT_CHANNEL")
        self.environment = environment or Environment(os.getenv("ENVIRONMENT", "development").lower())
        self.service_name = service_name
        
        # Environment-specific configurations
        self.config = {
            Environment.DEVELOPMENT: {
                "mention_users": [],
                "mention_channel": False,
                "emoji": ":warning:"
            },
            Environment.STAGING: {
                "mention_users": [
                    "U05C9N0HMRS",  # Example user IDs
                    "U075TFWUQ3H",
                    "U07KGFYC5PU",
                ],
                "mention_channel": False,
                "emoji": ":rotating_light:"
            },
            Environment.PRODUCTION: {
                "mention_users": [],
                "mention_channel": True,
                "emoji": ":rotating_light:"
            }
        }
    
    def _get_mentions(self) -> str:
        """Get user mentions based on environment."""
        env_config = self.config.get(self.environment, {})
        mentions = []
        
        if env_config.get("mention_channel"):
            mentions.append("<!channel>")
        
        for user_id in env_config.get("mention_users", []):
            mentions.append(f"<@{user_id}>")
        
        return " ".join(mentions)
    
    def _format_message(self, 
                       text: str, 
                       title: Optional[str] = None,
                       fields: Optional[List[Dict[str, str]]] = None,
                       color: str = "#36a64f",
                       footer: Optional[str] = None) -> Dict[str, Any]:
        """
        Format message for Slack.
        
        Args:
            text: Main message text
            title: Message title
            fields: List of field dictionaries with 'title' and 'value' keys
            color: Color for the message border
            footer: Footer text
            
        Returns:
            Formatted Slack message
        """
        env_config = self.config.get(self.environment, {})
        emoji = env_config.get("emoji", ":information_source:")
        
        # Build message
        message = {
            "attachments": [{
                "color": color,
                "text": text,
                "footer": footer or f"{self.service_name} • {self.environment.value}",
                "ts": int(datetime.now().timestamp())
            }]
        }
        
        if title:
            message["attachments"][0]["title"] = f"{emoji} {title}"
        
        if fields:
            message["attachments"][0]["fields"] = fields
        
        return message
    
    async def send_message(self, 
                          text: str,
                          title: Optional[str] = None,
                          fields: Optional[List[Dict[str, str]]] = None,
                          color: str = "#36a64f",
                          footer: Optional[str] = None,
                          channel: Optional[str] = None) -> bool:
        """
        Send a message to Slack.
        
        Args:
            text: Message text
            title: Message title
            fields: List of field dictionaries
            color: Message color
            footer: Footer text
            channel: Channel to send to (overrides default)
            
        Returns:
            True if successful, False otherwise
        """
        if not self.webhook_url:
            print("Slack webhook URL not configured")
            return False
        
        try:
            message = self._format_message(text, title, fields, color, footer)
            
            # Add channel if specified
            if channel:
                message["channel"] = channel
            
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    self.webhook_url,
                    json=message,
                    timeout=aiohttp.ClientTimeout(total=10)
                ) as response:
                    if response.status == 200:
                        return True
                    else:
                        print(f"Slack API error: {response.status}, {await response.text()}")
                        return False
                        
        except Exception as e:
            print(f"Failed to send Slack message: {e}")
            return False
    
    async def send_alert(self, 
                        message: str,
                        error: Optional[Exception] = None,
                        context: Optional[Dict[str, Any]] = None,
                        severity: str = "warning") -> bool:
        """
        Send an alert message.
        
        Args:
            message: Alert message
            error: Exception object (optional)
            context: Additional context data
            severity: Alert severity (info, warning, error, critical)
            
        Returns:
            True if successful, False otherwise
        """
        # Determine color based on severity
        colors = {
            "info": "#36a64f",
            "warning": "#ff9500",
            "error": "#ff0000",
            "critical": "#8b0000"
        }
        color = colors.get(severity, "#36a64f")
        
        # Build fields
        fields = []
        
        if error:
            fields.append({
                "title": "Error",
                "value": str(error),
                "short": False
            })
        
        if context:
            for key, value in context.items():
                # Truncate long values
                if len(str(value)) > 1000:
                    value = str(value)[:1000] + "..."
                fields.append({
                    "title": key.title(),
                    "value": str(value),
                    "short": True
                })
        
        # Add environment info
        fields.append({
            "title": "Environment",
            "value": self.environment.value,
            "short": True
        })
        
        fields.append({
            "title": "Service",
            "value": self.service_name,
            "short": True
        })
        
        title = f"ALERT: {severity.upper()}"
        
        return await self.send_message(
            text=message,
            title=title,
            fields=fields,
            color=color
        )
    
    async def send_error_notification(self, 
                                    error: Exception,
                                    traceback: str,
                                    payload: Optional[Any] = None,
                                    route: Optional[str] = None) -> bool:
        """
        Send error notification (similar to qutils implementation).
        
        Args:
            error: Exception that occurred
            traceback: Full traceback string
            payload: Request payload (optional)
            route: API route (optional)
            
        Returns:
            True if successful, False otherwise
        """
        # Skip certain conditions based on environment
        if (self.environment == Environment.DEVELOPMENT and 
            self.service_name != "dialer" and 
            "/app/app/routes/" not in traceback):
            print(traceback)
            return True
        
        # Build message
        message_parts = []
        
        if route:
            message_parts.append(f"**Route:** {route}")
        
        if payload:
            payload_str = str(payload)
            if len(payload_str) > 1000:
                payload_str = payload_str[:1000] + "..."
            message_parts.append(f"**Payload:** {payload_str}")
        
        message_parts.append(f"**Error:** {str(error)}")
        message_parts.append(f"**Traceback:** ```{traceback}```")
        
        message = "\n\n".join(message_parts)
        
        return await self.send_alert(
            message=message,
            error=error,
            context={"route": route} if route else None,
            severity="error"
        )
    
    async def send_success_notification(self, 
                                      message: str,
                                      context: Optional[Dict[str, Any]] = None) -> bool:
        """
        Send success notification.
        
        Args:
            message: Success message
            context: Additional context data
            
        Returns:
            True if successful, False otherwise
        """
        return await self.send_alert(
            message=message,
            context=context,
            severity="info"
        )
    
    async def send_webhook_test(self) -> bool:
        """Test webhook connectivity."""
        return await self.send_message(
            text="This is a test message from the Slack notifier.",
            title="Webhook Test",
            color="#36a64f"
        )


# Convenience functions
async def send_slack_alert(message: str, 
                          error: Optional[Exception] = None,
                          context: Optional[Dict[str, Any]] = None,
                          severity: str = "warning",
                          service_name: str = "service") -> bool:
    """Send a Slack alert using default notifier."""
    notifier = SlackNotifier(service_name=service_name)
    return await notifier.send_alert(message, error, context, severity)


async def send_slack_error(error: Exception,
                          traceback: str,
                          payload: Optional[Any] = None,
                          route: Optional[str] = None,
                          service_name: str = "service") -> bool:
    """Send a Slack error notification using default notifier."""
    notifier = SlackNotifier(service_name=service_name)
    return await notifier.send_error_notification(error, traceback, payload, route)


async def send_slack_success(message: str,
                            context: Optional[Dict[str, Any]] = None,
                            service_name: str = "service") -> bool:
    """Send a Slack success notification using default notifier."""
    notifier = SlackNotifier(service_name=service_name)
    return await notifier.send_success_notification(message, context) 