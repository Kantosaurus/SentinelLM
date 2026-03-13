"""Proxy configuration via pydantic-settings."""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings


class ProxyConfig(BaseSettings):
    """Configuration for the SentinelLM reference proxy.

    All fields can be overridden via environment variables prefixed with
    ``SENTINELLM_PROXY_`` (e.g. ``SENTINELLM_PROXY_UPSTREAM_URL``).
    """

    upstream_url: str = Field(
        default="https://api.anthropic.com",
        description="Base URL of the upstream LLM API to proxy.",
    )
    listen_host: str = Field(
        default="0.0.0.0",
        description="Host interface to bind the proxy server to.",
    )
    listen_port: int = Field(
        default=8080,
        description="TCP port the proxy server listens on.",
    )
    policy_file: str | None = Field(
        default=None,
        description="Path to a YAML policy file. If None the default permissive policy is used.",
    )
    key_store_path: str = Field(
        default="./keys.json",
        description="Path to the JSON key-store used for ASP signing.",
    )
    webhook_urls: list[str] = Field(
        default_factory=list,
        description="Webhook URLs to receive signed ASP threat reports.",
    )
    log_format: str = Field(
        default="json",
        description="Log output format. 'json' or 'text'.",
    )
    enable_streaming: bool = Field(
        default=True,
        description="Whether to support SSE streaming passthrough.",
    )
    max_request_body_bytes: int = Field(
        default=10 * 1024 * 1024,
        description="Maximum request body size in bytes (default 10 MiB).",
    )

    model_config = {
        "env_prefix": "SENTINELLM_PROXY_",
        "case_sensitive": False,
    }
