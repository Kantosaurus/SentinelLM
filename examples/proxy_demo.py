"""SentinelLM proxy demo -- start the reference proxy programmatically."""

# Command-line usage (equivalent):
#   sentinellm-proxy --upstream-url https://api.openai.com --port 8080

from sentinellm.proxy.config import ProxyConfig
from sentinellm.proxy.server import create_app


def main() -> None:
    # Configure the proxy with custom settings.
    config = ProxyConfig(
        upstream_url="https://api.openai.com",
        listen_host="127.0.0.1",
        listen_port=8080,
        log_format="text",
        enable_streaming=True,
    )

    # Build the ASGI application (Starlette + SentinelLM middleware).
    app = create_app(config)

    # Serve with uvicorn.
    try:
        import uvicorn
    except ImportError:
        raise SystemExit("uvicorn is required: pip install uvicorn")

    print(f"Starting SentinelLM proxy -> {config.upstream_url}")
    print(f"Listening on {config.listen_host}:{config.listen_port}")
    uvicorn.run(app, host=config.listen_host, port=config.listen_port)


if __name__ == "__main__":
    main()
