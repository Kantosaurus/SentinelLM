"""SentinelLM reference proxy -- Starlette ASGI application and CLI entry-point."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from sentinellm.analysis.pipeline import AnalysisPipeline
from sentinellm.core.config import SentinelLMConfig
from sentinellm.protocol.keys import FileKeyStore
from sentinellm.proxy.config import ProxyConfig
from sentinellm.proxy.middleware import SentinelLMMiddleware
from sentinellm.proxy.policy import PolicyEngine

logger = logging.getLogger(__name__)

__all__ = ["create_app", "main"]


# ======================================================================
# Health-check endpoint
# ======================================================================


async def _health(request: Request) -> JSONResponse:
    """Simple liveness probe."""
    return JSONResponse({"status": "ok", "service": "sentinellm-proxy"})


# ======================================================================
# Upstream proxy route
# ======================================================================


def _make_proxy_route(upstream_url: str, enable_streaming: bool) -> Any:
    """Return an ASGI endpoint that proxies every request to *upstream_url*.

    If the upstream response has content-type ``text/event-stream`` and
    streaming is enabled, the response is forwarded as an SSE stream.
    """

    async def _proxy(request: Request) -> Response:
        # Reconstruct the target URL.
        path = request.url.path
        query = request.url.query
        target = f"{upstream_url.rstrip('/')}{path}"
        if query:
            target = f"{target}?{query}"

        # Read the inbound body (may have already been consumed by
        # middleware -- Starlette caches it after the first read).
        body = await request.body()

        # Forward headers, stripping hop-by-hop ones.
        forward_headers: dict[str, str] = {}
        _hop_by_hop = frozenset(
            {
                "connection",
                "keep-alive",
                "transfer-encoding",
                "te",
                "trailer",
                "upgrade",
                "host",
            }
        )
        for key, value in request.headers.items():
            if key.lower() not in _hop_by_hop:
                forward_headers[key] = value

        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                upstream_resp = await client.request(
                    method=request.method,
                    url=target,
                    headers=forward_headers,
                    content=body,
                )
        except httpx.HTTPError as exc:
            logger.error("Upstream request to %s failed: %s", target, exc)
            return JSONResponse(
                status_code=502,
                content={
                    "error": "upstream_error",
                    "message": f"Failed to reach upstream: {exc}",
                },
            )

        content_type = upstream_resp.headers.get("content-type", "")

        # SSE streaming passthrough.
        if enable_streaming and "text/event-stream" in content_type:

            async def _stream_chunks():  # type: ignore[no-untyped-def]
                # httpx has already consumed the response into memory by
                # this point (non-streaming client).  Re-emit as a single
                # chunk.  For true streaming a streaming client would be
                # used -- kept simple for the reference implementation.
                yield upstream_resp.content

            resp_headers = dict(upstream_resp.headers)
            # Remove content-length as we are streaming.
            resp_headers.pop("content-length", None)
            resp_headers.pop("transfer-encoding", None)

            return StreamingResponse(
                _stream_chunks(),
                status_code=upstream_resp.status_code,
                headers=resp_headers,
                media_type=content_type,
            )

        # Regular (non-streaming) response.
        resp_headers = dict(upstream_resp.headers)
        resp_headers.pop("content-length", None)
        resp_headers.pop("transfer-encoding", None)

        return Response(
            content=upstream_resp.content,
            status_code=upstream_resp.status_code,
            headers=resp_headers,
            media_type=content_type or None,
        )

    return _proxy


# ======================================================================
# Application factory
# ======================================================================


def create_app(config: ProxyConfig | None = None) -> Starlette:
    """Build and return a fully-configured Starlette ASGI application.

    Parameters
    ----------
    config:
        Proxy configuration.  When ``None``, settings are loaded from
        environment variables (``SENTINELLM_PROXY_*``).

    Returns
    -------
    Starlette
        The ASGI application, ready to be served by Uvicorn or another
        ASGI server.
    """
    if config is None:
        config = ProxyConfig()

    # -- Logging ---------------------------------------------------------
    log_level = logging.INFO
    if config.log_format == "json":
        logging.basicConfig(
            level=log_level,
            format=(
                '{"time":"%(asctime)s","level":"%(levelname)s",'
                '"logger":"%(name)s","msg":"%(message)s"}'
            ),
        )
    else:
        logging.basicConfig(
            level=log_level,
            format="%(asctime)s %(levelname)s %(name)s %(message)s",
        )

    # -- Core components -------------------------------------------------
    sentinel_config = SentinelLMConfig()
    pipeline = AnalysisPipeline(config=sentinel_config)

    # Policy engine.
    policy_engine: PolicyEngine
    if config.policy_file is not None:
        policy_path = Path(config.policy_file)
        policy_engine = PolicyEngine.load_from_file(policy_path)
    else:
        policy_engine = PolicyEngine()  # default permissive

    # Key store for ASP signing.
    key_store = FileKeyStore(store_path=config.key_store_path)

    logger.info(
        "SentinelLM proxy starting: upstream=%s listen=%s:%d policy=%s",
        config.upstream_url,
        config.listen_host,
        config.listen_port,
        config.policy_file or "(default-allow)",
    )

    # -- Routes ----------------------------------------------------------
    proxy_endpoint = _make_proxy_route(
        upstream_url=config.upstream_url,
        enable_streaming=config.enable_streaming,
    )

    routes = [
        Route("/health", endpoint=_health, methods=["GET"]),
        # Catch-all: proxy everything else.
        Route(
            "/{path:path}",
            endpoint=proxy_endpoint,
            methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        ),
        # Also handle the root path itself.
        Route(
            "/",
            endpoint=proxy_endpoint,
            methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        ),
    ]

    app = Starlette(routes=routes)

    # -- Middleware -------------------------------------------------------
    app.add_middleware(
        SentinelLMMiddleware,
        pipeline=pipeline,
        policy_engine=policy_engine,
        key_store=key_store,
        webhook_urls=config.webhook_urls or None,
    )

    return app


# ======================================================================
# CLI entry-point
# ======================================================================


def main() -> None:
    """Parse arguments and run the proxy with Uvicorn."""
    parser = argparse.ArgumentParser(
        prog="sentinellm-proxy",
        description=(
            "SentinelLM reference proxy -- runtime safety layer for LLM APIs."
        ),
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Override listen host (default from config / env).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Override listen port (default from config / env).",
    )
    parser.add_argument(
        "--upstream-url",
        default=None,
        help="Override upstream URL.",
    )
    parser.add_argument(
        "--policy-file",
        default=None,
        help="Path to YAML policy file.",
    )
    parser.add_argument(
        "--key-store",
        default=None,
        help="Path to JSON key-store file.",
    )
    parser.add_argument(
        "--log-format",
        choices=["json", "text"],
        default=None,
        help="Log output format.",
    )

    args = parser.parse_args()

    # Build config from env, then overlay CLI flags.
    overrides: dict[str, Any] = {}
    if args.host is not None:
        overrides["listen_host"] = args.host
    if args.port is not None:
        overrides["listen_port"] = args.port
    if args.upstream_url is not None:
        overrides["upstream_url"] = args.upstream_url
    if args.policy_file is not None:
        overrides["policy_file"] = args.policy_file
    if args.key_store is not None:
        overrides["key_store_path"] = args.key_store
    if args.log_format is not None:
        overrides["log_format"] = args.log_format

    config = ProxyConfig(**overrides)
    app = create_app(config)

    try:
        import uvicorn
    except ImportError:
        print(
            "Error: uvicorn is required. Install with: pip install uvicorn",
            file=sys.stderr,
        )
        sys.exit(1)

    uvicorn.run(app, host=config.listen_host, port=config.listen_port)


if __name__ == "__main__":
    main()
