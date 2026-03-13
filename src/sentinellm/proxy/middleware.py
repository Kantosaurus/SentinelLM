"""SentinelLM ASGI middleware — intercepts requests for threat analysis."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from typing import Any

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from sentinellm.analysis.pipeline import AnalysisPipeline
from sentinellm.core.enums import InputSurface, PolicyActionType, TrustLevel, Verdict
from sentinellm.core.models import AnalysisRequest
from sentinellm.proxy.policy import PolicyEngine
from sentinellm.proxy.webhooks import WebhookEmitter

logger = logging.getLogger(__name__)

_THROTTLE_DELAY_SECONDS = 2.0


class SentinelLMMiddleware(BaseHTTPMiddleware):

    def __init__(
        self,
        app: Any,
        pipeline: AnalysisPipeline,
        policy_engine: PolicyEngine,
        key_store: Any,
        webhook_urls: list[str] | None = None,
    ) -> None:
        super().__init__(app)
        self._pipeline = pipeline
        self._policy_engine = policy_engine
        self._key_store = key_store
        self._webhook_emitter: WebhookEmitter | None = None
        if webhook_urls:
            self._webhook_emitter = WebhookEmitter(urls=webhook_urls, key_store=key_store)

    async def dispatch(self, request: Request, call_next: Any) -> Response:
        request_id = str(uuid.uuid4())

        if request.method != "POST":
            response = await call_next(request)
            response.headers["X-SentinelLM-Request-Id"] = request_id
            return response

        body_bytes = await request.body()
        prompt_text = self._extract_prompt(body_bytes)

        if prompt_text is None:
            response = await call_next(request)
            response.headers["X-SentinelLM-Request-Id"] = request_id
            return response

        analysis_request = AnalysisRequest(
            content=prompt_text,
            surface=InputSurface.USER_PROMPT,
            trust_level=TrustLevel.UNTRUSTED,
            conversation_id=request_id,
            turn_number=1,
        )

        try:
            pipeline_result = await self._pipeline.analyze(analysis_request)
        except Exception:
            logger.exception("Analysis pipeline error for request %s", request_id)
            response = await call_next(request)
            response.headers["X-SentinelLM-Request-Id"] = request_id
            response.headers["X-SentinelLM-Verdict"] = "error"
            return response

        action = self._policy_engine.evaluate(pipeline_result)

        if action == PolicyActionType.BLOCK:
            response = JSONResponse(
                status_code=403,
                content={
                    "error": "blocked_by_policy",
                    "message": "Request blocked by SentinelLM security policy.",
                    "request_id": request_id,
                    "taxonomy_matches": pipeline_result.taxonomy_matches,
                    "risk_score": pipeline_result.risk_score,
                },
            )
        elif action == PolicyActionType.THROTTLE:
            await asyncio.sleep(_THROTTLE_DELAY_SECONDS)
            response = await call_next(request)
        elif action == PolicyActionType.WARN:
            response = await call_next(request)
            response.headers["X-SentinelLM-Warning"] = ",".join(pipeline_result.taxonomy_matches) or "low-risk"
        elif action == PolicyActionType.ESCALATE:
            response = await call_next(request)
        else:
            response = await call_next(request)

        response.headers["X-SentinelLM-Request-Id"] = request_id
        response.headers["X-SentinelLM-Verdict"] = pipeline_result.final_verdict.value

        if self._webhook_emitter is not None:
            report = {
                "type": "threat_report",
                "request_id": request_id,
                "verdict": pipeline_result.final_verdict.value,
                "action": action.value,
                "taxonomy_matches": pipeline_result.taxonomy_matches,
                "risk_score": pipeline_result.risk_score,
            }
            asyncio.create_task(self._webhook_emitter.emit(report))

        return response

    @staticmethod
    def _extract_prompt(body: bytes) -> str | None:
        try:
            data = json.loads(body)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None
        if not isinstance(data, dict):
            return None
        messages = data.get("messages")
        if not isinstance(messages, list) or not messages:
            return None
        for msg in reversed(messages):
            if isinstance(msg, dict) and msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    parts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
                    return "\n".join(parts) if parts else None
        return None
