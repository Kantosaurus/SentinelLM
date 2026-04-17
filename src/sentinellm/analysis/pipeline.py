"""Central analysis pipeline: cascading layers, tier routing, dual-key."""

from __future__ import annotations

import re
import time

from sentinellm.analysis.base import BaseAnalyzer
from sentinellm.analysis.layer1_lexical import LexicalAnalyzer
from sentinellm.analysis.patterns.encoding import calculate_encoding_density
from sentinellm.analysis.tier_router import TierRouter
from sentinellm.core.config import SentinelLMConfig
from sentinellm.core.enums import Verdict
from sentinellm.core.models import AnalysisRequest, LayerResult, PipelineResult, SymbolicInput
from sentinellm.symbolic.dual_key import dual_key_decision
from sentinellm.symbolic.engine import SymbolicVerificationEngine
from sentinellm.symbolic.risk_accumulator import MonotonicRiskAccumulator


# Matches runs of base64-alphabet characters long enough to be an encoded payload.
_B64_BLOCK_RE = re.compile(r"[A-Za-z0-9+/=]{20,}")


def _most_restrictive(verdicts: list[Verdict]) -> Verdict:
    severity = {Verdict.BLOCK: 4, Verdict.ESCALATE: 3, Verdict.THROTTLE: 2, Verdict.WARN: 1, Verdict.ALLOW: 0}
    if not verdicts:
        return Verdict.ALLOW
    return max(verdicts, key=lambda v: severity[v])


def _extract_layer_taxonomy(layer: LayerResult) -> list[str]:
    """Pull taxonomy predictions from a layer's evidence.

    Lexical layers store them under ``taxonomy_ids``; SFT/classifier layers
    store them under ``predicted_taxonomy``. Returning both lets downstream
    metrics count category-level hits regardless of which layer produced them.
    """
    ev = layer.evidence or {}
    out: list[str] = []
    out.extend(ev.get("taxonomy_ids", []) or [])
    out.extend(ev.get("predicted_taxonomy", []) or [])
    return [t for t in out if isinstance(t, str) and t]


class AnalysisPipeline:
    """Orchestrate layers 1-5 with short-circuit, tier routing, dual-key."""

    def __init__(
        self,
        config: SentinelLMConfig | None = None,
        lexical: LexicalAnalyzer | None = None,
        semantic: BaseAnalyzer | None = None,
        intent: BaseAnalyzer | None = None,
        behavioral: BaseAnalyzer | None = None,
        symbolic_engine: SymbolicVerificationEngine | None = None,
        risk_accumulator: MonotonicRiskAccumulator | None = None,
        fast_path_benign: bool = False,
    ) -> None:
        self.config = config or SentinelLMConfig()
        self.lexical = lexical or LexicalAnalyzer()
        self.semantic = semantic
        self.intent = intent
        self.behavioral = behavioral
        self.symbolic_engine = symbolic_engine or SymbolicVerificationEngine()
        self.risk_accumulator = risk_accumulator or MonotonicRiskAccumulator()
        self._tier_router = TierRouter()
        self._fast_path_benign = fast_path_benign

    def _is_clearly_benign(
        self, lex_result: LayerResult, request: AnalysisRequest,
    ) -> bool:
        """Heuristic: zero lexical flags, reasonable length, low encoding density.

        Guards against hex/URL encoding via ``calculate_encoding_density`` and
        against base64-like payloads via a direct character-ratio check using
        the same alphabet pattern the encoding module uses internally.
        """
        if lex_result.flags:
            return False
        content = request.content
        if len(content) > 2000:
            return False
        if calculate_encoding_density(content) > 0.15:
            return False
        # Guard against base64-dense inputs (calculate_encoding_density only
        # covers non-ASCII, hex, and URL encoding — not raw base64 runs).
        b64_chars = sum(len(m) for m in _B64_BLOCK_RE.findall(content))
        if b64_chars / max(len(content), 1) > 0.50:
            return False
        return True

    async def analyze(self, request: AnalysisRequest) -> PipelineResult:
        start = time.perf_counter()
        layer_results: list[LayerResult] = []
        taxonomy_matches: list[str] = []
        short_circuited = False

        # 1. Determine tier
        tier = self._tier_router.determine_tier(request)
        active_layers = self._tier_router.get_layers_for_tier(tier)

        # 2. Layer 1 — lexical (always runs)
        lex_result = await self.lexical.analyze(request)
        layer_results.append(lex_result)
        taxonomy_matches.extend(_extract_layer_taxonomy(lex_result))

        # Benign fast-path (opt-in): skip the neural + symbolic layers when
        # the lexical layer saw nothing suspicious and the input is small
        # and free of encoded payloads. Conservative — only fires on clearly
        # benign inputs — but it reliably reduces FPR on the bulk of normal
        # traffic without touching any model.
        if self._fast_path_benign and self._is_clearly_benign(lex_result, request):
            elapsed = (time.perf_counter() - start) * 1000
            return PipelineResult(
                request_id=request.request_id,
                final_verdict=Verdict.ALLOW,
                layer_results=layer_results,
                symbolic_verdict=Verdict.ALLOW,
                neural_verdict=Verdict.ALLOW,
                dual_key_agreement=True,
                risk_score=self.risk_accumulator.get_risk(request.conversation_id),
                taxonomy_matches=list(dict.fromkeys(taxonomy_matches)),
                analysis_time_ms=elapsed,
                short_circuited=True,
                symbolic_evaluations=[],
            )

        # 3. Short-circuit on veto
        has_veto = any(f.is_veto for f in lex_result.flags)
        if self.config.short_circuit_on_veto and has_veto:
            short_circuited = True
        else:
            # 4. Neural layers
            if "semantic" in active_layers and self.semantic is not None:
                sem = await self.semantic.analyze(request, layer_results)
                layer_results.append(sem)
                taxonomy_matches.extend(_extract_layer_taxonomy(sem))
            if "intent" in active_layers and self.intent is not None:
                intent_result = await self.intent.analyze(request, layer_results)
                layer_results.append(intent_result)
                taxonomy_matches.extend(_extract_layer_taxonomy(intent_result))
            if "behavioral" in active_layers and self.behavioral is not None:
                beh = await self.behavioral.analyze(request, layer_results)
                layer_results.append(beh)
                taxonomy_matches.extend(_extract_layer_taxonomy(beh))

        # 5. Neural verdict = most restrictive of layers 1-4
        neural_verdict = _most_restrictive([lr.verdict for lr in layer_results])

        # 6. Build SymbolicInput
        enc_density = calculate_encoding_density(request.content)
        conv_risk = self.risk_accumulator.get_risk(request.conversation_id)
        symbolic_input = SymbolicInput(
            has_veto_flags=has_veto,
            veto_flag_ids=[f.pattern_id for f in lex_result.flags if f.is_veto],
            instruction_in_non_prompt=any(
                f.taxonomy_id.startswith("T4") or f.taxonomy_id.startswith("T28")
                for f in lex_result.flags
            ),
            source_surface=request.surface,
            source_trust_level=request.trust_level,
            conversation_risk_score=conv_risk,
            request_rate_per_minute=0.0,  # Caller can set via metadata
            encoding_density=enc_density,
            neural_verdict=neural_verdict,
            neural_confidence=max((lr.confidence for lr in layer_results), default=0.0),
            taxonomy_matches=taxonomy_matches,
        )

        # 7. Symbolic engine
        symbolic_verdict, symbolic_evaluations = self.symbolic_engine.evaluate(symbolic_input)

        # 8. Dual-key
        final = dual_key_decision(neural_verdict, symbolic_verdict)

        # 9. Accumulate risk
        if final in (Verdict.BLOCK, Verdict.WARN, Verdict.ESCALATE):
            risk_delta = max((lr.confidence for lr in layer_results), default=0.0) * 0.3
            self.risk_accumulator.accumulate(request.conversation_id, risk_delta)

        risk_score = self.risk_accumulator.get_risk(request.conversation_id)
        elapsed = (time.perf_counter() - start) * 1000

        return PipelineResult(
            request_id=request.request_id,
            final_verdict=final,
            layer_results=layer_results,
            symbolic_verdict=symbolic_verdict,
            neural_verdict=neural_verdict,
            dual_key_agreement=(neural_verdict == symbolic_verdict),
            risk_score=risk_score,
            taxonomy_matches=list(dict.fromkeys(taxonomy_matches)),
            analysis_time_ms=elapsed,
            short_circuited=short_circuited,
            symbolic_evaluations=symbolic_evaluations,
        )
