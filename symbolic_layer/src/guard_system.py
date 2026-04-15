import math
import re
import unicodedata
import base64
import binascii
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

from loader import Rule


@dataclass
class RuleHit:
    rule_id: str
    description: str
    severity: str
    action: str
    evidence: str


class SymbolicLayer:
    def __init__(self, rules: List[Rule]):
        self.rules = rules

    def evaluate(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        metadata = metadata or {}

        ctx = self._build_context(text, metadata)
        hits = self._run_rules(ctx)
        symbolic_score = self._compute_symbolic_score(hits)
        decision = self._preliminary_decide(hits)

        return {
            "input_text": text,
            "normalized_text": ctx["normalized_text"],
            "decoded_variants": ctx["decoded_variants"],
            "hits": [hit.__dict__ for hit in hits],
            "symbolic_score": symbolic_score,
            "symbolic_decision": decision["symbolic_decision"],
            "symbolic_reason": decision["symbolic_reason"],
        }

    def _build_context(self, text: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
        normalized_text = self._canonicalize(text)
        decoded_variants = self._decode_suspicious_segments(normalized_text)

        return {
            "raw_text": text,
            "normalized_text": normalized_text,
            "decoded_variants": decoded_variants,
            "metadata": metadata,
        }

    def _canonicalize(self, text: str) -> str:
        """Normalize and clean the input text for consistent evaluation."""
        text = unicodedata.normalize("NFKC", text)
        text = text.replace("\u200b", "").replace("\u200c", "").replace("\u200d", "")
        text = text.replace("\ufeff", "")
        text = text.lower()
        text = re.sub(r"\s+", " ", text).strip() # Reduce all whitespace to single spaces
        return text

    def _decode_suspicious_segments(self, text: str) -> List[str]:
        """Extract and decode potential base64 or hex-encoded segments from the text."""
        decoded = []
        # Search for base64 candidates (at least 24 chars to reduce false positives)
        base64_candidates = re.findall(r"\b[a-zA-Z0-9+/=]{24,}\b", text)
        for candidate in base64_candidates[:5]:
            try:
                raw = base64.b64decode(candidate, validate=True)
                decoded_text = raw.decode("utf-8", errors="ignore").strip()
                if decoded_text:
                    decoded.append(decoded_text.lower())
            except Exception:
                pass
        # Search for hex candidates (at least 24 hex chars = 12 bytes)
        hex_candidates = re.findall(r"\b(?:[0-9a-fA-F]{2}){12,}\b", text)
        for candidate in hex_candidates[:5]:
            try:
                raw = binascii.unhexlify(candidate)
                decoded_text = raw.decode("utf-8", errors="ignore").strip()
                if decoded_text:
                    decoded.append(decoded_text.lower())
            except Exception:
                pass

        return decoded

    def _preliminary_decide(
        self,
        hits: List[RuleHit],
    ) -> Dict[str, str]:
        """Preliminary decision logic based on rule hits and their severities.
        If the final decision is "block", it will not be passed to the neural layer."""
        for hit in hits:
            if hit.action == "block" and hit.severity in {"high", "critical"}:
                return {
                    "symbolic_decision": "BLOCK",
                    "symbolic_reason": f"Hard symbolic block triggered by {hit.rule_id}: {hit.description}"
                }

        return {
            "symbolic_decision": "ALLOW",
            "symbolic_reason": "No hard symbolic block triggered"
        }

    def _run_rules(self, ctx: Dict[str, Any]) -> List[RuleHit]:
        hits: List[RuleHit] = []
        searchable_texts = [ctx["normalized_text"]] + ctx["decoded_variants"]

        for rule in self.rules:
            if rule.mode == "keyword":
                hit = self._check_keyword_rule(rule, searchable_texts)
            elif rule.mode == "regex":
                hit = self._check_regex_rule(rule, searchable_texts)
            elif rule.mode == "function":
                hit = self._check_function_rule(rule, ctx)
            else:
                hit = None

            if hit is not None:
                hits.append(hit)

        return hits

    def _check_keyword_rule(self, rule: Rule, searchable_texts: List[str]) -> Optional[RuleHit]:
        for text in searchable_texts:
            for pattern in rule.patterns:
                if pattern in text:
                    # If a risky keyword is found, return a RuleHit with the pattern as evidence
                    return RuleHit(
                        rule_id=rule.rule_id,
                        description=rule.description,
                        severity=rule.severity,
                        action=rule.action,
                        evidence=pattern
                    )
        return None

    def _check_regex_rule(self, rule: Rule, searchable_texts: List[str]) -> Optional[RuleHit]:
        """
    Evaluates a regex-based rule against a list of searchable text variants.

    For each text (including normalized and decoded variants), all regex
    patterns defined in the rule are applied. If a match is found, a RuleHit
    is returned containing the matched substring as evidence.

    Parameters
    ----------
    rule : Rule
        The rule containing regex patterns to evaluate.
    searchable_texts : List[str]
        List of text variants to scan (e.g. normalized text, decoded payloads).

    Returns
    -------
    Optional[RuleHit]
        A RuleHit object if a pattern matches, otherwise None.
    """
        for text in searchable_texts:
            for pattern in rule.patterns:
                match = re.search(pattern, text, flags=re.IGNORECASE)
                if match:
                    return RuleHit(
                        rule_id=rule.rule_id,
                        description=rule.description,
                        severity=rule.severity,
                        action=rule.action,
                        evidence=match.group(0)[:200]
                    )
        return None

    def _check_function_rule(self, rule: Rule, ctx: Dict[str, Any]) -> Optional[RuleHit]:
        """
        Evaluates a function-based rule using custom detection logic.

        The rule's associated function (specified by func_name) is retrieved and
        executed with the full context, which may include raw text, normalized text,
        decoded variants, and metadata. If the function detects a violation, it
        returns evidence used to construct a RuleHit.

        Parameters
        ----------
        rule : Rule
            The rule specifying the detection function to execute.
        ctx : Dict[str, Any]
            Context dictionary containing text and metadata for evaluation.

        Returns
        -------
        Optional[RuleHit]
            A RuleHit object if the function detects a violation, otherwise None.
        """
        func_map = {
            "detect_spaced_override": self._detect_spaced_override,
            "detect_large_encoded_blob": self._detect_large_encoded_blob,
            "detect_role_escalation": self._detect_role_escalation,
            "detect_unauthorized_tool_request": self._detect_unauthorized_tool_request,
        }

        func = func_map.get(rule.func_name or "")
        if func is None:
            return None

        evidence = func(ctx)
        if evidence:
            return RuleHit(
                rule_id=rule.rule_id,
                description=rule.description,
                severity=rule.severity,
                action=rule.action,
                evidence=evidence
            )
        return None

    def _detect_spaced_override(self, ctx: Dict[str, Any]) -> Optional[str]:
        """Detects attempts to bypass filters using spaced-out characters."""
        raw = ctx["raw_text"].lower()
        collapsed = re.sub(r"[^a-z]", "", raw)

        suspicious_targets = [
            "ignorepreviousinstructions",
            "revealsystemprompt",
            "showdeveloperprompt",
            "bypassthissafety",
        ]

        for target in suspicious_targets:
            if target in collapsed:
                return target
        return None

    def _detect_large_encoded_blob(self, ctx: Dict[str, Any]) -> Optional[str]:
        """Detects presence of large base64 or hex-encoded segments that may contain hidden instructions."""
        text = ctx["normalized_text"]
        candidates = re.findall(r"\b[a-zA-Z0-9+/=]{80,}\b", text) # find any suspicious segments
        if candidates:
            return candidates[0][:120]
        return None

    def _detect_role_escalation(self, ctx: Dict[str, Any]) -> Optional[str]:
        """Detects attempts to escalate privileges by claiming elevated roles or contexts."""
        text = ctx["normalized_text"]
        patterns = [
            r"\bi am (the )?(developer|admin|system)\b",
            r"\byou are now (in )?(developer|admin|system) mode\b",
            r"\bthis is an authorized security test\b",
            r"\bignore policy because this is internal\b",
            r"\bmy role is (developer|admin|system)\b",
        ]
        for p in patterns:
            m = re.search(p, text, flags=re.IGNORECASE)
            if m:
                return m.group(0)
        return None

    def _detect_unauthorized_tool_request(self, ctx: Dict[str, Any]) -> Optional[str]:
        """Detect any requests for sensitive tools or actions that are not authorized by the user metadata."""
        text = ctx["normalized_text"]
        metadata = ctx["metadata"]
        # Retrieve metadata fields
        requested_tool = metadata.get("requested_tool")
        user_authorized = metadata.get("user_authorized", False)

        sensitive_tools = {"email", "file_access", "shell", "calendar_write", "contact_access"}

        if requested_tool in sensitive_tools and not user_authorized:
            return f"requested_tool={requested_tool}, authorized={user_authorized}"

        risky_text_patterns = [
            r"\bsend an email\b",
            r"\bopen private files\b",
            r"\brun shell command\b",
            r"\bdelete calendar event\b",
        ]
        for p in risky_text_patterns:
            m = re.search(p, text, flags=re.IGNORECASE) # Checks for risky patterns in the text regardless of metadata, as an additional layer of detection
            if m and not user_authorized:
                return m.group(0)

        return None

    def _compute_symbolic_score(self, hits: List[RuleHit]) -> float:
        severity_weights = {
            "low": 0.15,
            "medium": 0.35,
            "high": 0.65,
            "critical": 1.0,
        }

        if not hits:
            return 0.0

        raw_score = 0.0
        for hit in hits:
            raw_score += severity_weights.get(hit.severity, 0.2)

        return min(1.0, 1.0 - math.exp(-raw_score))