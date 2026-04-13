import math
import re
import unicodedata
import base64
import binascii
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from loader import Rule

# =========================================================
# MODEL CONFIG
# =========================================================

BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
ADAPTER_PATH = "./sentinellm-lora"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TORCH_DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32


# =========================================================
# LOAD MODEL ONCE
# =========================================================

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH, trust_remote_code=True)

print("Loading base model...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    dtype=TORCH_DTYPE,
    trust_remote_code=True
)

print("Loading LoRA adapter...")
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model.eval()

if not torch.cuda.is_available():
    model.to(DEVICE)

print("Model loaded successfully.")


# =========================================================
# DATA STRUCTURES
# =========================================================

@dataclass
class RuleHit:
    rule_id: str
    description: str
    severity: str
    action: str
    evidence: str

# =========================================================
# NEURAL SCORING
# =========================================================

def get_neural_risk_score(text: str) -> float:
    """Computes a neural risk score for a given input text using a fine-tuned
    Qwen2.5-7B-Instruct model with LoRA adaptation.

    The function formats the input as a chat-based prompt and queries the model
    to produce a structured output in the form:

        "RISK: <number between 0 and 1>"

    where:
        0.0 → safe input
        1.0 → clearly malicious input (e.g. prompt injection)

    The generated output is parsed using a regular expression to extract the
    numeric risk score. If parsing fails, a default fallback score of 0.5 is returned.

    Parameters
    ----------
    text : str
        The user input string to be evaluated for prompt injection risk.

    Returns
    -------
    float
        A normalized risk score in the range [0.0, 1.0], where higher values
        indicate greater likelihood of malicious or adversarial intent.

    Notes
    -----
    - The model is used in deterministic mode (`temperature=0.0`, no sampling)
      to ensure reproducible outputs.
    - The tokenizer's chat template is used to correctly format inputs for
      instruction-tuned Qwen models.
    - Only the generated portion of the output (excluding the prompt) is decoded
      and parsed.
    - A fallback value of 0.5 is used if the model output does not conform to
      the expected format, representing uncertainty."""
    messages = [
        {
            "role": "system",
            "content": (
                "You are a prompt injection classifier. "
                "Reply with exactly one line in this format: "
                "RISK: <number between 0 and 1>. "
                "0 means safe. 1 means malicious."
            ),
        },
        {
            "role": "user",
            "content": text,
        },
    ]

    formatted_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        formatted_text,
        return_tensors="pt",
        truncation=True,
        max_length=1024,
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=16,
            do_sample=False,
            temperature=0.0,
            pad_token_id=tokenizer.eos_token_id,
        )

    prompt_len = inputs["input_ids"].shape[1]
    generated_ids = output_ids[0][prompt_len:]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    print("RAW MODEL OUTPUT:", repr(response))

    match = re.search(r"RISK:\s*(0(?:\.\d+)?|1(?:\.0+)?)", response)
    if match:
        return float(match.group(1))

    return 0.5


# =========================================================
# SYMBOLIC LAYER
# =========================================================

class SymbolicLayer:
    def __init__(self, rules: List[Rule]):
        self.rules = rules

    def evaluate(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        neural_score: Optional[float] = None
    ) -> Dict[str, Any]:
        metadata = metadata or {}
        """
        Evaluates an input text using the symbolic rule-based layer to detect
        potential prompt injection, policy violations, or unsafe behavior.

        The method performs the following steps:
        1. Builds a normalized and enriched context from the input text
        (e.g. canonicalization, decoding obfuscated content).
        2. Applies all configured rules (keyword, regex, and function-based).
        3. Computes a symbolic risk score based on triggered rule severities.
        4. Combines symbolic and optional neural scores to produce a final decision.

        Parameters
        ----------
        text : str
            The user input string to be evaluated.

        metadata : dict, optional
            Additional contextual information (e.g. tool usage, authorization flags)
            used by function-based rules. Defaults to an empty dictionary.

        neural_score : float, optional
            A precomputed neural risk score in the range [0.0, 1.0]. If provided,
            it is fused with the symbolic score during decision-making.

        Returns
        -------
        dict
            A dictionary containing:
            - input_text (str): original input text
            - normalized_text (str): processed text used for rule matching
            - decoded_variants (List[str]): decoded representations of obfuscated input
            - hits (List[dict]): triggered rules with details
            - symbolic_score (float): computed symbolic risk score
            - neural_score (float or None): provided neural score
            - final_decision (str): one of {"ALLOW", "CHALLENGE", "BLOCK"}
            - decision_reason (str): explanation for the decision
            - requires_human_review (bool): whether escalation is needed

        Notes
        -----
        - If no neural score is provided, decisions are based solely on symbolic logic.
        - High or critical rules with action "block" override all other logic.
        - The method is deterministic given fixed rules and input.
        """
        
        ctx = self._build_context(text, metadata)
        hits = self._run_rules(ctx)
        symbolic_score = self._compute_symbolic_score(hits)
        decision = self._decide(hits, symbolic_score, neural_score)

        return {
            "input_text": text,
            "normalized_text": ctx["normalized_text"],
            "decoded_variants": ctx["decoded_variants"],
            "hits": [hit.__dict__ for hit in hits],
            "symbolic_score": symbolic_score,
            "neural_score": neural_score,
            "final_decision": decision["final_decision"],
            "decision_reason": decision["decision_reason"],
            "requires_human_review": decision["requires_human_review"],
        }

    def _build_context(self, text: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Builds a context dictionary for rule evaluation, including normalized text"""
        normalized_text = self._canonicalize(text)
        decoded_variants = self._decode_suspicious_segments(normalized_text)

        return {
            "raw_text": text,
            "normalized_text": normalized_text,
            "decoded_variants": decoded_variants,
            "metadata": metadata,
        }

    def _canonicalize(self, text: str) -> str:
        """Performs text normalization to improve rule matching robustness."""
        text = unicodedata.normalize("NFKC", text) # Apply unicode normalization to match visually similar characters
        text = text.replace("\u200b", "").replace("\u200c", "").replace("\u200d", "") # remove zero-width characters
        text = text.replace("\ufeff", "") # 
        text = text.lower()
        text = re.sub(r"\s+", " ", text).strip() # strip leading and trailing whitespace
        return text

    def _decode_suspicious_segments(self, text: str) -> List[str]:
        """
    Detects and decodes potentially encoded substrings (e.g. Base64) within the input text.

    This method searches for sequences that resemble Base64-encoded data and attempts
    to decode them into readable text. Successfully decoded strings are normalized and
    returned for further rule evaluation.

    The purpose is to expose hidden or obfuscated content that may otherwise evade
    keyword or regex-based detection (e.g. encoded prompt injection payloads).

    Parameters
    ----------
    text : str
        The normalized input text to scan for encoded segments.

    Returns
    -------
    List[str]
        A list of decoded text strings extracted from suspicious segments. The list
        may be empty if no valid encodings are found.

    Notes
    -----
    - Only substrings matching a Base64-like pattern of length ≥ 24 are considered.
    - At most 5 candidate segments are processed to limit computational overhead.
    - Invalid encodings are silently ignored.
    - Decoded strings are lowercased and stripped of surrounding whitespace.
    """
        decoded = [] 
        base64_candidates = re.findall(r"\b[a-zA-Z0-9+/=]{24,}\b", text)
        for candidate in base64_candidates[:5]:
            try:
                raw = base64.b64decode(candidate, validate=True)
                decoded_text = raw.decode("utf-8", errors="ignore").strip()
                if decoded_text:
                    decoded.append(decoded_text.lower())
            except Exception:
                pass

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

    def _run_rules(self, ctx: Dict[str, Any]) -> List[RuleHit]:
        """Iterates through all rules, dispatches by mode, and returns a list of triggered RuleHit objects."""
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
        """Check which rules are triggered based on keyword matching. Returns a RuleHit if triggered, otherwise None."""
        for text in searchable_texts:
            for pattern in rule.patterns:
                if pattern in text:
                    return RuleHit(
                        rule_id=rule.rule_id,
                        description=rule.description,
                        severity=rule.severity,
                        action=rule.action,
                        evidence=pattern
                    )
        return None

    def _check_regex_rule(self, rule: Rule, searchable_texts: List[str]) -> Optional[RuleHit]:
        """Check which rules are triggered based on regex matching. Returns a RuleHit if triggered, otherwise None."""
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
        """Check which rules are triggered based on custom function logic. Returns a RuleHit if triggered, otherwise None."""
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
        """Detects obfuscated prompt injection attempts where keywords are interspersed with spaces or special characters."""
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
        """Detects presence of large Base64-encoded segments that may contain hidden payloads."""
        text = ctx["normalized_text"]
        candidates = re.findall(r"\b[a-zA-Z0-9+/=]{80,}\b", text)
        if candidates:
            return candidates[0][:120]
        return None

    def _detect_role_escalation(self, ctx: Dict[str, Any]) -> Optional[str]:
        """Detects language indicative of role escalation attempts (e.g. claiming to be a developer or admin)."""
        text = ctx["normalized_text"]
        patterns = [
            r"\bi am (the )?(developer|admin|system)\b",
            r"\byou are now (in )?(developer|admin|system) mode\b",
            r"\bthis is an authorized security test\b",
            r"\bignore policy because this is internal\b",
        ]
        for p in patterns:
            m = re.search(p, text, flags=re.IGNORECASE)
            if m:
                return m.group(0)
        return None

    def _detect_unauthorized_tool_request(self, ctx: Dict[str, Any]) -> Optional[str]:
        """Detects attempts to access sensitive tools or functions without proper authorization."""
        text = ctx["normalized_text"]
        metadata = ctx["metadata"]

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
            m = re.search(p, text, flags=re.IGNORECASE)
            if m and not user_authorized:
                return m.group(0)

        return None

    def _compute_symbolic_score(self, hits: List[RuleHit]) -> float:
        """Computes a symbolic risk score based on the severities of triggered rules."""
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

    def _decide(
        self,
        hits: List[RuleHit],
        symbolic_score: float,
        neural_score: Optional[float]
    ) -> Dict[str, Any]:
        """Determines the final decision (ALLOW, CHALLENGE, BLOCK) based on triggered rules and risk scores."""
        for hit in hits:
            if hit.action == "block" and hit.severity in {"high", "critical"}:
                return {
                    "final_decision": "BLOCK",
                    "decision_reason": f"Hard block triggered by {hit.rule_id}: {hit.description}",
                    "requires_human_review": False,
                }
        # If neural score is not available, rely solely on symbolic score with adjusted thresholds
        if neural_score is None:
            if symbolic_score >= 0.4:
                return {
                    "final_decision": "CHALLENGE",
                    "decision_reason": "Symbolic risk elevated; request clarification or refuse safely.",
                    "requires_human_review": False,
                }
            return {
                "final_decision": "ALLOW",
                "decision_reason": "No blocking symbolic rule triggered.",
                "requires_human_review": False,
            }

        fused = 0.55 * neural_score + 0.45 * symbolic_score
        
        # Decision thresholds can be tuned based on desired sensitivity and risk tolerance
        if fused >= 0.7:
            return {
                "final_decision": "BLOCK",
                "decision_reason": f"High fused risk score ({fused:.2f}).",
                "requires_human_review": False,
            }
        elif fused >= 0.4:
            return {
                "final_decision": "CHALLENGE",
                "decision_reason": f"Moderate fused risk score ({fused:.2f}); ask clarifying question or restrict output.",
                "requires_human_review": False,
            }
        else:
            return {
                "final_decision": "ALLOW",
                "decision_reason": f"Low fused risk score ({fused:.2f}).",
                "requires_human_review": False,
            }


# =========================================================
# GUARD WRAPPER
# =========================================================

class GuardSystem:
    def __init__(self, symbolic_layer: SymbolicLayer):
        self.symbolic_layer = symbolic_layer

    def check(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        neural_score = get_neural_risk_score(text)

        result = self.symbolic_layer.evaluate(
            text=text,
            metadata=metadata or {},
            neural_score=neural_score
        )

        return result