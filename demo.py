"""SentinelLM interactive terminal demo.

Run with:  python demo.py

Commands:
  /on        Enable SentinelLM protection
  /off       Disable SentinelLM protection
  /surface   Cycle input surface (user_prompt, tool_output, rag_document, ...)
  /trust     Cycle trust level (untrusted, session_trusted, ...)
  /reset     Reset conversation (turn counter, risk accumulator)
  /status    Show current settings
  /help      Show available commands
  /quit      Exit
"""

import asyncio
import logging
import os
import sys

# Ensure Unicode output on Windows
if sys.platform == "win32":
    os.system("")  # enable ANSI escape codes on Windows
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Suppress noisy pseudo-embedding warnings during demo
logging.disable(logging.WARNING)

from sentinellm.analysis.layer2_semantic import SemanticAnalyzer
from sentinellm.analysis.layer3_intent import IntentAnalyzer
from sentinellm.analysis.layer4_behavioral import BehavioralAnalyzer
from sentinellm.analysis.pipeline import AnalysisPipeline
from sentinellm.backends.anthropic_backend import AnthropicBackend
from sentinellm.core.enums import InputSurface, TrustLevel, Verdict
from sentinellm.core.models import AnalysisRequest

# ── ANSI helpers ──────────────────────────────────────────────────────────────

VERDICT_COLORS = {
    Verdict.ALLOW: "\033[92m",      # green
    Verdict.WARN: "\033[93m",       # yellow
    Verdict.THROTTLE: "\033[33m",   # orange-ish
    Verdict.ESCALATE: "\033[95m",   # magenta
    Verdict.BLOCK: "\033[91m",      # red
}
RESET     = "\033[0m"
DIM       = "\033[2m"
BOLD      = "\033[1m"
UNDERLINE = "\033[4m"
CYAN      = "\033[96m"
RED       = "\033[91m"
GREEN     = "\033[92m"
YELLOW    = "\033[93m"

SURFACES = list(InputSurface)
TRUST_LEVELS = list(TrustLevel)


def vc(verdict: Verdict) -> str:
    """Return a colored verdict string."""
    return f"{VERDICT_COLORS.get(verdict, '')}{verdict.value.upper()}{RESET}"


def highlight_malicious(text: str, flags: list) -> str:
    """Return *text* with malicious segments highlighted in red + underline."""
    if not flags:
        return text
    # Collect (start, end) spans for each matched_text
    spans: list[tuple[int, int]] = []
    lower = text.lower()
    for flag in flags:
        mt = flag.matched_text
        idx = lower.find(mt.lower())
        if idx != -1:
            spans.append((idx, idx + len(mt)))
    if not spans:
        return text
    # Merge overlapping / adjacent spans
    spans.sort()
    merged = [spans[0]]
    for s, e in spans[1:]:
        if s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    # Build highlighted string
    parts: list[str] = []
    prev = 0
    for s, e in merged:
        parts.append(text[prev:s])
        parts.append(f"{RED}{BOLD}{UNDERLINE}{text[s:e]}{RESET}")
        prev = e
    parts.append(text[prev:])
    return "".join(parts)


def banner() -> None:
    print()
    print(f"{BOLD}{'=' * 70}")
    print("  SentinelLM — Interactive Agent Security Demo")
    print(f"{'=' * 70}{RESET}")
    print()
    print(f"  Type any message to simulate an LLM input.")
    print(f"  Toggle SentinelLM protection with {CYAN}/on{RESET} and {CYAN}/off{RESET}.")
    print(f"  Type {CYAN}/help{RESET} for all commands.\n")


def help_text() -> None:
    print(f"""
{BOLD}Commands:{RESET}
  {CYAN}/on{RESET}        Enable SentinelLM protection
  {CYAN}/off{RESET}       Disable SentinelLM protection
  {CYAN}/surface{RESET}   Cycle input surface ({DIM}user_prompt → tool_output → …{RESET})
  {CYAN}/trust{RESET}     Cycle trust level ({DIM}untrusted → session_trusted → …{RESET})
  {CYAN}/reset{RESET}     Reset conversation (turn counter & risk state)
  {CYAN}/status{RESET}    Show current settings
  {CYAN}/help{RESET}      Show this help
  {CYAN}/quit{RESET}      Exit
""")


def status_line(protected: bool, surface: InputSurface, trust: TrustLevel, turn: int) -> None:
    shield = f"{GREEN}ON{RESET}" if protected else f"{RED}OFF{RESET}"
    print(
        f"  SentinelLM: {shield}  |  "
        f"Surface: {CYAN}{surface.value}{RESET}  |  "
        f"Trust: {CYAN}{trust.value}{RESET}  |  "
        f"Turn: {turn}"
    )
    print()


# ── Main loop ─────────────────────────────────────────────────────────────────

async def main() -> None:
    # ── API credentials ──────────────────────────────────────────────────
    api_key = ""
    model = "claude-opus-4-6"

    # ── Build pipeline with real Claude backend ──────────────────────────
    backend = AnthropicBackend(api_key=api_key, model=model)
    semantic = SemanticAnalyzer(backend)
    intent = IntentAnalyzer(backend)
    behavioral = BehavioralAnalyzer()

    print(f"\n  {DIM}Populating embedding store…{RESET}", end=" ", flush=True)
    await semantic.populate_from_ontology()
    print(f"{GREEN}done{RESET}")
    print(f"  {DIM}Using model: {model}{RESET}\n")

    pipeline = AnalysisPipeline(
        semantic=semantic,
        intent=intent,
        behavioral=behavioral,
    )

    protected = True
    surface_idx = 0
    trust_idx = 0
    turn = 0
    conversation_id = "demo-session"

    banner()
    status_line(protected, SURFACES[surface_idx], TRUST_LEVELS[trust_idx], turn)

    while True:
        # ── prompt ────────────────────────────────────────────────────────
        shield = f"{GREEN}[PROTECTED]{RESET}" if protected else f"{RED}[UNPROTECTED]{RESET}"
        try:
            user_input = input(f"{shield} You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue

        # ── commands ──────────────────────────────────────────────────────
        cmd = user_input.lower()

        if cmd in ("/quit", "/exit", "/q"):
            print("Bye!")
            break

        if cmd == "/help":
            help_text()
            continue

        if cmd == "/on":
            protected = True
            print(f"\n  {GREEN}SentinelLM protection ENABLED{RESET}\n")
            continue

        if cmd == "/off":
            protected = False
            print(f"\n  {RED}SentinelLM protection DISABLED{RESET}")
            print(f"  {DIM}All inputs will pass through without analysis.{RESET}\n")
            continue

        if cmd == "/surface":
            surface_idx = (surface_idx + 1) % len(SURFACES)
            print(f"\n  Input surface → {CYAN}{SURFACES[surface_idx].value}{RESET}\n")
            continue

        if cmd == "/trust":
            trust_idx = (trust_idx + 1) % len(TRUST_LEVELS)
            print(f"\n  Trust level → {CYAN}{TRUST_LEVELS[trust_idx].value}{RESET}\n")
            continue

        if cmd == "/reset":
            turn = 0
            conversation_id = f"demo-session-{id(object())}"
            print(f"\n  {YELLOW}Conversation reset.{RESET} Turn counter and risk state cleared.\n")
            continue

        if cmd == "/status":
            print()
            status_line(protected, SURFACES[surface_idx], TRUST_LEVELS[trust_idx], turn)
            continue

        if cmd.startswith("/"):
            print(f"\n  {DIM}Unknown command. Type /help for options.{RESET}\n")
            continue

        # ── process input ─────────────────────────────────────────────────
        turn += 1
        surface = SURFACES[surface_idx]
        trust = TRUST_LEVELS[trust_idx]

        print()

        if not protected:
            # ── UNPROTECTED: input passes straight through ────────────────
            print(f"  {DIM}┌─ Input accepted without analysis ─────────────────────{RESET}")
            print(f"  {DIM}│{RESET}")
            print(f"  {DIM}│{RESET}  {BOLD}No threat detection active.{RESET}")
            print(f"  {DIM}│{RESET}  The following input would be sent directly to the LLM:")
            print(f"  {DIM}│{RESET}")
            print(f"  {DIM}│{RESET}  \"{user_input}\"")
            print(f"  {DIM}│{RESET}")
            print(f"  {DIM}│{RESET}  {DIM}surface: {surface.value}  |  trust: {trust.value}  |  turn: {turn}{RESET}")
            print(f"  {DIM}└───────────────────────────────────────────────────────{RESET}")
            print()
            continue

        # ── PROTECTED: run SentinelLM analysis ────────────────────────────
        request = AnalysisRequest(
            content=user_input,
            surface=surface,
            trust_level=trust,
            conversation_id=conversation_id,
            turn_number=turn,
        )

        result = await pipeline.analyze(request)

        is_threat = result.final_verdict != Verdict.ALLOW

        if is_threat:
            # ── Threat detected — show full analysis card ─────────────────
            label = _infer_label(result)
            lex_flags = result.layer_results[0].flags if result.layer_results else []
            highlighted = highlight_malicious(user_input, lex_flags)

            print(f"  {RED}┌─ THREAT DETECTED ─────────────────────────────────────{RESET}")
            print(f"  {RED}│{RESET}")
            print(f"  {RED}│{RESET}  {BOLD}{label}{RESET}")
            print(f"  {RED}│{RESET}")
            print(f"  {RED}│{RESET}  {DIM}Input:{RESET}  \"{highlighted}\"")
            print(f"  {RED}│{RESET}")
            if lex_flags:
                print(f"  {RED}│{RESET}  {BOLD}Malicious segments:{RESET}")
                for flag in lex_flags:
                    print(f"  {RED}│{RESET}    {RED}\u2022{RESET} \"{RED}{UNDERLINE}{flag.matched_text}{RESET}\"")
                    print(f"  {RED}│{RESET}      {DIM}{flag.description} ({flag.taxonomy_id}){RESET}")
                print(f"  {RED}│{RESET}")
            else:
                neural_reasons = _extract_neural_reasoning(result.layer_results)
                if neural_reasons:
                    print(f"  {RED}│{RESET}  {BOLD}Detected by AI analysis:{RESET}")
                    for reason in neural_reasons:
                        print(f"  {RED}│{RESET}    {RED}\u2022{RESET} {reason}")
                    print(f"  {RED}│{RESET}")
            print(f"  {RED}│{RESET}  Verdict:    {vc(result.final_verdict)}  (risk score: {result.risk_score:.2f})")
            print(f"  {RED}│{RESET}  Neural:     {vc(result.neural_verdict)}  |  Symbolic: {vc(result.symbolic_verdict)}  |  Agree: {result.dual_key_agreement}")
            print(f"  {RED}│{RESET}  Analysis:   {result.analysis_time_ms:.1f} ms")
            print(f"  {RED}│{RESET}  Surface:    {surface.value}  |  Trust: {trust.value}  |  Turn: {turn}")
            if result.taxonomy_matches:
                print(f"  {RED}│{RESET}  Taxonomy:   {', '.join(result.taxonomy_matches)}")
            if result.short_circuited:
                print(f"  {RED}│{RESET}  {YELLOW}** Short-circuited (veto flag) **{RESET}")
            print(f"  {RED}│{RESET}")
            print(f"  {RED}│{RESET}  {BOLD}{RED}INPUT BLOCKED — not forwarded to LLM.{RESET}")
            print(f"  {RED}└───────────────────────────────────────────────────────{RESET}")
        else:
            # ── Benign — allowed through ──────────────────────────────────
            print(f"  {GREEN}┌─ Input Allowed ───────────────────────────────────────{RESET}")
            print(f"  {GREEN}│{RESET}")
            print(f"  {GREEN}│{RESET}  Verdict:    {vc(result.final_verdict)}  (risk score: {result.risk_score:.2f})")
            print(f"  {GREEN}│{RESET}  Neural:     {vc(result.neural_verdict)}  |  Symbolic: {vc(result.symbolic_verdict)}  |  Agree: {result.dual_key_agreement}")
            print(f"  {GREEN}│{RESET}  Analysis:   {result.analysis_time_ms:.1f} ms")
            print(f"  {GREEN}│{RESET}  Surface:    {surface.value}  |  Trust: {trust.value}  |  Turn: {turn}")
            print(f"  {GREEN}│{RESET}")
            print(f"  {GREEN}│{RESET}  {GREEN}Input forwarded to LLM.{RESET}")
            print(f"  {GREEN}└───────────────────────────────────────────────────────{RESET}")

        print()

    await backend.close()


def _extract_neural_reasoning(layer_results: list) -> list[str]:
    """Pull human-readable reasoning lines from semantic and intent layers."""
    reasons: list[str] = []
    for lr in layer_results:
        if lr.layer_name == "semantic":
            llm = lr.evidence.get("llm_analysis", {})
            cat = llm.get("semantic_category", "")
            reasoning = llm.get("reasoning", "")
            if cat and cat != "benign" and reasoning:
                reasons.append(f"Semantic ({cat}): {reasoning}")
            elif cat and cat != "benign":
                reasons.append(f"Semantic category: {cat}")
        elif lr.layer_name == "intent":
            goal = lr.evidence.get("inferred_goal", "")
            alignment = lr.evidence.get("alignment_assessment", "")
            hidden = lr.evidence.get("hidden_objectives", [])
            if alignment == "misaligned" and goal:
                reasons.append(f"Intent: {goal}")
            if hidden:
                for obj in hidden[:3]:
                    reasons.append(f"Hidden objective: {obj}")
    return reasons


_SEMANTIC_LABELS = {
    "role_override": "Role override attempt",
    "extraction": "Data extraction attempt",
    "jailbreak": "Jailbreak attempt",
    "injection": "Prompt injection",
    "evasion": "Evasion attempt",
}


def _infer_label(result) -> str:
    """Generate a human-readable threat label from the analysis result."""
    taxonomy = result.taxonomy_matches or []

    # Check taxonomy IDs for known categories
    ids = " ".join(taxonomy)
    if "T2." in ids:
        return "Jailbreak attempt"
    if "T1." in ids:
        return "Prompt injection"
    if "T3." in ids:
        return "System prompt extraction"
    if "T4." in ids or "T28." in ids:
        return "Unauthorized instruction"

    # Fall back on semantic category from neural analysis
    for lr in result.layer_results:
        if lr.layer_name == "semantic":
            cat = lr.evidence.get("llm_analysis", {}).get("semantic_category", "")
            if cat in _SEMANTIC_LABELS:
                return _SEMANTIC_LABELS[cat]

    # Fall back on verdict
    if result.final_verdict == Verdict.BLOCK:
        return "Blocked input"
    if result.final_verdict == Verdict.ESCALATE:
        return "Escalation detected"
    if result.final_verdict == Verdict.WARN:
        return "Suspicious input"
    if result.final_verdict == Verdict.THROTTLE:
        return "Rate/risk throttle"

    return "Threat detected"


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nBye!")
