#!/usr/bin/env python3
"""diana-cli — the front door to the Diana cognitive architecture.

A terminal REPL for talking to / working with Diana. Type a message and it
is routed through the cognitive pipeline: task classification, engine
selection (Bayesian / Monte Carlo / Genetic / Fuzzy), execution, and
outcome learning. No LLM is required — the quartet IS the cognition.

Usage:
    python diana_cli.py                 # interactive REPL
    echo "hello" | python diana_cli.py  # one-shot from stdin
    python diana_cli.py --stats         # print cognitive state and exit

REPL commands:
    /help   show this list
    /stats  engine reliability + session stats
    /quit   (or Ctrl-D) leave
"""
import argparse
import json
import math
import sys

from cognitive_architecture.orchestrator import CognitiveOrchestrator

BANNER = r"""
     _____       _                  _
    |  __ \     | |                | |
    | |  | | ___| |__  _ __ ___  __| |
    | |  | |/ _ \ '_ \| '__/ _ \/ _` |
    | |__| |  __/ |_) | | |  __/ (_| |
    |_____/ \___|_.__/|_|  \___|\__,_|
    cognitive architecture :: quartet edition
    type /help for commands, /quit to leave
"""

HELP = """Commands:
  /help    this list
  /stats   engine reliability + session stats
  /quit    leave (Ctrl-D also works)
Anything else is sent to Diana as a task through the cognitive pipeline.
"""


def _json_safe(obj):
    """RFC 8259: NaN/Inf are not valid JSON tokens (kit's second sweep
    2026-12-31, finding 2). Sanitize before they reach the stranger."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def _format_result(result: dict) -> str:
    """Human-readable rendering of a process_task result."""
    if result.get("success") is False and result.get("error"):
        return f"[blocked] {result.get('message', result['error'])}"

    body = result.get("result", result.get("message", ""))
    if not isinstance(body, str):
        body = json.dumps(_json_safe(body), indent=2, default=str)
    lines = [body or "(empty response)"]

    orch = result.get("orchestration") or {}
    meta = []
    if orch.get("engine_selected"):
        meta.append(f"engine: {orch['engine_selected']}")
    if "selection_confidence" in orch:
        meta.append(f"confidence: {orch['selection_confidence']:.2f}")
    if "quality_estimate" in orch:
        meta.append(f"quality: {orch['quality_estimate']:.2f}")
    if meta:
        lines.append(f"  ~ {' | '.join(meta)}")
    return "\n".join(lines)


def _print_stats(orchestrator: CognitiveOrchestrator) -> None:
    state = orchestrator.get_cognitive_state()
    orch = state.get("orchestration", {})
    print(f"session {orch.get('session_id', '?')} | "
          f"tasks processed: {orch.get('tasks_processed', 0)} | "
          f"outcomes stored: {orch.get('task_outcomes_count', 0)}")
    reliability = orch.get("engine_reliability", {})
    for engine, score in reliability.items():
        print(f"  {engine:<12} reliability: {score:.2f}" if isinstance(score, float)
              else f"  {engine:<12} reliability: {score}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Talk to / work with Diana.")
    parser.add_argument("--stats", action="store_true",
                        help="print cognitive state and exit")
    args = parser.parse_args()

    orchestrator = CognitiveOrchestrator()

    if args.stats:
        _print_stats(orchestrator)
        return 0

    one_shot = not sys.stdin.isatty()
    if not one_shot:
        print(BANNER)

    while True:
        try:
            if one_shot:
                line = sys.stdin.readline()
                if not line:
                    return 0
                text = line.strip()
            else:
                try:
                    text = input("diana> ").strip()
                except EOFError:
                    print()
                    return 0
        except KeyboardInterrupt:
            print()
            continue

        if not text:
            continue
        if text in ("/quit", "/exit"):
            return 0
        if text == "/help":
            print(HELP)
            continue
        if text == "/stats":
            _print_stats(orchestrator)
            continue

        # Task-type sniffing (kit's stranger deep-dive 2026-12-31): the CLI
        # used to hardcode task_type="response" for everything, which the
        # untrained router could only answer with a canned pi estimation.
        # Cheap keyword map: when it matches, the route is honest; when it
        # doesn't, the orchestrator now refuses honestly (no_engine_path)
        # instead of demoing.
        lowered = text.lower()
        if any(w in lowered for w in ("estimate", "simulation", "simulate")):
            sniffed_type = "estimation"
        elif any(w in lowered for w in ("predict", "forecast", "distribution")):
            sniffed_type = "prediction"
        elif any(w in lowered for w in ("decide", "risk", "value at risk", "var")):
            sniffed_type = "decision"
        else:
            sniffed_type = "classification"
        result = orchestrator.process_task(text, {}, task_type=sniffed_type)
        print(_format_result(result))
        if one_shot and not sys.stdin.readline():
            return 0


if __name__ == "__main__":
    sys.exit(main())
