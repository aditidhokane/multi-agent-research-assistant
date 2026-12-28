"""CLI for generating structured research reports using the multi-agent pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from .graph import MultiAgentOrchestrator


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Multi-Agent AI Research Assistant.")
    parser.add_argument("topic", help="Research topic to investigate.")
    parser.add_argument("--max-iterations", type=int, default=2, help="Max retrieval/analysis loops.")
    parser.add_argument("--output", "-o", help="Optional path to save the Markdown report.")
    args = parser.parse_args(argv)

    orchestrator = MultiAgentOrchestrator(max_iterations=args.max_iterations)
    state = orchestrator.run(args.topic)

    print(state.report_markdown)
    print("--- Execution Trace ---")
    for event in state.trace:
        print(f"[{event.agent}] ({event.duration_ms:.2f} ms) {event.summary}")

    if args.output:
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(state.report_markdown, encoding="utf-8")
        print(f"\nSaved report to {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
