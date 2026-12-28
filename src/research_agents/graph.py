"""Bounded stateful multi-agent orchestration graph with conditional gap loop."""

from __future__ import annotations

import time
from typing import Optional

from .agents import AnalystAgent, PlannerAgent, RetrieverAgent, WriterAgent
from .knowledge_base import LocalCorpusSearchTool, SearchTool
from .state import ResearchState, TraceEvent


class MultiAgentOrchestrator:
    """Runs Planner -> (Retriever -> Analyst loop) -> Writer with observability traces."""

    def __init__(
        self,
        search_tool: Optional[SearchTool] = None,
        max_iterations: int = 2,
    ) -> None:
        self.planner = PlannerAgent()
        self.retriever = RetrieverAgent(search_tool or LocalCorpusSearchTool())
        self.analyst = AnalystAgent()
        self.writer = WriterAgent()
        self.max_iterations = max(1, max_iterations)

    def _step(self, agent: object, state: ResearchState) -> None:
        start = time.perf_counter()
        summary = agent.run(state)  # type: ignore[attr-defined]
        elapsed_ms = round((time.perf_counter() - start) * 1000, 3)
        state.trace.append(
            TraceEvent(
                agent=agent.name,  # type: ignore[attr-defined]
                status="ok",
                duration_ms=elapsed_ms,
                summary=summary,
            )
        )

    def run(self, topic: str) -> ResearchState:
        """Execute the full research workflow and return the final ResearchState."""
        if not topic or not topic.strip():
            raise ValueError("Research topic must be non-empty.")

        state = ResearchState(topic=topic.strip(), max_iterations=self.max_iterations)
        self._step(self.planner, state)

        for iteration in range(1, self.max_iterations + 1):
            state.iterations = iteration
            self._step(self.retriever, state)
            self._step(self.analyst, state)
            if not state.gaps:
                break

        self._step(self.writer, state)
        return state
