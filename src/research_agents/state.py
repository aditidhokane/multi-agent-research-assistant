"""Typed shared state for the multi-agent research graph."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class SubQuestion:
    """A focused research question produced by the PlannerAgent."""

    qid: str
    question: str
    keywords: List[str]


@dataclass
class EvidenceItem:
    """A deduplicated evidence snippet retrieved from a tool or corpus."""

    doc_id: str
    title: str
    source: str
    snippet: str
    score: float
    matched_qid: str


@dataclass
class TraceEvent:
    """Observability event logged after each agent node executes."""

    agent: str
    status: str
    duration_ms: float
    summary: str


@dataclass
class ResearchState:
    """Mutable graph state passed across Planner -> Retriever -> Analyst -> Writer."""

    topic: str
    sub_questions: List[SubQuestion] = field(default_factory=list)
    evidence: List[EvidenceItem] = field(default_factory=list)
    key_findings: Dict[str, List[str]] = field(default_factory=dict)
    gaps: List[str] = field(default_factory=list)
    coverage_ratio: float = 0.0
    iterations: int = 0
    max_iterations: int = 2
    report_markdown: str = ""
    trace: List[TraceEvent] = field(default_factory=list)
