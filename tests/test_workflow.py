"""Tests for the Multi-Agent AI Research Assistant."""

from __future__ import annotations

import pytest

from research_agents import LocalCorpusSearchTool, MultiAgentOrchestrator, SourceDoc


def test_full_pipeline_produces_cited_report() -> None:
    orchestrator = MultiAgentOrchestrator(max_iterations=2)
    state = orchestrator.run("Production RAG systems with LoRA")

    assert len(state.sub_questions) == 3
    assert state.coverage_ratio == 1.0
    assert state.gaps == []
    assert "# Research Brief: Production RAG systems with LoRA" in state.report_markdown
    assert "## References" in state.report_markdown
    assert state.trace[0].agent == "PlannerAgent"
    assert state.trace[-1].agent == "WriterAgent"


def test_bounded_refinement_loop_when_evidence_is_sparse() -> None:
    tiny_tool = LocalCorpusSearchTool(corpus=[])
    orchestrator = MultiAgentOrchestrator(search_tool=tiny_tool, max_iterations=2)
    state = orchestrator.run("Quantum photonics routing")

    assert state.iterations == 2
    assert state.coverage_ratio == 0.0
    assert len(state.gaps) == 3
    assert "Remaining Evidence Gaps" in state.report_markdown


def test_no_duplicate_evidence_entries() -> None:
    custom_corpus = [
        SourceDoc(
            doc_id="d1",
            title="RAG Evaluation",
            source="Test",
            body="Evaluation metrics like MRR and Hit@K measure retrieval accuracy.",
        )
    ]
    orchestrator = MultiAgentOrchestrator(
        search_tool=LocalCorpusSearchTool(corpus=custom_corpus),
        max_iterations=2,
    )
    state = orchestrator.run("RAG evaluation")
    keys = [(e.doc_id, e.matched_qid) for e in state.evidence]
    assert len(keys) == len(set(keys))


def test_empty_topic_raises() -> None:
    with pytest.raises(ValueError):
        MultiAgentOrchestrator().run("   ")
