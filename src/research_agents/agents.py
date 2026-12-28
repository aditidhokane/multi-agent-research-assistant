"""Specialized Planner, Retriever, Analyst, and Writer agents."""

from __future__ import annotations

from collections import defaultdict
import re
from typing import List, Set

from .knowledge_base import SearchTool
from .state import EvidenceItem, ResearchState, SubQuestion

_SENT_RE = re.compile(r"(?<=[.!?])\s+")


class PlannerAgent:
    """Decomposes a research topic into structured, angle-diverse sub-questions."""

    name = "PlannerAgent"

    def run(self, state: ResearchState) -> str:
        topic = state.topic.strip()
        base_terms = [w.lower() for w in re.findall(r"[a-zA-Z0-9]+", topic) if len(w) > 2]
        state.sub_questions = [
            SubQuestion(
                qid="Q1",
                question=f"What are the core architecture patterns for {topic}?",
                keywords=base_terms + ["architecture", "hybrid", "orchestration", "pipeline"],
            ),
            SubQuestion(
                qid="Q2",
                question=f"How should teams evaluate quality, accuracy, and performance for {topic}?",
                keywords=base_terms + ["evaluation", "metrics", "mrr", "bleu", "rouge", "latency"],
            ),
            SubQuestion(
                qid="Q3",
                question=f"What are the primary risks, limitations, and guardrails for {topic}?",
                keywords=base_terms + ["risks", "guardrails", "prompt", "injection", "pii", "abstention"],
            ),
        ]
        return f"Decomposed topic into {len(state.sub_questions)} sub-questions."


class RetrieverAgent:
    """Executes targeted queries against a SearchTool and deduplicates evidence."""

    name = "RetrieverAgent"

    def __init__(self, search_tool: SearchTool, top_k_per_question: int = 2) -> None:
        self.search_tool = search_tool
        self.top_k_per_question = top_k_per_question

    def run(self, state: ResearchState) -> str:
        seen: Set[tuple[str, str]] = {(e.doc_id, e.matched_qid) for e in state.evidence}
        targets = (
            [sq for sq in state.sub_questions if sq.qid in set(state.gaps)]
            if state.gaps
            else state.sub_questions
        )
        added = 0
        for sq in targets:
            query = f"{sq.question} {' '.join(sq.keywords)}"
            for doc, score in self.search_tool.search(query, top_k=self.top_k_per_question):
                key = (doc.doc_id, sq.qid)
                if key in seen:
                    continue
                seen.add(key)
                state.evidence.append(
                    EvidenceItem(
                        doc_id=doc.doc_id,
                        title=doc.title,
                        source=doc.source,
                        snippet=doc.body,
                        score=score,
                        matched_qid=sq.qid,
                    )
                )
                added += 1
        return f"Retrieved {added} new evidence item(s) across {len(targets)} sub-question(s)."


class AnalystAgent:
    """Synthesizes key findings per sub-question and detects uncovered evidence gaps."""

    name = "AnalystAgent"

    def run(self, state: ResearchState) -> str:
        grouped = defaultdict(list)
        for item in state.evidence:
            grouped[item.matched_qid].append(item)

        findings = {}
        gaps: List[str] = []
        for sq in state.sub_questions:
            items = sorted(grouped.get(sq.qid, []), key=lambda x: x.score, reverse=True)
            if not items:
                gaps.append(sq.qid)
                findings[sq.qid] = []
                continue

            claims: List[str] = []
            for item in items:
                sentences = [s.strip() for s in _SENT_RE.split(item.snippet) if len(s.strip()) > 20]
                if sentences:
                    claims.append(f"{sentences[0]} [{item.doc_id}]")
            findings[sq.qid] = claims

        state.key_findings = findings
        state.gaps = gaps
        total_q = len(state.sub_questions) or 1
        state.coverage_ratio = round((total_q - len(gaps)) / total_q, 2)
        return (
            f"Coverage {int(state.coverage_ratio * 100)}% "
            f"({total_q - len(gaps)}/{total_q} sub-questions supported)."
        )


class WriterAgent:
    """Formats analyzed findings into a structured, cited Markdown research report."""

    name = "WriterAgent"

    def run(self, state: ResearchState) -> str:
        lines = [
            f"# Research Brief: {state.topic}",
            "",
            f"- **Evidence Coverage:** {int(state.coverage_ratio * 100)}%",
            f"- **Evidence Items Reviewed:** {len(state.evidence)}",
            f"- **Refinement Iterations:** {state.iterations}",
            "",
            "## Key Findings",
            "",
        ]

        for sq in state.sub_questions:
            lines.append(f"### {sq.qid}: {sq.question}")
            claims = state.key_findings.get(sq.qid, [])
            if claims:
                for claim in claims:
                    lines.append(f"- {claim}")
            else:
                lines.append("- *Insufficient evidence retrieved for this sub-question.*")
            lines.append("")

        if state.gaps:
            lines.append("## Remaining Evidence Gaps")
            lines.append("")
            lines.append(
                "Further domain-specific retrieval is recommended for: "
                + ", ".join(state.gaps)
                + "."
            )
            lines.append("")

        unique_refs = {}
        for item in state.evidence:
            unique_refs[item.doc_id] = item

        lines.append("## References")
        lines.append("")
        for doc_id, item in sorted(unique_refs.items()):
            lines.append(f"- **[{doc_id}]** {item.title} — *{item.source}* (score: {item.score})")

        state.report_markdown = "\n".join(lines).strip() + "\n"
        return f"Drafted Markdown report ({len(lines)} lines, {len(unique_refs)} reference(s))."
