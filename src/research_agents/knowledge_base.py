"""Local research corpus and pluggable SearchTool interface."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import List, Protocol, Tuple

TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_\-/+]*")


def _tokens(text: str) -> List[str]:
    return [m.group(0).lower() for m in TOKEN_RE.finditer(text) if len(m.group(0)) > 1]


@dataclass(frozen=True)
class SourceDoc:
    """A reference document searchable by the RetrieverAgent."""

    doc_id: str
    title: str
    source: str
    body: str


class SearchTool(Protocol):
    """Protocol for pluggable web/API/vector search backends."""

    def search(self, query: str, top_k: int = 3) -> List[Tuple[SourceDoc, float]]: ...


DEFAULT_CORPUS: List[SourceDoc] = [
    SourceDoc(
        doc_id="src-rag-01",
        title="Production RAG Architecture Patterns",
        source="Local KB · Architecture Notes",
        body=(
            "Retrieval-Augmented Generation combines external knowledge indexing with LLM synthesis "
            "to reduce hallucinations and enable up-to-date answers without fine-tuning. Hybrid "
            "retrieval merging BM25 lexical search with dense embeddings via Reciprocal Rank Fusion "
            "improves recall across technical terms and paraphrased queries."
        ),
    ),
    SourceDoc(
        doc_id="src-eval-02",
        title="Evaluating LLM and RAG Pipelines",
        source="Local KB · Evaluation Playbook",
        body=(
            "Robust RAG evaluation separates retrieval quality (Hit@K, Recall@K, MRR) from generation "
            "quality (faithfulness, citation accuracy, answer relevance, latency, and cost). "
            "Human-preference scoring and golden Q&A benchmarks catch regressions before release."
        ),
    ),
    SourceDoc(
        doc_id="src-peft-03",
        title="Parameter-Efficient Fine-Tuning with LoRA",
        source="Local KB · Fine-Tuning Brief",
        body=(
            "LoRA freezes pretrained transformer weights and trains low-rank adapter matrices inside "
            "attention layers, cutting trainable parameters by over 90 percent. Teams pair LoRA with "
            "instruction datasets and evaluate checkpoints using BLEU, ROUGE, and side-by-side reviews."
        ),
    ),
    SourceDoc(
        doc_id="src-agent-04",
        title="Reliability in Multi-Agent Workflows",
        source="Local KB · Agentic Engineering",
        body=(
            "Multi-agent orchestration separates planning, retrieval, verification, and synthesis "
            "across specialized roles. Bounded conditional loops allow an analyst agent to request "
            "targeted follow-up retrieval when evidence gaps remain, preventing runaway retries and "
            "improving final report grounding."
        ),
    ),
    SourceDoc(
        doc_id="src-risk-05",
        title="Risks, Latency, and Governance in Enterprise GenAI",
        source="Local KB · Responsible AI Guide",
        body=(
            "Key production risks include prompt injection, data leakage, ungrounded citations, and "
            "high tail latency. Guardrails combine PII redaction, role-based retrieval filtering, "
            "explicit abstention policies, strict output schemas, and structured audit logging."
        ),
    ),
    SourceDoc(
        doc_id="src-edge-06",
        title="Edge AI Optimization and Quantization",
        source="Local KB · Edge Systems Note",
        body=(
            "Deploying deep learning models such as YOLOv5 on constrained devices like Raspberry Pi "
            "benefits from quantization, pruning, and sensor fusion. Keeping inference under 200ms "
            "enables real-time assistive feedback without relying on unstable cloud connectivity."
        ),
    ),
]


class LocalCorpusSearchTool:
    """Zero-dependency cosine overlap search over SourceDoc entries."""

    def __init__(self, corpus: List[SourceDoc] | None = None) -> None:
        self.corpus = corpus if corpus is not None else list(DEFAULT_CORPUS)

    def search(self, query: str, top_k: int = 3) -> List[Tuple[SourceDoc, float]]:
        q_toks = _tokens(query)
        if not q_toks or not self.corpus:
            return []
        q_set = set(q_toks)
        scored: List[Tuple[SourceDoc, float]] = []
        for doc in self.corpus:
            d_toks = _tokens(f"{doc.title} {doc.body}")
            d_set = set(d_toks)
            overlap = len(q_set & d_set)
            if overlap == 0:
                continue
            score = overlap / math.sqrt(len(q_set) * len(d_set))
            scored.append((doc, round(score, 4)))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]
