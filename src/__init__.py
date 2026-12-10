"""Unified 4-Branch Fake News Detection package."""

from src.models import (
    ContentExpertXLMR,
    EvidenceRAGExpertDeBERTa,
    MultimodalExpertCLIP,
    NativeGATConv,
    PropagationExpertBiGAT,
    Unified4BranchFakeNewsNet,
    compute_multitask_loss,
)

__all__ = [
    "ContentExpertXLMR",
    "EvidenceRAGExpertDeBERTa",
    "MultimodalExpertCLIP",
    "NativeGATConv",
    "PropagationExpertBiGAT",
    "Unified4BranchFakeNewsNet",
    "compute_multitask_loss",
]
