"""4-Branch Unified Fake News Detection neural architecture."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForSequenceClassification,
    CLIPVisionConfig,
    CLIPVisionModel,
)

from src.config import (
    CLIP_MODEL_NAME,
    HF_CFG_DIR,
    MDEBERTA_MODEL_NAME,
    XLMR_MODEL_NAME,
)


def build_backbone(
    model_cls,
    cfg_cls,
    hf_name: str,
    local_sub: str,
    hf_cfg_dir: Path = HF_CFG_DIR,
    from_config_only: bool = False,
):
    """Instantiate a backbone from local config (when trained weights exist) or Hugging Face."""
    local_dir = Path(hf_cfg_dir) / local_sub
    local_dir.mkdir(parents=True, exist_ok=True)

    if from_config_only:
        if (local_dir / "config.json").exists():
            cfg = cfg_cls.from_pretrained(str(local_dir))
        else:
            cfg = cfg_cls.from_pretrained(hf_name)
            cfg.save_pretrained(str(local_dir))
        if hasattr(cfg, "vision_config") and model_cls is CLIPVisionModel:
            cfg = cfg.vision_config
        return model_cls.from_config(cfg) if hasattr(model_cls, "from_config") else model_cls(cfg)

    model = model_cls.from_pretrained(hf_name)
    model.config.save_pretrained(str(local_dir))
    return model


class NativeGATConv(nn.Module):
    """Pure-PyTorch multi-head Graph Attention layer matching PyG GATConv semantics."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 4,
        concat: bool = True,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.heads = heads
        self.out_channels = out_channels
        self.concat = concat
        self.lin = nn.Linear(in_channels, heads * out_channels, bias=False)
        self.att_src = nn.Parameter(torch.empty(1, heads, out_channels))
        self.att_dst = nn.Parameter(torch.empty(1, heads, out_channels))
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        num_nodes = x.size(0)
        orig_dtype = x.dtype
        h = self.lin(x).view(num_nodes, self.heads, self.out_channels)
        self_loops = torch.arange(num_nodes, device=x.device).unsqueeze(0).repeat(2, 1)
        full_edges = torch.cat([edge_index, self_loops], dim=1)
        src, dst = full_edges[0], full_edges[1]

        h_f = h.float()
        e = (h_f[src] * self.att_src.float()).sum(dim=-1) + (
            h_f[dst] * self.att_dst.float()
        ).sum(dim=-1)
        e = self.leaky_relu(e)
        e = e - e.max(dim=0, keepdim=True)[0]
        exp_e = torch.exp(e)

        denom = torch.zeros(num_nodes, self.heads, device=x.device, dtype=torch.float32)
        denom.index_add_(0, dst, exp_e)
        alpha = self.dropout(exp_e / (denom[dst] + 1e-9))

        msg = h_f[src] * alpha.unsqueeze(-1)
        out = torch.zeros(
            num_nodes, self.heads, self.out_channels, device=x.device, dtype=torch.float32
        )
        out.index_add_(0, dst, msg)
        out = out.to(orig_dtype)
        return out.view(num_nodes, self.heads * self.out_channels) if self.concat else out.mean(dim=1)


def native_global_mean_pool(
    x: torch.Tensor, batch_idx: torch.Tensor, num_graphs: int
) -> torch.Tensor:
    """Compute per-graph mean node embeddings."""
    orig_dtype = x.dtype
    out = torch.zeros(num_graphs, x.size(1), device=x.device, dtype=torch.float32)
    counts = torch.zeros(num_graphs, 1, device=x.device, dtype=torch.float32)
    out.index_add_(0, batch_idx, x.float())
    counts.index_add_(
        0, batch_idx, torch.ones(x.size(0), 1, device=x.device, dtype=torch.float32)
    )
    return (out / counts.clamp(min=1.0)).to(orig_dtype)


class ContentExpertXLMR(nn.Module):
    """Branch 1: Content & linguistic style expert built on XLM-RoBERTa."""

    def __init__(
        self,
        model_name: str = XLMR_MODEL_NAME,
        out_dim: int = 256,
        hf_cfg_dir: Path = HF_CFG_DIR,
        from_config_only: bool = False,
    ):
        super().__init__()
        self.encoder = build_backbone(
            AutoModel,
            AutoConfig,
            model_name,
            "xlmr",
            hf_cfg_dir=hf_cfg_dir,
            from_config_only=from_config_only,
        )
        hidden_size = self.encoder.config.hidden_size
        for param in self.encoder.embeddings.parameters():
            param.requires_grad = False
        for layer in self.encoder.encoder.layer[:8]:
            for param in layer.parameters():
                param.requires_grad = False

        self.proj = nn.Sequential(
            nn.Linear(hidden_size * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.aux_head = nn.Linear(out_dim, 2)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seq_out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        cls_vec = seq_out[:, 0, :]
        mask_f = attention_mask.unsqueeze(-1).float()
        mean_vec = (seq_out * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1e-9)
        feat_256 = self.proj(torch.cat([cls_vec, mean_vec], dim=-1))
        return feat_256, cls_vec, self.aux_head(feat_256)


class MultimodalExpertCLIP(nn.Module):
    """Branch 2: Cross-modal text-image consistency expert built on CLIP Vision + CMCN."""

    def __init__(
        self,
        model_name: str = CLIP_MODEL_NAME,
        out_dim: int = 256,
        hf_cfg_dir: Path = HF_CFG_DIR,
        from_config_only: bool = False,
    ):
        super().__init__()
        self.vision_encoder = build_backbone(
            CLIPVisionModel,
            CLIPVisionConfig,
            model_name,
            "clip",
            hf_cfg_dir=hf_cfg_dir,
            from_config_only=from_config_only,
        )
        vis_dim = self.vision_encoder.config.hidden_size
        for param in self.vision_encoder.parameters():
            param.requires_grad = False
        vis_core = getattr(self.vision_encoder, "vision_model", self.vision_encoder)
        for layer in vis_core.encoder.layers[-2:]:
            for param in layer.parameters():
                param.requires_grad = True

        self.img_proj = nn.Sequential(nn.Linear(vis_dim, out_dim), nn.LayerNorm(out_dim), nn.GELU())
        self.txt_proj = nn.Sequential(nn.Linear(768, out_dim), nn.LayerNorm(out_dim), nn.GELU())
        self.cmcn_fusion = nn.Sequential(
            nn.Linear(out_dim * 4, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.aux_head = nn.Linear(out_dim, 2)

    def forward(
        self, pixel_values: torch.Tensor, text_cls_768: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        img_768 = self.vision_encoder(pixel_values=pixel_values).pooler_output
        e_img = self.img_proj(img_768)
        e_txt = self.txt_proj(text_cls_768)
        feat_256 = self.cmcn_fusion(
            torch.cat([e_txt, e_img, torch.abs(e_txt - e_img), e_txt * e_img], dim=-1)
        )
        return feat_256, self.aux_head(feat_256)


class EvidenceRAGExpertDeBERTa(nn.Module):
    """Branch 3: Claim-evidence NLI verification expert built on mDeBERTa-v3."""

    def __init__(
        self,
        model_name: str = MDEBERTA_MODEL_NAME,
        out_dim: int = 256,
        hf_cfg_dir: Path = HF_CFG_DIR,
        from_config_only: bool = False,
    ):
        super().__init__()
        self.nli_model = build_backbone(
            AutoModelForSequenceClassification,
            AutoConfig,
            model_name,
            "mdeberta",
            hf_cfg_dir=hf_cfg_dir,
            from_config_only=from_config_only,
        )
        hidden_size = self.nli_model.config.hidden_size
        for param in self.nli_model.deberta.embeddings.parameters():
            param.requires_grad = False
        for layer in self.nli_model.deberta.encoder.layer[:8]:
            for param in layer.parameters():
                param.requires_grad = False

        self.proj = nn.Sequential(
            nn.Linear(hidden_size + 3, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.aux_head = nn.Linear(out_dim, 2)

    def forward(
        self, nli_input_ids: torch.Tensor, nli_attention_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        outputs = self.nli_model(
            input_ids=nli_input_ids,
            attention_mask=nli_attention_mask,
            output_hidden_states=True,
        )
        probs_3way = F.softmax(outputs.logits, dim=-1)
        cls_768 = outputs.hidden_states[-1][:, 0, :]
        feat_256 = self.proj(torch.cat([cls_768, probs_3way], dim=-1))
        return feat_256, self.aux_head(feat_256), probs_3way


class PropagationExpertBiGAT(nn.Module):
    """Branch 4: Bidirectional Graph Attention expert (Top-Down & Bottom-Up + Root skip)."""

    def __init__(self, in_dim: int = 768, hidden_dim: int = 256, heads: int = 4):
        super().__init__()
        self.node_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU()
        )
        head_dim = hidden_dim // heads
        self.td_gat1 = NativeGATConv(hidden_dim, head_dim, heads=heads, concat=True, dropout=0.15)
        self.td_gat2 = NativeGATConv(hidden_dim, head_dim, heads=heads, concat=True, dropout=0.15)
        self.bu_gat1 = NativeGATConv(hidden_dim, head_dim, heads=heads, concat=True, dropout=0.15)
        self.bu_gat2 = NativeGATConv(hidden_dim, head_dim, heads=heads, concat=True, dropout=0.15)
        self.upfd_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.aux_head = nn.Linear(hidden_dim, 2)

    def forward(
        self,
        node_features_768: torch.Tensor,
        edge_index: torch.Tensor,
        batch_idx: torch.Tensor,
        root_node_indices: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        num_graphs = root_node_indices.size(0)
        x0 = self.node_proj(node_features_768)

        x_td1 = F.elu(self.td_gat1(x0, edge_index)) + x0
        x_td = F.elu(self.td_gat2(x_td1, edge_index)) + x_td1

        bu_edge_index = torch.flip(edge_index, dims=[0])
        x_bu1 = F.elu(self.bu_gat1(x0, bu_edge_index)) + x0
        x_bu = F.elu(self.bu_gat2(x_bu1, bu_edge_index)) + x_bu1

        td_pool = native_global_mean_pool(x_td, batch_idx, num_graphs)
        bu_pool = native_global_mean_pool(x_bu, batch_idx, num_graphs)
        feat_256 = self.upfd_fusion(torch.cat([td_pool, bu_pool, x0[root_node_indices]], dim=-1))
        return feat_256, self.aux_head(feat_256)


class Unified4BranchFakeNewsNet(nn.Module):
    """Unified 4-expert model with modality-masked attention gating."""

    def __init__(
        self,
        hidden_dim: int = 256,
        hf_cfg_dir: Path = HF_CFG_DIR,
        from_config_only: bool = False,
    ):
        super().__init__()
        self.expert1 = ContentExpertXLMR(
            out_dim=hidden_dim, hf_cfg_dir=hf_cfg_dir, from_config_only=from_config_only
        )
        self.expert2 = MultimodalExpertCLIP(
            out_dim=hidden_dim, hf_cfg_dir=hf_cfg_dir, from_config_only=from_config_only
        )
        self.expert3 = EvidenceRAGExpertDeBERTa(
            out_dim=hidden_dim, hf_cfg_dir=hf_cfg_dir, from_config_only=from_config_only
        )
        self.expert4 = PropagationExpertBiGAT(in_dim=768, hidden_dim=hidden_dim)
        self.attention_gate = nn.Sequential(
            nn.Linear(hidden_dim, 64), nn.Tanh(), nn.Linear(64, 1)
        )
        self.final_classifier = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 2),
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, object]:
        e1, cls_768, aux1 = self.expert1(batch["xlm_input_ids"], batch["xlm_attention_mask"])
        e2, aux2 = self.expert2(batch["pixel_values"], cls_768)
        e3, aux3, nli_probs = self.expert3(batch["nli_input_ids"], batch["nli_attention_mask"])

        with torch.no_grad():
            node_features_768 = self.expert1.encoder(
                input_ids=batch["node_input_ids"],
                attention_mask=batch["node_attention_mask"],
            ).last_hidden_state[:, 0, :]
        e4, aux4 = self.expert4(
            node_features_768,
            batch["edge_index"],
            batch["batch_idx"],
            batch["root_node_indices"],
        )

        modality_mask = batch["modality_mask"]
        stacked = torch.stack([e1, e2, e3, e4], dim=1)
        masked_scores = self.attention_gate(stacked).squeeze(-1).masked_fill(modality_mask == 0, -1e4)
        attn_weights = F.softmax(masked_scores, dim=-1)
        z_fused = torch.sum(stacked * attn_weights.unsqueeze(-1), dim=1)
        return {
            "fused_logits": self.final_classifier(z_fused),
            "attn_weights": attn_weights,
            "aux_logits": [aux1, aux2, aux3, aux4],
            "nli_probs": nli_probs,
        }


def compute_multitask_loss(
    outputs: Dict[str, object],
    labels: torch.Tensor,
    modality_mask: torch.Tensor,
    lambda_aux: float = 0.35,
) -> torch.Tensor:
    """Compute main cross-entropy loss plus masked auxiliary branch losses."""
    ce_none = nn.CrossEntropyLoss(reduction="none")
    main_loss = F.cross_entropy(outputs["fused_logits"], labels)
    aux_loss: torch.Tensor | float = 0.0
    for k in range(4):
        mask_k = modality_mask[:, k]
        if mask_k.sum() > 0:
            aux_loss = aux_loss + (ce_none(outputs["aux_logits"][k], labels) * mask_k).sum() / mask_k.sum()
    return main_loss + lambda_aux * aux_loss
