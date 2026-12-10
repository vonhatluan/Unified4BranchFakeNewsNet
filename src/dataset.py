"""PyTorch Dataset and multimodal/graph collator for Unified4BranchFakeNewsNet."""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, CLIPImageProcessor

from src.config import (
    CLIP_MODEL_NAME,
    HF_CFG_DIR,
    MDEBERTA_MODEL_NAME,
    XLMR_MODEL_NAME,
)

BLANK_IMAGE = Image.new("RGB", (224, 224), color=(128, 128, 128))


def load_cached_processor(cls, hf_name: str, local_sub: str, hf_cfg_dir: Path = HF_CFG_DIR):
    """Load tokenizer or image processor from local cache, falling back to Hugging Face."""
    local_dir = Path(hf_cfg_dir) / local_sub
    if local_dir.exists() and any(local_dir.iterdir()):
        try:
            return cls.from_pretrained(str(local_dir))
        except Exception:
            pass
    local_dir.mkdir(parents=True, exist_ok=True)
    proc = cls.from_pretrained(hf_name)
    proc.save_pretrained(str(local_dir))
    return proc


class Unified8DatasetLoader(Dataset):
    """JSONL dataset loader across all 8 unified fake news benchmarks."""

    def __init__(self, jsonl_path: str | Path, max_samples: Optional[int] = None):
        self.samples: List[Dict[str, Any]] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if max_samples and i >= max_samples:
                    break
                self.samples.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.samples[idx]
        img_path = item.get("image_path", "")
        has_img = item["mask"][1] == 1 and img_path and os.path.exists(img_path)

        if has_img:
            try:
                pil_img = Image.open(img_path).convert("RGB")
                mask_img = 1
            except Exception:
                pil_img = BLANK_IMAGE
                mask_img = 0
        else:
            pil_img = BLANK_IMAGE
            mask_img = 0

        mask = list(item["mask"])
        mask[1] = mask_img

        return {
            "text": item["text"],
            "pil_img": pil_img,
            "evidence": item.get("evidence", ""),
            "comments": item.get("comments", []),
            "edges": item.get("edges", []),
            "mask": mask,
            "label": int(item["label"]),
            "source": item["dataset_source"],
        }


class UnifiedCollator:
    """Collate function tokenizing text, evidence, images, and propagation graphs."""

    def __init__(self, hf_cfg_dir: Path = HF_CFG_DIR):
        self.xlm_tokenizer = load_cached_processor(
            AutoTokenizer, XLMR_MODEL_NAME, "xlmr", hf_cfg_dir=hf_cfg_dir
        )
        self.mdeberta_tokenizer = load_cached_processor(
            AutoTokenizer, MDEBERTA_MODEL_NAME, "mdeberta", hf_cfg_dir=hf_cfg_dir
        )
        self.clip_img_processor = load_cached_processor(
            CLIPImageProcessor, CLIP_MODEL_NAME, "clip", hf_cfg_dir=hf_cfg_dir
        )

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        texts = [b["text"] for b in batch]
        images = [b["pil_img"] for b in batch]
        evidences = [b["evidence"] if b["mask"][2] == 1 else b["text"] for b in batch]
        masks = torch.tensor([b["mask"] for b in batch], dtype=torch.float32)
        labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        sources = [b["source"] for b in batch]

        xlm_enc = self.xlm_tokenizer(
            texts, padding=True, truncation=True, max_length=192, return_tensors="pt"
        )
        clip_enc = self.clip_img_processor(images=images, return_tensors="pt")
        nli_enc = self.mdeberta_tokenizer(
            evidences, texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
        )

        all_node_texts, edge_src, edge_dst, batch_idx_list, root_indices = [], [], [], [], []
        node_offset = 0

        for graph_i, b in enumerate(batch):
            root_indices.append(node_offset)
            cmts = (b["comments"] if len(b["comments"]) >= 1 else [b["text"], b["text"]])[:12]
            n_nodes = len(cmts)
            all_node_texts.extend(cmts)
            batch_idx_list.extend([graph_i] * n_nodes)

            raw_edges = b["edges"] if len(b["edges"]) > 0 else [[0, j] for j in range(1, n_nodes)]
            valid_added = False
            for u, v in raw_edges:
                if 0 <= u < n_nodes and 0 <= v < n_nodes:
                    edge_src.append(u + node_offset)
                    edge_dst.append(v + node_offset)
                    valid_added = True
            if not valid_added:
                edge_src.append(node_offset)
                edge_dst.append(node_offset)
            node_offset += n_nodes

        node_xlm_enc = self.xlm_tokenizer(
            all_node_texts, padding=True, truncation=True, max_length=96, return_tensors="pt"
        )

        return {
            "xlm_input_ids": xlm_enc["input_ids"],
            "xlm_attention_mask": xlm_enc["attention_mask"],
            "pixel_values": clip_enc["pixel_values"],
            "nli_input_ids": nli_enc["input_ids"],
            "nli_attention_mask": nli_enc["attention_mask"],
            "node_input_ids": node_xlm_enc["input_ids"],
            "node_attention_mask": node_xlm_enc["attention_mask"],
            "edge_index": torch.tensor([edge_src, edge_dst], dtype=torch.long),
            "batch_idx": torch.tensor(batch_idx_list, dtype=torch.long),
            "root_node_indices": torch.tensor(root_indices, dtype=torch.long),
            "modality_mask": masks,
            "labels": labels,
            "sources": sources,
        }
