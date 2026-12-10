"""Centralized configuration and path helpers for Unified4BranchFakeNewsNet."""

from pathlib import Path
import os

REPO_ROOT = Path(__file__).resolve().parent.parent


def get_default_work_dir() -> Path:
    """Return Kaggle working directory when running on Kaggle, otherwise repo root."""
    kaggle_working = Path("/kaggle/working")
    if kaggle_working.exists():
        return kaggle_working
    return REPO_ROOT


WORK_DIR = Path(os.environ.get("UNIFIED_WORK_DIR", get_default_work_dir()))
DATA_DIR = WORK_DIR / "processed_data"
CKPT_DIR = WORK_DIR / "checkpoints"
EVAL_DIR = WORK_DIR / "evaluation_results"
HF_CFG_DIR = Path(os.environ.get("UNIFIED_HF_CFG_DIR", REPO_ROOT / "hf_configs"))
if not HF_CFG_DIR.exists():
    HF_CFG_DIR = WORK_DIR / "hf_configs"

BEST_MODEL_PATH = CKPT_DIR / "best_unified_4expert.pt"
LATEST_CKPT_PATH = CKPT_DIR / "latest_checkpoint.pt"

XLMR_MODEL_NAME = "FacebookAI/xlm-roberta-base"
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
MDEBERTA_MODEL_NAME = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"


def ensure_work_dirs(work_dir: Path = WORK_DIR) -> None:
    """Create standard output subdirectories if they do not exist."""
    for sub in ("processed_data", "checkpoints", "evaluation_results", "hf_configs"):
        (work_dir / sub).mkdir(parents=True, exist_ok=True)
