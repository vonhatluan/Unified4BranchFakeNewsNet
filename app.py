"""Gradio Web UI for 4-Criteria Fake News Verification."""

import argparse
import io
from pathlib import Path
import re

from bs4 import BeautifulSoup
import gradio as gr
from PIL import Image
import requests
import torch
from transformers import AutoTokenizer, CLIPImageProcessor

try:
    from ddgs import DDGS
except ImportError:
    from duckduckgo_search import DDGS

from src.config import (
    BEST_MODEL_PATH,
    CLIP_MODEL_NAME,
    HF_CFG_DIR,
    MDEBERTA_MODEL_NAME,
    XLMR_MODEL_NAME,
)
from src.dataset import BLANK_IMAGE, load_cached_processor
from src.models import Unified4BranchFakeNewsNet


def extract_post_from_url(url: str):
    """Extract OpenGraph text and image from a URL, with DuckDuckGo fallback."""
    url = (url or "").strip()
    if not url.startswith(("http://", "https://")):
        return "", None, "URL không hợp lệ"

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    extracted_text, extracted_img, status_msg = "", None, ""
    try:
        resp = requests.get(url, headers=headers, timeout=10)
        if resp.status_code == 200:
            soup = BeautifulSoup(resp.text, "html.parser")
            og_title = soup.find("meta", property="og:title")
            og_desc = soup.find("meta", property="og:description")
            og_image = soup.find("meta", property="og:image")
            title_str = og_title["content"].strip() if (og_title and og_title.get("content")) else ""
            desc_str = og_desc["content"].strip() if (og_desc and og_desc.get("content")) else ""
            if title_str.lower() not in ("facebook", "log in or sign up", "x", "twitter", "instagram"):
                extracted_text = f"{title_str}. {desc_str}".strip(" .")
            if og_image and og_image.get("content"):
                img_resp = requests.get(og_image["content"], headers=headers, timeout=8)
                if img_resp.status_code == 200:
                    extracted_img = Image.open(io.BytesIO(img_resp.content)).convert("RGB")
            if extracted_text:
                status_msg = "✅ Đã bóc tách thành công nội dung từ URL (HTTP 200)."
    except Exception as exc:
        status_msg = f"⚠️ Không thể truy cập trực tiếp URL ({type(exc).__name__})."

    if len(extracted_text) < 15:
        try:
            with DDGS() as ddgs:
                hits = list(ddgs.text(url, max_results=3))
                snippets = [f"{h.get('title', '')}. {h.get('body', '')}" for h in hits if h.get("body")]
                if snippets:
                    extracted_text = " ".join(snippets[:2]).strip()
                    status_msg = "🔄 Đã khôi phục nội dung trích đoạn từ chỉ mục Web."
        except Exception:
            pass

    if not extracted_text:
        status_msg = "⚠️ Nền tảng chặn đọc tự động. Vui lòng dán nội dung vào ô Văn bản bên dưới."
    return extracted_text, extracted_img, status_msg


def search_live_evidence(query_text: str, max_results: int = 4) -> str:
    """Retrieve live web snippets via DuckDuckGo search for Branch 3 RAG."""
    clean_q = " ".join(re.sub(r"http\S+|[^\w\sÀ-ỹ.,]", " ", query_text).strip().split()[:22])
    if len(clean_q) < 4:
        return ""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(clean_q, max_results=max_results))
            return " | ".join(
                [f"[{r.get('title', '')}]: {r.get('body', '')}" for r in results if r.get("body")]
            )
    except Exception:
        return ""


def build_app(ckpt_path: Path = BEST_MODEL_PATH, hf_cfg_dir: Path = HF_CFG_DIR) -> gr.Blocks:
    """Load model and processors and construct the Gradio Blocks interface."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    has_weights = ckpt_path.exists()

    model = Unified4BranchFakeNewsNet(
        hidden_dim=256, hf_cfg_dir=hf_cfg_dir, from_config_only=has_weights
    )
    if has_weights:
        model.load_state_dict(torch.load(str(ckpt_path), map_location=device))
        print(f"✅ Loaded weights from {ckpt_path}")
    else:
        print(f"⚠️ Checkpoint not found at {ckpt_path}; running with initialized weights.")

    model = model.float().to(device)
    model.eval()

    xlm_tok_app = load_cached_processor(AutoTokenizer, XLMR_MODEL_NAME, "xlmr", hf_cfg_dir=hf_cfg_dir)
    mdeb_tok_app = load_cached_processor(AutoTokenizer, MDEBERTA_MODEL_NAME, "mdeberta", hf_cfg_dir=hf_cfg_dir)
    clip_proc_app = load_cached_processor(CLIPImageProcessor, CLIP_MODEL_NAME, "clip", hf_cfg_dir=hf_cfg_dir)

    @torch.no_grad()
    def evaluate_post_4_criteria(
        post_url, manual_text, manual_image, manual_evidence, manual_comments_raw, enable_live_rag
    ):
        url_status = "Không nhập link (Sử dụng dữ liệu thủ công)"
        final_text = (manual_text or "").strip()
        final_img = manual_image

        if (post_url or "").strip():
            url_txt, url_img, url_status = extract_post_from_url(post_url)
            if not final_text and url_txt:
                final_text = url_txt
            elif final_text and url_txt and url_txt not in final_text:
                final_text = f"{url_txt}\n{final_text}"
            if final_img is None and url_img is not None:
                final_img = url_img

        if not final_text:
            return "⚠️ **Chưa có nội dung bài viết để phân tích.**", "", {}, ""

        final_evidence = (manual_evidence or "").strip()
        rag_source = "Người dùng nhập thủ công"
        if not final_evidence and enable_live_rag:
            final_evidence = search_live_evidence(final_text)
            rag_source = (
                "Tự động tìm kiếm Internet (Live Web RAG)"
                if final_evidence
                else "Không tìm thấy bằng chứng trực tuyến"
            )

        comments_list = [c.strip() for c in (manual_comments_raw or "").split("\n") if c.strip()]
        m1 = 1
        m2 = int(final_img is not None)
        m3 = int(len(final_evidence) >= 5)
        m4 = int(len(comments_list) >= 1)
        modality_mask = torch.tensor([[m1, m2, m3, m4]], dtype=torch.float32, device=device)

        xlm_enc = xlm_tok_app([final_text], padding=True, truncation=True, max_length=192, return_tensors="pt").to(device)
        img_input = final_img.convert("RGB") if final_img is not None else BLANK_IMAGE
        clip_enc = clip_proc_app(images=[img_input], return_tensors="pt").to(device)
        nli_enc = mdeb_tok_app(
            [final_evidence if m3 == 1 else final_text],
            [final_text],
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(device)

        graph_texts = ([final_text] + comments_list)[:12]
        if len(graph_texts) == 1:
            graph_texts.append(final_text)
        node_enc = xlm_tok_app(graph_texts, padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
        n_nodes = len(graph_texts)
        batch_dict = {
            "xlm_input_ids": xlm_enc["input_ids"],
            "xlm_attention_mask": xlm_enc["attention_mask"],
            "pixel_values": clip_enc["pixel_values"],
            "nli_input_ids": nli_enc["input_ids"],
            "nli_attention_mask": nli_enc["attention_mask"],
            "node_input_ids": node_enc["input_ids"],
            "node_attention_mask": node_enc["attention_mask"],
            "edge_index": torch.tensor([[0] * (n_nodes - 1), list(range(1, n_nodes))], dtype=torch.long, device=device),
            "batch_idx": torch.zeros(n_nodes, dtype=torch.long, device=device),
            "root_node_indices": torch.tensor([0], dtype=torch.long, device=device),
            "modality_mask": modality_mask,
        }

        with torch.amp.autocast(device.type, enabled=device.type == "cuda"):
            outputs = model(batch_dict)

        fused_probs = torch.softmax(outputs["fused_logits"].float(), dim=-1)[0]
        fake_prob, real_prob = fused_probs[1].item(), fused_probs[0].item()
        attn_w = outputs["attn_weights"][0].float().cpu().numpy()
        aux_probs = [torch.softmax(lg.float(), dim=-1)[0, 1].item() for lg in outputs["aux_logits"]]
        nli_3way = outputs["nli_probs"][0].float().cpu().numpy()

        verdict_banner = (
            f"## 🚨 KẾT LUẬN: TIN GIẢ / SAI SỰ THẬT (Độ tin cậy: {fake_prob * 100:.1f}%)"
            if fake_prob >= 0.5
            else f"## ✅ KẾT LUẬN: TIN THẬT / ĐÁNG TIN CẬY (Độ tin cậy: {real_prob * 100:.1f}%)"
        )

        branch2_line = (
            f"Xác suất bất thường ảnh = **`{aux_probs[1] * 100:.1f}%`** | Trọng số đóng góp = **`{attn_w[1] * 100:.1f}%`**"
            if m2 == 1
            else "*(Không có hình ảnh đính kèm — Nhánh tự động ngắt)*"
        )
        branch3_line = (
            f"Xác suất bác bỏ = **`{aux_probs[2] * 100:.1f}%`** | Trọng số = **`{attn_w[2] * 100:.1f}%`** "
            f"*(Ủng hộ {nli_3way[0] * 100:.1f}% · Trung lập {nli_3way[1] * 100:.1f}% · Bác bỏ {nli_3way[2] * 100:.1f}%)*"
            if m3 == 1
            else "*(Không có bằng chứng đối chiếu — Nhánh tự động ngắt)*"
        )
        branch4_line = (
            f"Xác suất tin đồn từ mạng tương tác = **`{aux_probs[3] * 100:.1f}%`** | Trọng số = **`{attn_w[3] * 100:.1f}%`**"
            if m4 == 1
            else "*(Không có bình luận — Nhánh tự động ngắt)*"
        )

        criteria_report = f"""
{verdict_banner}
* **Trạng thái nguồn đầu vào:** {url_status}
* **Mặt nạ kích hoạt 4 chuyên gia ($M$):** `{[m1, m2, m3, m4]}`

---

### 📊 ĐÁNH GIÁ CHI TIẾT THEO 4 TIÊU CHÍ CỦA 4 HƯỚNG TIẾP CẬN

1. **Tiêu chí 1 – Content-Based (`FacebookAI/xlm-roberta-base`):**
   * Xác suất dấu hiệu tin giả = **`{aux_probs[0] * 100:.1f}%`** | Trọng số đóng góp = **`{attn_w[0] * 100:.1f}%`**
2. **Tiêu chí 2 – Multimodal (`openai/clip-vit-base-patch32 + CMCN`):**
   * {branch2_line}
3. **Tiêu chí 3 – Evidence-Based RAG (`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`):**
   * {branch3_line}
4. **Tiêu chí 4 – Propagation-Based (`Bi-GAT + UPFD-GAT`):**
   * {branch4_line}
"""

        json_metrics = {
            "Phán quyết tổng hợp": {
                "Tin Giả (%)": round(fake_prob * 100, 2),
                "Tin Thật (%)": round(real_prob * 100, 2),
                "Mask M": [m1, m2, m3, m4],
            },
            "Điểm nghi ngờ từng nhánh (%)": {
                "1. Content": round(aux_probs[0] * 100, 2),
                "2. Multimodal": round(aux_probs[1] * 100, 2) if m2 else None,
                "3. Evidence RAG": round(aux_probs[2] * 100, 2) if m3 else None,
                "4. Propagation": round(aux_probs[3] * 100, 2) if m4 else None,
            },
            "Trọng số Attention (%)": {
                "1. Content": round(float(attn_w[0]) * 100, 2),
                "2. Multimodal": round(float(attn_w[1]) * 100, 2),
                "3. Evidence RAG": round(float(attn_w[2]) * 100, 2),
                "4. Propagation": round(float(attn_w[3]) * 100, 2),
            },
            "Nguồn bằng chứng RAG": rag_source,
        }
        return criteria_report, final_text, json_metrics, (final_evidence if m3 else "Không có bằng chứng")

    with gr.Blocks(title="Hệ thống Kiểm chứng Tin Giả 4 Chuyên gia") as app:
        gr.Markdown("# 🛡️ Hệ thống Phát hiện Tin Giả Đa phương thức (4 Chuyên gia Hợp nhất)")
        with gr.Row():
            with gr.Column(scale=1):
                inp_url = gr.Textbox(label="🔗 1. Link bài viết mạng xã hội", placeholder="https://...", lines=1)
                inp_text = gr.Textbox(label="📝 2. Nội dung Văn bản bài viết", placeholder="Dán nội dung bài đăng tiếng Việt hoặc tiếng Anh...", lines=4)
                inp_img = gr.Image(type="pil", label="🖼️ 3. Hình ảnh đính kèm (Tùy chọn)")
                inp_ev = gr.Textbox(label="📚 4. Bằng chứng đối chiếu (Để trống để tự động tìm trên Internet)", lines=2)
                inp_rag_toggle = gr.Checkbox(value=True, label="🌐 Tự động tìm kiếm Bằng chứng đối chiếu (Live Web RAG)")
                inp_cmts = gr.Textbox(label="💬 5. Các bình luận dưới bài viết (Mỗi dòng 1 bình luận)", lines=3)
                btn_analyze = gr.Button("🚀 Phân tích 4 Tiêu chí ngay", variant="primary")
            with gr.Column(scale=1):
                out_md = gr.Markdown(label="Kết quả Đánh giá 4 Tiêu chí")
                out_extracted = gr.Textbox(label="Nội dung văn bản thực tế đã đưa vào mô hình", lines=3)
                out_json = gr.JSON(label="Bảng số liệu chi tiết từng Chuyên gia")
                out_ev_box = gr.Textbox(label="Bằng chứng đối chiếu đã sử dụng (Nhánh 3)", lines=3)

        btn_analyze.click(
            fn=evaluate_post_4_criteria,
            inputs=[inp_url, inp_text, inp_img, inp_ev, inp_cmts, inp_rag_toggle],
            outputs=[out_md, out_extracted, out_json, out_ev_box],
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Gradio fake news verification app.")
    parser.add_argument("--ckpt", type=Path, default=BEST_MODEL_PATH, help="Path to best_unified_4expert.pt")
    parser.add_argument("--hf-cfg-dir", type=Path, default=HF_CFG_DIR)
    parser.add_argument("--share", action="store_true", help="Create public Gradio share link")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    app = build_app(ckpt_path=args.ckpt, hf_cfg_dir=args.hf_cfg_dir)
    app.launch(server_port=args.port, share=args.share, theme=gr.themes.Soft())


if __name__ == "__main__":
    main()
