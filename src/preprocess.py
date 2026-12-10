"""Data preprocessing and stratified 70/10/20 splitting across 8 fake news datasets."""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

from src.config import DATA_DIR

REAL_LABELS = {
    "0", "0.0", "non-rumour", "nonrumour", "real", "true",
    "mostly true", "mostly-true", "half-true", "half true",
    "support", "supported", "normal", "reliable",
}
FAKE_LABELS = {
    "1", "1.0", "false", "mostly false", "mostly-false",
    "pants on fire", "pants-on-fire", "fake", "refute", "refuted",
    "unreliable", "rumour", "rumor", "misinformation",
}


def normalize_binary_label(val) -> Optional[int]:
    """Map dataset-specific labels to binary 0 (Real) / 1 (Fake)."""
    if pd.isna(val):
        return None
    s = str(val).strip().lower()
    if s in REAL_LABELS:
        return 0
    if s in FAKE_LABELS:
        return 1
    return None


def _write_jsonl(path: Path, records: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def build_branch1_and_3(input_root: str, out_dir: Path) -> None:
    """Normalize WELFake, ReINTEL (Branch 1) and X-Fact, ViFactCheck (Branch 3)."""
    skip_dirs = {
        "images", "image", "all-rnr-annotated-threads_1",
        "all-rnr-annotated-threads", "reactions", "source-tweets",
    }
    all_tabular_files: List[str] = []
    for root, dirs, files in os.walk(input_root):
        dirs[:] = [d for d in dirs if d.lower() not in skip_dirs]
        for fname in files:
            if fname.lower().endswith((".csv", ".tsv", ".jsonl", ".json", ".parquet", ".pt", ".npy")):
                all_tabular_files.append(os.path.join(root, fname))

    def get_matched_files(keyword: str, exts=(".csv", ".tsv", ".jsonl", ".json")) -> List[str]:
        return [p for p in all_tabular_files if keyword.lower() in p.lower() and p.lower().endswith(exts)]

    branch1_records: List[Dict] = []
    for fp in get_matched_files("welfake", exts=(".csv",)):
        df_wf = pd.read_csv(fp, low_memory=False)
        titles = df_wf["title"].fillna("").astype(str).tolist() if "title" in df_wf.columns else [""] * len(df_wf)
        texts = df_wf["text"].fillna("").astype(str).tolist() if "text" in df_wf.columns else [""] * len(df_wf)
        labels = df_wf["label"].tolist() if "label" in df_wf.columns else [None] * len(df_wf)
        for title, text, raw_lbl in tqdm(zip(titles, texts, labels), total=len(df_wf), desc="WELFake"):
            full_text = f"{title}. {text}".strip(" .")
            lbl = normalize_binary_label(raw_lbl)
            if len(full_text) >= 10 and lbl in (0, 1):
                branch1_records.append({
                    "text": full_text[:2000],
                    "image_path": "",
                    "evidence": "",
                    "comments": [],
                    "edges": [],
                    "mask": [1, 0, 0, 0],
                    "label": lbl,
                    "dataset_source": "1_Content_WELFake",
                })

    for fp in get_matched_files("reintel", exts=(".csv", ".tsv")):
        try:
            df_ri = pd.read_csv(fp, sep="\t" if fp.endswith(".tsv") else ",", low_memory=False)
            text_col = next((c for c in df_ri.columns if c.lower() in ["post_message", "text", "content", "message", "statement"]), None)
            label_col = next((c for c in df_ri.columns if c.lower() in ["label", "labels", "target", "class", "is_fake"]), None)
            if text_col and label_col:
                for txt, raw_lbl in zip(df_ri[text_col].fillna("").astype(str), df_ri[label_col]):
                    txt = txt.strip()
                    lbl = normalize_binary_label(raw_lbl)
                    if len(txt) >= 5 and lbl in (0, 1):
                        branch1_records.append({
                            "text": txt[:2000],
                            "image_path": "",
                            "evidence": "",
                            "comments": [],
                            "edges": [],
                            "mask": [1, 0, 0, 0],
                            "label": lbl,
                            "dataset_source": "2_Content_ReINTEL_VN",
                        })
        except Exception:
            pass

    _write_jsonl(out_dir / "branch1_content.jsonl", branch1_records)
    print(f"Saved {len(branch1_records):,} samples to {out_dir / 'branch1_content.jsonl'}")

    branch3_records: List[Dict] = []
    xfact_files = sorted(set(get_matched_files("x_fact", (".csv", ".tsv")) + get_matched_files("x-fact", (".csv", ".tsv"))))
    for fp in xfact_files:
        df_xf = pd.read_csv(fp, sep="\t" if fp.endswith(".tsv") else ",", low_memory=False)
        claim_col = next((c for c in df_xf.columns if c.lower() in ["claim", "statement", "text", "query"]), None)
        label_col = next((c for c in df_xf.columns if c.lower() in ["label", "labels", "verdict", "rating", "target"]), None)
        ev_cols = [c for c in df_xf.columns if any(k in c.lower() for k in ["evidence", "context", "snippet", "justification", "doc"])]
        if claim_col and label_col:
            claims_xf = df_xf[claim_col].fillna("").astype(str).tolist()
            labels_xf = df_xf[label_col].tolist()
            if ev_cols:
                ev_series = df_xf[ev_cols[0]].fillna("").astype(str)
                for ec in ev_cols[1:]:
                    ev_series = ev_series + " " + df_xf[ec].fillna("").astype(str)
                evs_xf = ev_series.tolist()
            else:
                evs_xf = [""] * len(df_xf)
            for c_txt, e_txt, raw_lbl in zip(claims_xf, evs_xf, labels_xf):
                c_txt = c_txt.strip()
                e_txt = e_txt.replace("None", "").replace("nan", "").strip()
                lbl = normalize_binary_label(raw_lbl)
                if len(c_txt) >= 5 and lbl in (0, 1):
                    has_ev = 1 if len(e_txt) >= 5 else 0
                    branch3_records.append({
                        "text": c_txt[:1500],
                        "image_path": "",
                        "evidence": e_txt[:2000] if has_ev else "",
                        "comments": [],
                        "edges": [],
                        "mask": [1, 0, has_ev, 0],
                        "label": lbl,
                        "dataset_source": "5_RAG_XFact",
                    })

    for fp in get_matched_files("vifactcheck", exts=(".csv",)):
        df_vf = pd.read_csv(fp, low_memory=False)
        claim_col = next((c for c in df_vf.columns if c.lower() in ["statement", "claim", "text"]), None)
        ev_col = next((c for c in df_vf.columns if c.lower() in ["evidence", "context", "passage"]), None)
        label_col = next((c for c in df_vf.columns if c.lower() in ["labels", "label", "verdict"]), None)
        if claim_col and label_col:
            evs_vf = df_vf[ev_col].fillna("").astype(str).tolist() if ev_col else [""] * len(df_vf)
            for c_txt, e_txt, raw_lbl in zip(df_vf[claim_col].fillna("").astype(str), evs_vf, df_vf[label_col]):
                c_txt, e_txt = c_txt.strip(), e_txt.strip()
                lbl = normalize_binary_label(raw_lbl)
                if len(c_txt) >= 5 and lbl in (0, 1):
                    branch3_records.append({
                        "text": c_txt[:1500],
                        "image_path": "",
                        "evidence": e_txt[:2000],
                        "comments": [],
                        "edges": [],
                        "mask": [1, 0, 1 if len(e_txt) >= 5 else 0, 0],
                        "label": lbl,
                        "dataset_source": "6_RAG_ViFactCheck_VN",
                    })

    _write_jsonl(out_dir / "branch3_rag.jsonl", branch3_records)
    print(f"Saved {len(branch3_records):,} samples to {out_dir / 'branch3_rag.jsonl'}")


def build_branch2_and_4(input_root: str, out_dir: Path) -> None:
    """Normalize Fakeddit, MediaEval2025 (Branch 2) and UPFD, PHEME (Branch 4)."""
    dataset_dirs: Dict[str, str] = {}
    for root, dirs, _ in os.walk(input_root):
        rel_depth = root[len(input_root):].count(os.sep)
        for key in ("fakeddit", "mediaeval", "pheme", "upfd"):
            if key not in dataset_dirs and key in os.path.basename(root).lower():
                dataset_dirs[key] = root
        if rel_depth >= 3:
            dirs[:] = []

    branch2_records: List[Dict] = []
    fakeddit_root = dataset_dirs.get("fakeddit", "")
    if fakeddit_root:
        img_map, manifest_files = {}, []
        for root, dirs, files in os.walk(fakeddit_root):
            for d in list(dirs):
                if d.lower() in ("images", "image"):
                    with os.scandir(os.path.join(root, d)) as entries:
                        for entry in entries:
                            if entry.is_file():
                                img_map[entry.name] = entry.path
                                img_map[os.path.splitext(entry.name)[0]] = entry.path
                    dirs.remove(d)
            for fname in files:
                if fname.lower().endswith((".csv", ".tsv")) and "failure" not in fname.lower():
                    manifest_files.append(os.path.join(root, fname))

        for mf in manifest_files:
            df_fk = pd.read_csv(mf, sep="\t" if mf.endswith(".tsv") else ",", low_memory=False)
            text_col = next((c for c in df_fk.columns if c.lower() in ["clean_title", "title", "text", "caption", "post_text"]), None)
            label_col = next((c for c in df_fk.columns if c.lower() in ["2_way_label", "label", "labels", "3_way_label", "6_way_label", "target"]), None)
            id_col = next((c for c in df_fk.columns if c.lower() in ["sample_id", "id", "image_id", "post_id", "image_path"]), None)
            if text_col and label_col:
                ids_fk = df_fk[id_col].fillna("").astype(str).tolist() if id_col else [""] * len(df_fk)
                for txt, raw_lbl, img_id in tqdm(zip(df_fk[text_col].fillna("").astype(str), df_fk[label_col], ids_fk), total=len(df_fk), desc="Fakeddit"):
                    txt = txt.strip()
                    if len(txt) < 3 or pd.isna(raw_lbl):
                        continue
                    try:
                        lbl = 0 if int(float(raw_lbl)) == 0 else 1
                    except Exception:
                        lbl = normalize_binary_label(raw_lbl)
                    if lbl not in (0, 1):
                        continue
                    base_id = os.path.basename(img_id.strip())
                    matched_img = img_map.get(base_id, img_map.get(os.path.splitext(base_id)[0], ""))
                    branch2_records.append({
                        "text": txt[:1500],
                        "image_path": matched_img,
                        "evidence": "",
                        "comments": [],
                        "edges": [],
                        "mask": [1, 1 if matched_img else 0, 0, 0],
                        "label": lbl,
                        "dataset_source": "3_Multimodal_Fakeddit",
                    })

    mediaeval_root = dataset_dirs.get("mediaeval", "")
    if mediaeval_root:
        stt_map, me_img_map, me_csv_files = {}, {}, []
        for root, _, files in os.walk(mediaeval_root):
            for fname in files:
                full_p = os.path.join(root, fname)
                stem, ext = os.path.splitext(fname)[0], os.path.splitext(fname)[1].lower()
                if ext in (".txt", ".json", ".srt", ".vtt") and "stt" in root.lower():
                    stt_map[stem] = full_p
                elif ext in (".jpg", ".jpeg", ".png", ".webp"):
                    me_img_map[stem] = full_p
                elif ext in (".csv", ".tsv"):
                    me_csv_files.append(full_p)
        for cf in me_csv_files:
            df_me = pd.read_csv(cf, low_memory=False)
            id_col = next((c for c in df_me.columns if any(k in c.lower() for k in ["video_id", "id", "video", "item"])), df_me.columns[0])
            label_col = next((c for c in df_me.columns if any(k in c.lower() for k in ["label", "gt", "class", "target", "memorability_score"])), df_me.columns[-1])
            text_cols = [c for c in df_me.columns if c.lower() in ["title", "description", "tags"]]
            for _, row in df_me.iterrows():
                vid_id = str(row[id_col]).strip()
                raw_lbl = row[label_col]
                lbl = normalize_binary_label(raw_lbl)
                if lbl is None:
                    try:
                        lbl = 1 if float(raw_lbl) >= 0.5 else 0
                    except Exception:
                        continue
                extra_txt = " ".join([str(row[c]) for c in text_cols if not pd.isna(row[c])]).strip()
                stt_txt = ""
                if vid_id in stt_map:
                    try:
                        with open(stt_map[vid_id], "r", encoding="utf-8", errors="ignore") as sf:
                            stt_txt = str(json.load(sf).get("text", "")) if stt_map[vid_id].endswith(".json") else sf.read()
                    except Exception:
                        pass
                full_me_txt = f"{extra_txt} {stt_txt}".strip() or f"MediaEval post {vid_id}"
                img_p = me_img_map.get(vid_id, "")
                branch2_records.append({
                    "text": full_me_txt[:1500],
                    "image_path": img_p,
                    "evidence": "",
                    "comments": [],
                    "edges": [],
                    "mask": [1, 1 if img_p else 0, 0, 0],
                    "label": lbl,
                    "dataset_source": "4_Multimodal_MediaEval2025",
                })

    _write_jsonl(out_dir / "branch2_multimodal.jsonl", branch2_records)
    print(f"Saved {len(branch2_records):,} samples to {out_dir / 'branch2_multimodal.jsonl'}")

    branch4_records: List[Dict] = []
    upfd_root = dataset_dirs.get("upfd", "")
    if upfd_root:
        raw_dirs = [root for root, _, files in os.walk(upfd_root) if "node_graph_id.npy" in files and "graph_labels.npy" in files]
        for rdir in raw_dirs:
            subset_name = os.path.basename(os.path.dirname(rdir))
            if subset_name.lower() in ("raw", "upfd_data"):
                subset_name = os.path.basename(rdir)
            node_graph_id = np.load(os.path.join(rdir, "node_graph_id.npy"))
            graph_labels = np.load(os.path.join(rdir, "graph_labels.npy"))
            num_graphs = len(graph_labels)
            unique_gids, first_indices, node_counts = np.unique(node_graph_id, return_index=True, return_counts=True)
            gid_to_start = dict(zip(unique_gids, first_indices))
            gid_to_count = dict(zip(unique_gids, node_counts))
            edge_file = os.path.join(rdir, "A.txt")
            graph_edges: List[List[List[int]]] = [[] for _ in range(num_graphs)]
            if os.path.exists(edge_file):
                df_edges = pd.read_csv(edge_file, header=None, names=["u", "v"])
                for u_idx, v_idx, g_id in zip(df_edges["u"].values, df_edges["v"].values, node_graph_id[df_edges["u"].values]):
                    offset = gid_to_start.get(g_id, 0)
                    loc_u, loc_v = int(u_idx - offset), int(v_idx - offset)
                    if loc_u < 16 and loc_v < 16:
                        graph_edges[int(g_id)].append([loc_u, loc_v])
            for gid in range(num_graphs):
                lbl = int(graph_labels[gid])
                n_nodes = min(int(gid_to_count.get(gid, 1)), 16)
                edges_local = graph_edges[gid] or ([[0, i] for i in range(1, n_nodes)] if n_nodes > 1 else [[0, 0]])
                nodes_desc = [f"UPFD {subset_name} user node {i} in cascade of size {gid_to_count.get(gid, 1)}" for i in range(max(n_nodes, 2))]
                branch4_records.append({
                    "text": f"Social cascade from {subset_name} with {gid_to_count.get(gid, 1)} nodes and {len(edges_local)} links.",
                    "image_path": "",
                    "evidence": "",
                    "comments": nodes_desc,
                    "edges": edges_local,
                    "mask": [1, 0, 0, 1],
                    "label": lbl,
                    "dataset_source": "7_Graph_UPFD",
                })

    pheme_root = dataset_dirs.get("pheme", "")
    if pheme_root:
        thread_items = []
        for root, dirs, _ in os.walk(pheme_root):
            bname = os.path.basename(root).lower()
            if bname in ("rumours", "non-rumours", "rumors", "non-rumors"):
                lbl = 1 if bname in ("rumours", "rumors") else 0
                with os.scandir(root) as entries:
                    for entry in entries:
                        if entry.is_dir() and not entry.name.startswith("."):
                            thread_items.append((entry.path, lbl))
                dirs[:] = []
        for t_path, lbl in thread_items:
            src_dir = os.path.join(t_path, "source-tweets") if os.path.exists(os.path.join(t_path, "source-tweets")) else os.path.join(t_path, "source-tweet")
            if not os.path.exists(src_dir):
                continue
            src_text, src_id = "", ""
            try:
                with os.scandir(src_dir) as s_entries:
                    for se in s_entries:
                        if se.name.endswith(".json") and not se.name.startswith("."):
                            with open(se.path, "r", encoding="utf-8", errors="ignore") as f:
                                s_data = json.load(f)
                                src_text = str(s_data.get("text", "")).strip()
                                src_id = str(s_data.get("id_str", s_data.get("id", "")))
                            break
            except Exception:
                continue
            if not src_text:
                continue
            comments, id_to_idx, raw_reply_pairs = [src_text], {src_id: 0}, []
            react_dir = os.path.join(t_path, "reactions")
            if os.path.exists(react_dir):
                try:
                    with os.scandir(react_dir) as r_entries:
                        for re_file in r_entries:
                            if re_file.name.endswith(".json") and not re_file.name.startswith("."):
                                with open(re_file.path, "r", encoding="utf-8", errors="ignore") as rf:
                                    r_data = json.load(rf)
                                    r_txt = str(r_data.get("text", "")).strip()
                                    r_id = str(r_data.get("id_str", r_data.get("id", "")))
                                    p_id = str(r_data.get("in_reply_to_status_id_str", r_data.get("in_reply_to_status_id", src_id)))
                                    if r_txt and r_id not in id_to_idx:
                                        idx_curr = len(comments)
                                        id_to_idx[r_id] = idx_curr
                                        comments.append(r_txt)
                                        raw_reply_pairs.append((p_id, idx_curr))
                                        if len(comments) >= 12:
                                            break
                except Exception:
                    pass
            edges = [[id_to_idx.get(p_id, 0), child_idx] for p_id, child_idx in raw_reply_pairs]
            if not edges and len(comments) > 1:
                edges = [[0, i] for i in range(1, len(comments))]
            branch4_records.append({
                "text": src_text[:1500],
                "image_path": "",
                "evidence": "",
                "comments": comments,
                "edges": edges,
                "mask": [1, 0, 0, 1 if len(comments) > 1 else 0],
                "label": lbl,
                "dataset_source": "8_Graph_PHEME",
            })

    _write_jsonl(out_dir / "branch4_graph.jsonl", branch4_records)
    print(f"Saved {len(branch4_records):,} samples to {out_dir / 'branch4_graph.jsonl'}")


def merge_and_split_unified(out_dir: Path, seed: int = 42) -> None:
    """Merge the 4 branch JSONL files and perform stratified 70/10/20 split."""
    branch_files = [
        "branch1_content.jsonl",
        "branch2_multimodal.jsonl",
        "branch3_rag.jsonl",
        "branch4_graph.jsonl",
    ]
    all_records: List[Dict] = []
    for bf in branch_files:
        fp = out_dir / bf
        if fp.exists():
            with open(fp, "r", encoding="utf-8") as f:
                lines = [json.loads(line) for line in f]
                all_records.extend(lines)
                print(f"Loaded {bf}: {len(lines):,} samples")

    strat_keys = [f"{r['dataset_source']}_{r['label']}" for r in all_records]
    key_counts = pd.Series(strat_keys).value_counts()
    valid_keys = set(key_counts[key_counts >= 5].index)
    filtered_records = [r for r, k in zip(all_records, strat_keys) if k in valid_keys]
    filtered_keys = [k for k in strat_keys if k in valid_keys]

    train_val_recs, test_recs, tv_keys, _ = train_test_split(
        filtered_records, filtered_keys, test_size=0.20, random_state=seed, stratify=filtered_keys
    )
    train_recs, val_recs, _, _ = train_test_split(
        train_val_recs, tv_keys, test_size=0.125, random_state=seed, stratify=tv_keys
    )

    for split_name, recs in [("train", train_recs), ("val", val_recs), ("test", test_recs)]:
        out_fp = out_dir / f"unified_{split_name}.jsonl"
        _write_jsonl(out_fp, recs)
        print(f"Saved unified_{split_name}.jsonl: {len(recs):,} samples")


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess 8 fake news datasets into unified JSONL splits.")
    parser.add_argument("--input-dir", type=str, default="/kaggle/input", help="Root directory of raw datasets")
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR, help="Output directory for processed JSONL files")
    parser.add_argument("--force", action="store_true", help="Re-run even if unified splits already exist")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    split_files = [args.out_dir / f"unified_{s}.jsonl" for s in ("train", "val", "test")]
    if not args.force and all(p.exists() and p.stat().st_size > 1024 for p in split_files):
        print("Processed unified splits already exist. Use --force to regenerate.")
        return

    build_branch1_and_3(args.input_dir, args.out_dir)
    build_branch2_and_4(args.input_dir, args.out_dir)
    merge_and_split_unified(args.out_dir)


if __name__ == "__main__":
    main()
