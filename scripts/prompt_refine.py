# refine_prompts.py
# Rule-based prompt refinement using evaluation summary CSVs.
# Saves refined prompt as: evaluation/exampleX/refined_text.txt

import os
import re
import argparse
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd


# -----------------------------
# Config / thresholds
# -----------------------------

@dataclass
class Thresholds:
    # Anatomical validity
    min_one_person_percent: float = 95.0  # percent_one_skeleton (or similar) must be >= this

    # Pose ordering
    require_ordering_true: bool = True

    # CLIP alignment
    clip_low_mode: str = "zscore"  # "fixed" or "zscore"
    clip_fixed_low: float = 0.28   # only used if clip_low_mode == "fixed"
    clip_z_low: float = -1.0       # flag if zscore <= this (mean/std over all examples in csv)

    # Image similarity per pose
    img_low_mode: str = "zscore"   # "fixed" or "zscore"
    img_fixed_low: float = 0.12
    img_z_low: float = -1.0

    # Temporal smoothness
    spike_ratio_high: float = 0.05         # if spike_ratio > this => add smoothness constraint
    max_acc_high: float = 150.0            # if max_acc > this => add smoothness constraint
    temporal_low_mode: str = "zscore"      # "fixed" or "zscore"
    smoothness_fixed_low: float = 0.25     # if smoothness < this => add smoothness constraint
    smoothness_z_low: float = -1.0


# -----------------------------
# Utility: load CSV safely
# -----------------------------

def _read_csv_if_exists(path: str) -> Optional[pd.DataFrame]:
    if not os.path.exists(path):
        return None
    try:
        return pd.read_csv(path)
    except Exception as e:
        print(f"[WARN] Failed reading {path}: {e}")
        return None


def _normalize_example_id(x: str) -> str:
    return str(x).strip()


def _find_example_key(df: pd.DataFrame) -> str:
    for c in df.columns:
        if "example" in c.lower():
            return c
    return df.columns[0]


def _pick_first_existing_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    cols = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols:
            return cols[cand.lower()]
    for cand in candidates:
        for c in df.columns:
            if cand.lower() in c.lower():
                return c
    return None


def _zscore_flag(value: float, series: pd.Series, z_thresh: float) -> bool:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) < 2 or pd.isna(value):
        return False
    mu = float(s.mean())
    sd = float(s.std(ddof=0)) if float(s.std(ddof=0)) > 1e-9 else 0.0
    if sd == 0.0:
        return False
    z = (value - mu) / sd
    return z <= z_thresh


# -----------------------------
# Prompt parsing / rewriting
# -----------------------------

def split_into_pose_blocks(prompt: str) -> List[str]:
    text = prompt.strip()

    blocks = [b.strip() for b in re.split(r"\n\s*\n+", text) if b.strip()]
    if len(blocks) >= 3:
        return blocks

    if re.search(r"\bpose\s*1\b", text, flags=re.I):
        parts = re.split(r"(?i)\bpose\s*(?=[123])", text)
        joined = [p.strip() for p in parts if p.strip()]
        if len(joined) >= 3:
            return joined

    sents = re.split(r"(?<=[\.\!\?])\s+", text)
    sents = [s.strip() for s in sents if s.strip()]
    if len(sents) <= 3:
        return [text]

    n = len(sents)
    a = n // 3
    b = 2 * n // 3
    return [
        " ".join(sents[:a]).strip(),
        " ".join(sents[a:b]).strip(),
        " ".join(sents[b:]).strip(),
    ]


def inject_pose_emphasis(block: str, pose_idx: int) -> str:
    prefix = (
        f"IMPORTANT (Pose {pose_idx} must be clearly and accurately shown): "
        "match all described limb directions (left/right), bends, contacts (on ground/in air), "
        "and body orientation exactly; do not improvise or simplify.\n"
    )
    return prefix + block.strip()


def append_global_constraints(prompt: str, constraints: List[str]) -> str:
    if not constraints:
        return prompt.strip() + "\n"
    tail = "\n\nAdditional constraints (auto-refined from evaluation feedback):\n"
    for c in constraints:
        tail += f"- {c.strip()}\n"
    return prompt.strip() + tail


# -----------------------------
# Rule engine
# -----------------------------

def refine_prompt_for_example(
    example_id: str,
    original_prompt: str,
    rows: Dict[str, Dict],
    stats: Dict[str, pd.Series],
    th: Thresholds,
) -> Tuple[str, List[str]]:
    constraints: List[str] = []

    # ---- Anatomical validity ----
    anat = rows.get("anatomical", {})
    anat_percent_col = None
    if anat:
        anat_percent_col = _pick_first_existing_col(
            pd.DataFrame([anat]),
            candidates=[
                "percent_one_person",
                "percent_one_skeleton",
                "percent",
                "percent_frames",
            ],
        )
    anat_percent = float(anat.get(anat_percent_col, float("nan"))) if anat_percent_col else float("nan")
    if (not pd.isna(anat_percent)) and (anat_percent < th.min_one_person_percent):
        constraints.append(
            "Show exactly ONE human subject for the entire video; no additional people, reflections, duplicates, "
            "extra limbs, or ghost bodies."
        )
        constraints.append(
            "Maintain consistent identity and body proportions across all frames; avoid warped anatomy."
        )

    # ---- Pose ordering ----
    ordering = rows.get("ordering", {})
    ordering_col = None
    if ordering:
        ordering_col = _pick_first_existing_col(
            pd.DataFrame([ordering]),
            candidates=["ordering", "ordering_ok", "ordering_overall", "order_ok", "overall"],
        )
    ordering_ok = None
    if ordering_col:
        v = ordering.get(ordering_col, None)
        if isinstance(v, str):
            ordering_ok = v.strip().lower() in ("true", "1", "yes")
        elif v is not None and not pd.isna(v):
            ordering_ok = bool(v)

    if th.require_ordering_true and (ordering_ok is False):
        constraints.append("Follow the exact sequence of poses: Pose 1 → Pose 2 → Pose 3 (no reordering, no skipping).")
        constraints.append("Each pose must be held clearly before transitioning; do not blend poses ambiguously.")
        constraints.append("Total duration is exactly 5 seconds; allocate ~1.6 seconds per pose with smooth transitions.")

    # ---- CLIP text-video alignment ----
    clip = rows.get("clip", {})
    clip_mean_col = None
    if clip:
        clip_mean_col = _pick_first_existing_col(
            pd.DataFrame([clip]),
            candidates=["global_mean", "mean", "clip_mean", "global_m"],
        )
    clip_mean = float(clip.get(clip_mean_col, float("nan"))) if clip_mean_col else float("nan")

    clip_low = False
    if not pd.isna(clip_mean):
        if th.clip_low_mode == "fixed":
            clip_low = clip_mean < th.clip_fixed_low
        else:
            clip_low = _zscore_flag(clip_mean, stats.get("clip_global_mean", pd.Series(dtype=float)), th.clip_z_low)

    if clip_low:
        constraints.append(
            "Strictly follow the prompt semantics; do not introduce extra actions, props, camera cuts, or alternative interpretations."
        )
        constraints.append(
            "Keep the subject centered and fully visible so the described pose details are clearly observable."
        )

    # ---- Image similarity per pose (pose-level emphasis) ----
    img = rows.get("image", {})
    pose_cols: Dict[str, Optional[str]] = {}
    if img:
        dfimg = pd.DataFrame([img])
        pose_cols["pose1"] = _pick_first_existing_col(dfimg, ["pose1_rep", "pose1", "pose1_similarity"])
        pose_cols["pose2"] = _pick_first_existing_col(dfimg, ["pose2_rep", "pose2", "pose2_similarity"])
        pose_cols["pose3"] = _pick_first_existing_col(dfimg, ["pose3_rep", "pose3", "pose3_similarity"])

    pose_scores: Dict[str, float] = {}
    for k, col in pose_cols.items():
        if col and (col in img):
            try:
                pose_scores[k] = float(img[col])
            except Exception:
                pass

    pose_low = {"pose1": False, "pose2": False, "pose3": False}
    for pk in ["pose1", "pose2", "pose3"]:
        if pk not in pose_scores or pd.isna(pose_scores[pk]):
            continue
        if th.img_low_mode == "fixed":
            pose_low[pk] = pose_scores[pk] < th.img_fixed_low
        else:
            series_key = f"img_{pk}"
            pose_low[pk] = _zscore_flag(
                pose_scores[pk],
                stats.get(series_key, pd.Series(dtype=float)),
                th.img_z_low,
            )

    # ---- Temporal smoothness ----
    temp = rows.get("temporal", {})
    spike_ratio_col = None
    max_acc_col = None
    smoothness_col = None
    if temp:
        dft = pd.DataFrame([temp])
        spike_ratio_col = _pick_first_existing_col(dft, ["spike_ratio", "spike_r", "ratio"])
        max_acc_col = _pick_first_existing_col(dft, ["max_acc", "max_a"])
        smoothness_col = _pick_first_existing_col(dft, ["smoothness", "smooth"])

    spike_ratio = float(temp.get(spike_ratio_col, float("nan"))) if spike_ratio_col else float("nan")
    max_acc = float(temp.get(max_acc_col, float("nan"))) if max_acc_col else float("nan")
    smoothness = float(temp.get(smoothness_col, float("nan"))) if smoothness_col else float("nan")

    temporal_bad = False
    if (not pd.isna(spike_ratio)) and spike_ratio > th.spike_ratio_high:
        temporal_bad = True
    if (not pd.isna(max_acc)) and max_acc > th.max_acc_high:
        temporal_bad = True
    if not pd.isna(smoothness):
        if th.temporal_low_mode == "fixed":
            temporal_bad = temporal_bad or (smoothness < th.smoothness_fixed_low)
        else:
            temporal_bad = temporal_bad or _zscore_flag(
                smoothness,
                stats.get("temporal_smoothness", pd.Series(dtype=float)),
                th.smoothness_z_low,
            )

    if temporal_bad:
        constraints.append(
            "Transitions must be physically natural and continuous: no sudden jumps, teleportation, jitter, or abrupt limb snapping."
        )
        constraints.append(
            "Keep motion smooth and consistent speed; avoid quick camera motion or sudden viewpoint changes."
        )

    # ---- Apply pose-level emphasis to the prompt text ----
    blocks = split_into_pose_blocks(original_prompt)
    if len(blocks) >= 3:
        if pose_low["pose1"]:
            blocks[0] = inject_pose_emphasis(blocks[0], 1)
        if pose_low["pose2"]:
            blocks[1] = inject_pose_emphasis(blocks[1], 2)
        if pose_low["pose3"]:
            blocks[2] = inject_pose_emphasis(blocks[2], 3)

        refined_core = "\n\n".join(blocks)
    else:
        refined_core = original_prompt.strip()

    refined = append_global_constraints(refined_core, constraints)
    return refined, constraints


# -----------------------------
# Main
# -----------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Refine prompts using evaluation summary CSVs.")
    parser.add_argument("--examples-dir", default="data/examples", help="Folder containing example*/ directories.")
    parser.add_argument("--results-dir", default="results", help="Folder containing summary CSV files.")
    parser.add_argument("--target-example", default=None, help='Process only one example, such as "example1".')
    parser.add_argument("--no-overwrite", action="store_true", help="Skip examples that already have refined_text.txt.")
    return parser.parse_args()


def main():
    args = parse_args()
    eval_root = os.path.abspath(args.examples_dir)
    results_dir = os.path.abspath(args.results_dir)

    overwrite = not args.no_overwrite
    target_example = args.target_example

    if not os.path.isdir(eval_root):
        raise FileNotFoundError(f"[ERROR] evaluation folder not found: {eval_root}")
    if not os.path.isdir(results_dir):
        raise FileNotFoundError(f"[ERROR] results folder not found: {results_dir}")

    # CSVs live under evaluation/results/
    csv_anat = os.path.join(results_dir, "anatomical_validity_summary.csv")
    csv_clip = os.path.join(results_dir, "clip_summary.csv")
    csv_img  = os.path.join(results_dir, "image_similarity_summary.csv")
    csv_ord  = os.path.join(results_dir, "pose_ordering_summary.csv")
    csv_tmp  = os.path.join(results_dir, "temporal_summary.csv")

    df_anat = _read_csv_if_exists(csv_anat)
    df_clip = _read_csv_if_exists(csv_clip)
    df_img  = _read_csv_if_exists(csv_img)
    df_ord  = _read_csv_if_exists(csv_ord)
    df_tmp  = _read_csv_if_exists(csv_tmp)

    # Build row lookup per example
    lookups: Dict[str, Dict[str, Dict]] = {}

    def build_lookup(df: Optional[pd.DataFrame], metric_name: str) -> None:
        if df is None or df.empty:
            lookups[metric_name] = {}
            return
        key = _find_example_key(df)
        tmp = df.copy()
        tmp[key] = tmp[key].apply(_normalize_example_id)
        lookups[metric_name] = {r[key]: r.to_dict() for _, r in tmp.iterrows()}

    build_lookup(df_anat, "anatomical")
    build_lookup(df_clip, "clip")
    build_lookup(df_img,  "image")
    build_lookup(df_ord,  "ordering")
    build_lookup(df_tmp,  "temporal")

    # Global stats series for z-score modes
    stats: Dict[str, pd.Series] = {}

    if df_clip is not None and not df_clip.empty:
        col = _pick_first_existing_col(df_clip, ["global_mean", "mean", "clip_mean", "global_m"])
        if col:
            stats["clip_global_mean"] = pd.to_numeric(df_clip[col], errors="coerce")

    if df_img is not None and not df_img.empty:
        col1 = _pick_first_existing_col(df_img, ["pose1_rep", "pose1", "pose1_similarity"])
        col2 = _pick_first_existing_col(df_img, ["pose2_rep", "pose2", "pose2_similarity"])
        col3 = _pick_first_existing_col(df_img, ["pose3_rep", "pose3", "pose3_similarity"])
        if col1: stats["img_pose1"] = pd.to_numeric(df_img[col1], errors="coerce")
        if col2: stats["img_pose2"] = pd.to_numeric(df_img[col2], errors="coerce")
        if col3: stats["img_pose3"] = pd.to_numeric(df_img[col3], errors="coerce")

    if df_tmp is not None and not df_tmp.empty:
        col = _pick_first_existing_col(df_tmp, ["smoothness", "smooth"])
        if col:
            stats["temporal_smoothness"] = pd.to_numeric(df_tmp[col], errors="coerce")

    th = Thresholds()

    # Discover example folders robustly
    example_dirs: List[str] = []
    for entry in os.scandir(eval_root):
        if not entry.is_dir():
            continue
        name = entry.name.strip()
        lname = name.lower()
        if not lname.startswith("example"):
            continue
        if target_example and name != target_example:
            continue
        example_dirs.append(entry.path)

    if not example_dirs:
        found_dirs = [e.name for e in os.scandir(eval_root) if e.is_dir()]
        print(f"[ERROR] No example folders found under: {eval_root}")
        print(f"[DEBUG] Directories present: {found_dirs}")
        return

    # Process
    for ex_dir in sorted(example_dirs, key=lambda p: (len(os.path.basename(p)), os.path.basename(p).lower())):
        ex_id = os.path.basename(ex_dir)
        src_txt = os.path.join(ex_dir, "modified_text.txt")
        out_txt = os.path.join(ex_dir, "refined_text.txt")

        if not os.path.exists(src_txt):
            print(f"[SKIP] {ex_id}: missing modified_text.txt")
            continue
        if os.path.exists(out_txt) and not overwrite:
            print(f"[SKIP] {ex_id}: refined_text.txt exists (overwrite disabled)")
            continue

        with open(src_txt, "r", encoding="utf-8") as f:
            original = f.read()

        rows = {
            "anatomical": lookups.get("anatomical", {}).get(ex_id, {}),
            "clip":       lookups.get("clip", {}).get(ex_id, {}),
            "image":      lookups.get("image", {}).get(ex_id, {}),
            "ordering":   lookups.get("ordering", {}).get(ex_id, {}),
            "temporal":   lookups.get("temporal", {}).get(ex_id, {}),
        }

        refined, fired = refine_prompt_for_example(ex_id, original, rows, stats, th)

        with open(out_txt, "w", encoding="utf-8") as f:
            f.write(refined)

        print(f"[OK] {ex_id}: wrote refined_text.txt ({len(fired)} constraints added)")

    print("[DONE]")


if __name__ == "__main__":
    main()
