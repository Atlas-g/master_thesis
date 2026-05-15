import os
import re
import glob
import csv
import json
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
from PIL import Image

from .clip_alignment import read_video_frames
from .image_level_similarity import _to_gray01, _ssim_gray


# ---------------- Config ----------------

@dataclass
class PoseOrderingConfig:
    sample_fps: float = 6.0
    pose_names: Tuple[str, str, str] = ("pose1.png", "pose2.png", "pose3.png")
    video_name: str = "video.mp4"

    # If top-2 similarities are within this margin, treat frame as multi-label
    # e.g., pose2 and pose3 can both be valid for a frame.
    ambiguous_margin: float = 0.01

    # Folder scanning
    numeric_only: bool = True     # only "example\d+"
    numeric_sort: bool = True     # example2 before example12


# ---------------- Helpers ----------------

def _scan_example_dirs(project_root: str, glob_pat: str = "example*",
                       numeric_only: bool = True, numeric_sort: bool = True) -> List[str]:
    dirs = [d for d in glob.glob(os.path.join(project_root, glob_pat)) if os.path.isdir(d)]
    if numeric_only:
        dirs = [d for d in dirs if re.match(r"^example\d+$", os.path.basename(os.path.normpath(d)))]
    if numeric_sort:
        def key(d):
            m = re.match(r"^example(\d+)$", os.path.basename(os.path.normpath(d)))
            return int(m.group(1)) if m else 10**18
        dirs.sort(key=key)
    else:
        dirs.sort()
    return dirs


def _first_index_where(mask_1d: np.ndarray) -> Optional[int]:
    idx = np.where(mask_1d)[0]
    return int(idx[0]) if idx.size > 0 else None


# ---------------- Core eval ----------------

def evaluate_one_example_pose_ordering(
    example_dir: str,
    results_root: str,
    cfg: Optional[PoseOrderingConfig] = None,
) -> Dict[str, Any]:
    cfg = cfg or PoseOrderingConfig()

    example_dir = os.path.abspath(example_dir)
    example_name = os.path.basename(os.path.normpath(example_dir))
    out_dir = os.path.join(results_root, example_name)
    os.makedirs(out_dir, exist_ok=True)

    # Load GT pose images
    pose_paths = [os.path.join(example_dir, p) for p in cfg.pose_names]
    poses_pil = [Image.open(p) for p in pose_paths]
    W, H = poses_pil[0].size
    pose_gray = np.stack([_to_gray01(p, (W, H)) for p in poses_pil], axis=0)  # (3,H,W)

    # Read frames
    video_path = os.path.join(example_dir, cfg.video_name)
    vid = read_video_frames(video_path, sample_fps=cfg.sample_fps)
    frames = vid["frames"]
    T = len(frames)
    if T == 0:
        raise RuntimeError(f"No frames sampled from {video_path}. Check sample_fps or video path.")

    frame_gray = np.stack([_to_gray01(f, (W, H)) for f in frames], axis=0)  # (T,H,W)

    # Similarity matrix (T,3): sim[t,k] = SSIM(frame_t, pose_{k+1})
    sim = np.zeros((T, 3), dtype=np.float32)
    for t in range(T):
        for k in range(3):
            sim[t, k] = _ssim_gray(frame_gray[t], pose_gray[k])

    # Multi-label assignment:
    # mask[t,k]=True means pose(k+1) is acceptable for frame t.
    # We always include top-1 pose; also include top-2 pose if close within ambiguous_margin.
    sorted_idx = np.argsort(sim, axis=1)[:, ::-1]  # (T,3) descending
    top1 = sorted_idx[:, 0]
    top2 = sorted_idx[:, 1]
    top1_score = sim[np.arange(T), top1]
    top2_score = sim[np.arange(T), top2]
    ambiguous = (top1_score - top2_score) <= cfg.ambiguous_margin

    mask = np.zeros((T, 3), dtype=bool)
    mask[np.arange(T), top1] = True
    mask[ambiguous, top2[ambiguous]] = True

    # Pose "present" if it appears at least once in the mask
    first1 = _first_index_where(mask[:, 0])
    first2 = _first_index_where(mask[:, 1])
    first3 = _first_index_where(mask[:, 2])

    present = {
        1: first1 is not None,
        2: first2 is not None,
        3: first3 is not None,
    }
    all_present_ok = all(present.values())

    # Ordering: first occurrence must be increasing
    ordering_ok = False
    if all_present_ok:
        ordering_ok = (first1 < first2 < first3)

    overall_ok = bool(all_present_ok and ordering_ok)

    # Counts: number of frames where each pose is acceptable (multi-label counts)
    counts = {
        1: int(np.sum(mask[:, 0])),
        2: int(np.sum(mask[:, 1])),
        3: int(np.sum(mask[:, 2])),
    }

    # Save arrays for debugging
    np.save(os.path.join(out_dir, "pose_order_sim.npy"), sim)
    np.save(os.path.join(out_dir, "pose_order_mask.npy"), mask.astype(np.uint8))

    result = {
        "example_name": example_name,
        "example_dir": example_dir,
        "input_video": video_path,
        "pose_paths": pose_paths,
        "video_meta": {
            "orig_fps": vid["orig_fps"],
            "used_fps": vid["used_fps"],
            "duration_sec": vid["duration_sec"],
            "sampled_frames": T,
            "backend": vid["backend"],
        },
        "config": asdict(cfg),
        "pose_ordering": {
            "counts": counts,
            "present": present,
            "first_index": {"pose1": first1, "pose2": first2, "pose3": first3},
            "ordering_ok": ordering_ok,
            "overall_ok": overall_ok,
            "ambiguous_margin": cfg.ambiguous_margin,
        },
        "saved": {
            "sim_npy": os.path.join(out_dir, "pose_order_sim.npy"),
            "mask_npy": os.path.join(out_dir, "pose_order_mask.npy"),
        }
    }

    with open(os.path.join(out_dir, "pose_ordering.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    return result


def evaluate_all_examples_pose_ordering(
    project_root: str,
    results_root: str = "results",
    cfg: Optional[PoseOrderingConfig] = None,
) -> List[Dict[str, Any]]:
    cfg = cfg or PoseOrderingConfig()
    project_root = os.path.abspath(project_root)
    results_root_abs = os.path.join(project_root, results_root) if not os.path.isabs(results_root) else results_root
    os.makedirs(results_root_abs, exist_ok=True)

    example_dirs = _scan_example_dirs(
        project_root,
        numeric_only=cfg.numeric_only,
        numeric_sort=cfg.numeric_sort,
    )
    print("[ORDER] found example dirs:", example_dirs)

    summaries: List[Dict[str, Any]] = []
    for d in example_dirs:
        try:
            summaries.append(evaluate_one_example_pose_ordering(d, results_root_abs, cfg))
        except Exception as e:
            summaries.append({
                "example_name": os.path.basename(os.path.normpath(d)),
                "example_dir": d,
                "error": str(e),
            })

    # CSV summary
    csv_path = os.path.join(results_root_abs, "pose_ordering_summary.csv")
    fields = [
        "example_name",
        "count_pose1", "count_pose2", "count_pose3",
        "first_pose1", "first_pose2", "first_pose3",
        "ordering_ok", "overall_ok",
        "used_fps", "sampled_frames",
        "error",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for s in summaries:
            if "error" in s:
                w.writerow({"example_name": s.get("example_name"), "error": s.get("error")})
                continue

            po = s["pose_ordering"]
            vm = s["video_meta"]
            counts = po["counts"]
            fi = po["first_index"]

            w.writerow({
                "example_name": s["example_name"],
                "count_pose1": counts[1],
                "count_pose2": counts[2],
                "count_pose3": counts[3],
                "first_pose1": fi["pose1"],
                "first_pose2": fi["pose2"],
                "first_pose3": fi["pose3"],
                "ordering_ok": po["ordering_ok"],
                "overall_ok": po["overall_ok"],
                "used_fps": vm["used_fps"],
                "sampled_frames": vm["sampled_frames"],
                "error": "",
            })

    print(f"[ORDER] wrote CSV summary: {csv_path}")
    return summaries