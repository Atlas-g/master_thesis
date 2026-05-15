import os
import re
import glob
import csv
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
from PIL import Image

# Reuse your video reading utility (from CLIP module)
from .clip_alignment import read_video_frames


# ---------- SSIM implementation ----------
def _ssim_gray(a: np.ndarray, b: np.ndarray) -> float:
    """
    Compute SSIM for two grayscale images (H,W) in [0,1].
    Uses skimage if available; otherwise uses a simple global SSIM (no window).
    """
    try:
        from skimage.metrics import structural_similarity as ssim  # type: ignore
        return float(ssim(a, b, data_range=1.0))
    except Exception:
        a = a.astype(np.float64)
        b = b.astype(np.float64)
        mu_a = a.mean()
        mu_b = b.mean()
        var_a = a.var()
        var_b = b.var()
        cov = ((a - mu_a) * (b - mu_b)).mean()

        c1 = (0.01 ** 2)
        c2 = (0.03 ** 2)

        num = (2 * mu_a * mu_b + c1) * (2 * cov + c2)
        den = (mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2)
        return float(num / (den + 1e-12))


def _to_gray01(img: Image.Image, size: Tuple[int, int]) -> np.ndarray:
    """PIL -> grayscale float32 array in [0,1] resized to size (W,H)."""
    im = img.convert("L").resize(size, Image.BILINEAR)
    arr = np.asarray(im).astype(np.float32) / 255.0
    return arr


@dataclass
class ImageSimilarityRefinedConfig:
    sample_fps: float = 6.0
    pose_names: Tuple[str, str, str] = ("pose1.png", "pose2.png", "pose3.png")
    video_name: str = "new_video.mp4"   # refined default

    rep_strategy: str = "max"
    numeric_only: bool = True
    numeric_sort: bool = True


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


def evaluate_one_example_image_similarity_refined(
    example_dir: str,
    results_root: str,
    cfg: Optional[ImageSimilarityRefinedConfig] = None,
) -> Dict[str, Any]:
    cfg = cfg or ImageSimilarityRefinedConfig()

    example_dir = os.path.abspath(example_dir)
    example_name = os.path.basename(os.path.normpath(example_dir))
    out_dir = os.path.join(results_root, example_name)
    os.makedirs(out_dir, exist_ok=True)

    # Load pose images
    pose_paths = [os.path.join(example_dir, p) for p in cfg.pose_names]
    poses_pil = [Image.open(p) for p in pose_paths]
    W, H = poses_pil[0].size
    pose_gray = np.stack([_to_gray01(p, (W, H)) for p in poses_pil], axis=0)  # (3,H,W)

    # Read sampled frames from refined video
    video_path = os.path.join(example_dir, cfg.video_name)
    vid = read_video_frames(video_path, sample_fps=cfg.sample_fps)
    frames = vid["frames"]

    frame_gray = np.stack([_to_gray01(f, (W, H)) for f in frames], axis=0)  # (T,H,W)
    T = frame_gray.shape[0]

    ssim_mat = np.zeros((T, 3), dtype=np.float32)
    for t in range(T):
        for k in range(3):
            ssim_mat[t, k] = _ssim_gray(frame_gray[t], pose_gray[k])

    rep_idx = np.argmax(ssim_mat, axis=0)  # (3,)
    rep_scores = ssim_mat[rep_idx, np.arange(3)]

    # NOTE (refined): NO artifacts saved (no npy, no rep_frame png, no json)
    result = {
        "example_name": example_name,
        "example_dir": example_dir,
        "input_video": video_path,
        "pose_paths": pose_paths,
        "video_meta": {
            "orig_fps": vid["orig_fps"],
            "used_fps": vid["used_fps"],
            "duration_sec": vid["duration_sec"],
            "sampled_frames": len(frames),
            "backend": vid["backend"],
        },
        "config": asdict(cfg),
        "ssim": {
            "rep_indices": rep_idx.tolist(),
            "rep_scores": rep_scores.tolist(),
        },
    }
    return result


def evaluate_all_examples_image_similarity_refined(
    project_root: str,
    results_root: str = "results",
    cfg: Optional[ImageSimilarityRefinedConfig] = None,
) -> List[Dict[str, Any]]:
    cfg = cfg or ImageSimilarityRefinedConfig()
    project_root = os.path.abspath(project_root)
    results_root_abs = os.path.join(project_root, results_root) if not os.path.isabs(results_root) else results_root
    os.makedirs(results_root_abs, exist_ok=True)

    example_dirs = _scan_example_dirs(
        project_root,
        numeric_only=cfg.numeric_only,
        numeric_sort=cfg.numeric_sort,
    )
    print("[SSIM-REFINED] found example dirs:", example_dirs)

    summaries: List[Dict[str, Any]] = []
    for d in example_dirs:
        try:
            summaries.append(evaluate_one_example_image_similarity_refined(d, results_root_abs, cfg))
        except Exception as e:
            summaries.append({
                "example_name": os.path.basename(os.path.normpath(d)),
                "example_dir": d,
                "error": str(e),
            })

    # Write refined CSV summary
    csv_path = os.path.join(results_root_abs, "image_similarity_summary_refined.csv")
    fields = [
        "example_name",
        "pose1_rep_ssim", "pose2_rep_ssim", "pose3_rep_ssim",
        "sampled_frames", "used_fps",
        "error",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for s in summaries:
            if "error" in s:
                w.writerow({"example_name": s.get("example_name"), "error": s.get("error")})
                continue
            sm = s["ssim"]
            vm = s["video_meta"]
            w.writerow({
                "example_name": s["example_name"],
                "pose1_rep_ssim": sm["rep_scores"][0],
                "pose2_rep_ssim": sm["rep_scores"][1],
                "pose3_rep_ssim": sm["rep_scores"][2],
                "sampled_frames": vm["sampled_frames"],
                "used_fps": vm["used_fps"],
                "error": "",
            })
    print(f"[SSIM-REFINED] wrote CSV summary: {csv_path}")

    return summaries
