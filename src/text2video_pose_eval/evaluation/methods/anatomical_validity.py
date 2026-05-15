import os
import re
import glob
import csv
import json
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Optional

import numpy as np
from PIL import Image

from .clip_alignment import read_video_frames


# ---------------- Config ----------------

@dataclass
class AnatomicalValidityConfig:
    sample_fps: float = 6.0
    video_name: str = "video.mp4"

    # Pose detector backend: currently only "mediapipe_pose" is implemented
    backend: str = "mediapipe_pose"

    # MediaPipe settings (good defaults for videos)
    model_complexity: int = 1
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5

    # If True, only scan example\d+ folders (example12, example102 supported)
    numeric_only: bool = True
    numeric_sort: bool = True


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


def _require_mediapipe():
    """
    Import mediapipe safely and give a clear error if mp.solutions is missing.
    """
    try:
        import mediapipe as mp  # type: ignore
        if not hasattr(mp, "solutions"):
            raise ImportError(
                "Installed mediapipe does not expose mp.solutions. "
                "On Windows, pin to mediapipe==0.10.9."
            )
        return mp
    except Exception as e:
        raise ImportError(
            "mediapipe is required for anatomical validity.\n"
            "Install with: python -m pip install mediapipe==0.10.9\n"
            "If you are on numpy 2.x, also pin: numpy<2"
        ) from e


def _pil_to_rgb_np(img: Image.Image) -> np.ndarray:
    """PIL Image -> RGB uint8 numpy array (H,W,3)."""
    return np.asarray(img.convert("RGB"))


# ---------------- Core eval ----------------

def evaluate_one_example_anatomical(
    example_dir: str,
    results_root: str,
    cfg: Optional[AnatomicalValidityConfig] = None,
) -> Dict[str, Any]:
    cfg = cfg or AnatomicalValidityConfig()

    example_dir = os.path.abspath(example_dir)
    example_name = os.path.basename(os.path.normpath(example_dir))
    out_dir = os.path.join(results_root, example_name)
    os.makedirs(out_dir, exist_ok=True)

    video_path = os.path.join(example_dir, cfg.video_name)
    vid = read_video_frames(video_path, sample_fps=cfg.sample_fps)
    frames = vid["frames"]
    T = len(frames)
    if T == 0:
        raise RuntimeError(f"No frames sampled from {video_path}. Check sample_fps or video path.")

    if cfg.backend != "mediapipe_pose":
        raise ValueError(f"Unsupported backend: {cfg.backend}. Only 'mediapipe_pose' is supported.")

    mp = _require_mediapipe()
    mp_pose = mp.solutions.pose

    # Note: MediaPipe Pose is a single-person model.
    # For this metric, "exactly one skeleton" means "pose landmarks detected".
    detected_one = np.zeros((T,), dtype=np.uint8)  # 1 if skeleton detected, else 0
    visibility_mean = np.full((T,), np.nan, dtype=np.float32)  # optional quality debug

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=int(cfg.model_complexity),
        min_detection_confidence=float(cfg.min_detection_confidence),
        min_tracking_confidence=float(cfg.min_tracking_confidence),
    ) as pose:

        for i, frame in enumerate(frames):
            rgb = _pil_to_rgb_np(frame)
            res = pose.process(rgb)

            if res.pose_landmarks is not None:
                detected_one[i] = 1
                # mean visibility over 33 landmarks (optional debug)
                vis = [lm.visibility for lm in res.pose_landmarks.landmark]
                if len(vis) > 0:
                    visibility_mean[i] = float(np.mean(vis))
            else:
                detected_one[i] = 0

    percent_one = float(np.mean(detected_one) * 100.0)
    num_one = int(np.sum(detected_one))
    num_zero = int(T - num_one)

    # Save per-frame detection flags for debugging
    np.save(os.path.join(out_dir, "anatomical_detected_one.npy"), detected_one)
    np.save(os.path.join(out_dir, "anatomical_visibility_mean.npy"), visibility_mean)

    result = {
        "example_name": example_name,
        "example_dir": example_dir,
        "input_video": video_path,
        "video_meta": {
            "orig_fps": vid["orig_fps"],
            "used_fps": vid["used_fps"],
            "duration_sec": vid["duration_sec"],
            "sampled_frames": T,
            "backend": vid["backend"],
        },
        "config": asdict(cfg),
        "anatomical_validity": {
            "frames_total": T,
            "frames_with_one_skeleton": num_one,
            "frames_with_zero_skeleton": num_zero,
            "percent_frames_one_skeleton": percent_one,
            # optional: average visibility on frames where skeleton exists
            "mean_visibility_when_detected": float(np.nanmean(visibility_mean)),
        },
        "saved": {
            "detected_one_npy": os.path.join(out_dir, "anatomical_detected_one.npy"),
            "visibility_mean_npy": os.path.join(out_dir, "anatomical_visibility_mean.npy"),
        }
    }

    with open(os.path.join(out_dir, "anatomical_validity.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    return result


def evaluate_all_examples_anatomical(
    project_root: str,
    results_root: str = "results",
    cfg: Optional[AnatomicalValidityConfig] = None,
) -> List[Dict[str, Any]]:
    cfg = cfg or AnatomicalValidityConfig()
    project_root = os.path.abspath(project_root)
    results_root_abs = os.path.join(project_root, results_root) if not os.path.isabs(results_root) else results_root
    os.makedirs(results_root_abs, exist_ok=True)

    example_dirs = _scan_example_dirs(
        project_root,
        numeric_only=cfg.numeric_only,
        numeric_sort=cfg.numeric_sort,
    )
    print("[ANAT] found example dirs:", example_dirs)

    summaries: List[Dict[str, Any]] = []
    for d in example_dirs:
        try:
            summaries.append(evaluate_one_example_anatomical(d, results_root_abs, cfg))
        except Exception as e:
            summaries.append({
                "example_name": os.path.basename(os.path.normpath(d)),
                "example_dir": d,
                "error": str(e),
            })

    # CSV summary
    csv_path = os.path.join(results_root_abs, "anatomical_validity_summary.csv")
    fields = [
        "example_name",
        "percent_one_skeleton",
        "frames_total",
        "frames_one",
        "frames_zero",
        "used_fps",
        "sampled_frames",
        "error",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for s in summaries:
            if "error" in s:
                w.writerow({"example_name": s.get("example_name"), "error": s.get("error")})
                continue

            av = s["anatomical_validity"]
            vm = s["video_meta"]

            w.writerow({
                "example_name": s["example_name"],
                "percent_one_skeleton": av["percent_frames_one_skeleton"],
                "frames_total": av["frames_total"],
                "frames_one": av["frames_with_one_skeleton"],
                "frames_zero": av["frames_with_zero_skeleton"],
                "used_fps": vm["used_fps"],
                "sampled_frames": vm["sampled_frames"],
                "error": "",
            })

    print(f"[ANAT] wrote CSV summary: {csv_path}")
    return summaries
