import os
import json
from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional, List
import glob
import glob
import re
import csv



import numpy as np
from PIL import Image

# We reuse your existing video reader from clip_alignment.py
# (assumes it's in the same package)
from .clip_alignment import read_video_frames


@dataclass
class TemporalSmoothnessConfig:
    # frame sampling for smoothness (usually higher than CLIP)
    sample_fps: Optional[float] = 15.0

    # mediapipe settings
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5

    # ignore joints with visibility below this threshold
    visibility_threshold: float = 0.5

    # spike threshold (in "acceleration magnitude" units)
    # if None, we compute spikes as > (mean + 2*std)
    spike_threshold: Optional[float] = None

    # smoothing score mapping:
    # score = 1 / (1 + mean_acc)  -> in (0,1], higher better
    # (simple & monotonic; good for comparisons)
    score_eps: float = 1e-8


def _require_mediapipe():
    try:
        import mediapipe as mp  # type: ignore
        return mp
    except Exception as e:
        raise ImportError(
            "mediapipe is required for joint-based temporal smoothness.\n"
            "Install with: python -m pip install mediapipe"
        ) from e


def _pil_to_rgb_np(img: Image.Image) -> np.ndarray:
    # mediapipe expects RGB uint8
    return np.array(img.convert("RGB"), dtype=np.uint8)


def extract_mediapipe_pose_keypoints(
    frames: List[Image.Image],
    cfg: TemporalSmoothnessConfig,
) -> Dict[str, Any]:
    """
    Returns:
      keypoints: (T, J, 2) in normalized image coords [0,1]
      visibility: (T, J)
      valid: (T,) boolean (at least some joints detected)
      joint_names: list length J
    """
    mp = _require_mediapipe()
    mp_pose = mp.solutions.pose

    # Mediapipe Pose has 33 landmarks
    joint_names = [lm.name for lm in mp_pose.PoseLandmark]
    J = len(joint_names)
    T = len(frames)

    keypoints = np.full((T, J, 2), np.nan, dtype=np.float32)
    visibility = np.zeros((T, J), dtype=np.float32)
    valid = np.zeros((T,), dtype=bool)

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        smooth_landmarks=True,
        min_detection_confidence=cfg.min_detection_confidence,
        min_tracking_confidence=cfg.min_tracking_confidence,
    ) as pose:
        for t, frame in enumerate(frames):
            img = _pil_to_rgb_np(frame)
            res = pose.process(img)

            if res.pose_landmarks is None:
                continue

            lm = res.pose_landmarks.landmark
            # normalized coords
            for j in range(J):
                keypoints[t, j, 0] = lm[j].x
                keypoints[t, j, 1] = lm[j].y
                visibility[t, j] = lm[j].visibility

            # valid if any joint has decent visibility
            valid[t] = np.any(visibility[t] >= cfg.visibility_threshold)

    return {
        "keypoints": keypoints,
        "visibility": visibility,
        "valid": valid,
        "joint_names": joint_names,
    }


def compute_velocity_acceleration(
    keypoints: np.ndarray,
    visibility: np.ndarray,
    dt: float,
    visibility_threshold: float,
) -> Dict[str, Any]:
    """
    keypoints: (T,J,2) normalized coords, may contain NaN
    visibility: (T,J)
    dt: seconds between frames

    Returns:
      v: (T-1,J,2)
      a: (T-2,J,2)
      v_mag: (T-1,J)
      a_mag: (T-2,J)
      valid_v: (T-1,J) bool
      valid_a: (T-2,J) bool
    """
    T, J, _ = keypoints.shape
    if T < 3:
        raise ValueError(f"Need at least 3 frames for acceleration, got {T}.")

    # valid keypoint if visible enough and not NaN
    kp_valid = (visibility >= visibility_threshold) & np.isfinite(keypoints).all(axis=-1)  # (T,J)

    # velocity between t and t+1 requires both endpoints valid
    v = (keypoints[1:] - keypoints[:-1]) / max(dt, 1e-12)  # (T-1,J,2)
    valid_v = kp_valid[1:] & kp_valid[:-1]                 # (T-1,J)

    # acceleration between v_t and v_{t+1} requires both velocities valid
    a = (v[1:] - v[:-1]) / max(dt, 1e-12)                  # (T-2,J,2)
    valid_a = valid_v[1:] & valid_v[:-1]                   # (T-2,J)

    v_mag = np.linalg.norm(v, axis=-1)  # (T-1,J)
    a_mag = np.linalg.norm(a, axis=-1)  # (T-2,J)

    # mask invalid entries with NaN for clean stats
    v_mag_masked = v_mag.astype(np.float32)
    a_mag_masked = a_mag.astype(np.float32)
    v_mag_masked[~valid_v] = np.nan
    a_mag_masked[~valid_a] = np.nan

    return {
        "v": v,
        "a": a,
        "v_mag": v_mag_masked,
        "a_mag": a_mag_masked,
        "valid_v": valid_v,
        "valid_a": valid_a,
    }


def summarize_smoothness(a_mag: np.ndarray, cfg: TemporalSmoothnessConfig) -> Dict[str, Any]:
    """
    a_mag: (T-2,J) with NaNs for invalid
    """
    flat = a_mag.reshape(-1)
    flat = flat[np.isfinite(flat)]
    if flat.size == 0:
        return {
            "mean_acc": None,
            "std_acc": None,
            "max_acc": None,
            "spike_threshold": None,
            "spike_ratio": None,
            "smoothness_score": None,
            "note": "No valid joints/frames for acceleration statistics.",
        }

    mean_acc = float(np.mean(flat))
    std_acc = float(np.std(flat))
    max_acc = float(np.max(flat))

    thr = cfg.spike_threshold
    if thr is None:
        thr = mean_acc + 2.0 * std_acc

    spike_ratio = float(np.mean(flat > thr))

    # Higher is better: inverse mapping
    smoothness_score = float(1.0 / (1.0 + mean_acc + cfg.score_eps))

    return {
        "mean_acc": mean_acc,
        "std_acc": std_acc,
        "max_acc": max_acc,
        "spike_threshold": float(thr),
        "spike_ratio": spike_ratio,
        "smoothness_score": smoothness_score,
    }


def evaluate_one_example_temporal(
    example_dir: str,
    results_root: str,
    video_name: str = "video.mp4",
    cfg: Optional[TemporalSmoothnessConfig] = None,
) -> Dict[str, Any]:
    """
    Reads example_dir/video.mp4, computes joint-based temporal smoothness,
    and writes outputs to results_root/<example_name>/.
    """
    cfg = cfg or TemporalSmoothnessConfig()

    example_dir = os.path.normpath(example_dir)
    example_name = os.path.basename(example_dir.rstrip(os.sep))
    out_dir = os.path.join(results_root, example_name)
    os.makedirs(out_dir, exist_ok=True)

    video_path = os.path.join(example_dir, video_name)
    vid = read_video_frames(video_path, sample_fps=cfg.sample_fps)
    frames = vid["frames"]

    # dt based on used_fps
    used_fps = float(vid["used_fps"])
    dt = 1.0 / used_fps if used_fps > 0 else 1.0

    # keypoints
    kp_res = extract_mediapipe_pose_keypoints(frames, cfg)
    keypoints = kp_res["keypoints"]
    visibility = kp_res["visibility"]

    # v/a
    va = compute_velocity_acceleration(keypoints, visibility, dt, cfg.visibility_threshold)
    summary = summarize_smoothness(va["a_mag"], cfg)

    # save arrays for debugging / plotting
    np.save(os.path.join(out_dir, "temporal_keypoints.npy"), keypoints)
    np.save(os.path.join(out_dir, "temporal_visibility.npy"), visibility)
    np.save(os.path.join(out_dir, "temporal_v_mag.npy"), va["v_mag"])
    np.save(os.path.join(out_dir, "temporal_a_mag.npy"), va["a_mag"])

    result = {
        "example_name": example_name,
        "example_dir": example_dir,
        "input_video": video_path,
        "video_meta": {
            "orig_fps": vid["orig_fps"],
            "used_fps": vid["used_fps"],
            "total_frames": vid["total_frames"],
            "duration_sec": vid["duration_sec"],
            "sampled_frames": len(frames),
            "backend": vid["backend"],
        },
        "config": asdict(cfg),
        "pose_backend": "mediapipe_pose",
        "joint_count": int(keypoints.shape[1]),
        "smoothness": summary,
        "saved": {
            "keypoints_npy": os.path.join(out_dir, "temporal_keypoints.npy"),
            "visibility_npy": os.path.join(out_dir, "temporal_visibility.npy"),
            "v_mag_npy": os.path.join(out_dir, "temporal_v_mag.npy"),
            "a_mag_npy": os.path.join(out_dir, "temporal_a_mag.npy"),
        },
    }

    out_json = os.path.join(out_dir, "temporal_smoothness.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    return result
def _scan_example_dirs(project_root: str, example_glob: str = "example*") -> List[str]:
    """
    Returns absolute paths to example directories under project_root.
    Supports example12, example102, etc.
    Filters to directories only.
    """
    pattern = os.path.join(project_root, example_glob)
    dirs = [d for d in glob.glob(pattern) if os.path.isdir(d)]
    dirs.sort()  # lexicographic; optional numeric sort below
    return dirs


def _numeric_example_sort_key(path: str):
    """
    Sorts example2 before example12 (numeric-aware).
    If no number, falls back to name.
    """
    name = os.path.basename(os.path.normpath(path))
    m = re.match(r"^example(\d+)$", name)
    if m:
        return (0, int(m.group(1)))
    return (1, name)


def evaluate_all_examples_temporal(
    project_root: str,
    results_root: str = "results",
    example_glob: str = "example*",
    video_name: str = "video.mp4",
    cfg=None,
    numeric_sort: bool = True,
    numeric_only: bool = False,
) -> List[Dict[str, Any]]:
    """
    Auto-scan example* folders (supports example12, example102) and evaluate temporal smoothness.
    Writes results to results/<example_name>/temporal_smoothness.json
    """
    project_root = os.path.abspath(project_root)
    results_root_abs = os.path.join(project_root, results_root) if not os.path.isabs(results_root) else results_root
    os.makedirs(results_root_abs, exist_ok=True)

    example_dirs = _scan_example_dirs(project_root, example_glob=example_glob)

    if numeric_only:
        example_dirs = [d for d in example_dirs if re.match(r"^example\d+$", os.path.basename(os.path.normpath(d)))]

    if numeric_sort:
        example_dirs.sort(key=_numeric_example_sort_key)

    print("[TS] found example dirs:", example_dirs)

    summaries = []
    for ex_dir in example_dirs:
        try:
            res = evaluate_one_example_temporal(
                example_dir=ex_dir,
                results_root=results_root_abs,
                video_name=video_name,
                cfg=cfg,
            )
            summaries.append(res)
        except Exception as e:
            # fail-soft (like many eval pipelines)
            summaries.append({
                "example_name": os.path.basename(os.path.normpath(ex_dir)),
                "example_dir": ex_dir,
                "error": str(e),
            })
    csv_path = os.path.join(results_root_abs, "temporal_summary.csv")

    fieldnames = [
        "example_name",
        "mean_acc",
        "std_acc",
        "max_acc",
        "spike_threshold",
        "spike_ratio",
        "smoothness_score",
        "sampled_frames",
        "used_fps",
        "backend",
        "error",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()

        for s in summaries:
            # if this example failed, we store error and leave others blank
            if "error" in s:
                w.writerow({
                    "example_name": s.get("example_name"),
                    "error": s.get("error"),
                })
                continue

            sm = s.get("smoothness", {}) or {}
            vm = s.get("video_meta", {}) or {}

            w.writerow({
                "example_name": s.get("example_name"),
                "mean_acc": sm.get("mean_acc"),
                "std_acc": sm.get("std_acc"),
                "max_acc": sm.get("max_acc"),
                "spike_threshold": sm.get("spike_threshold"),
                "spike_ratio": sm.get("spike_ratio"),
                "smoothness_score": sm.get("smoothness_score"),
                "sampled_frames": vm.get("sampled_frames"),
                "used_fps": vm.get("used_fps"),
                "backend": vm.get("backend"),
                "error": "",
            })

    print(f"[TS] wrote CSV summary: {csv_path}")
    return summaries