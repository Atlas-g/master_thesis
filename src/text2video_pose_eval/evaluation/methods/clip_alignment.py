import os
os.environ.setdefault("HF_HOME", os.path.join(os.getcwd(), ".cache", "huggingface"))
import json
import glob
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any, Union, List

import numpy as np
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel



# ---------------- Video IO backends ----------------
def _try_import_cv2():
    try:
        import cv2  # type: ignore
        return cv2
    except Exception:
        return None


def _try_import_imageio():
    try:
        import imageio as iio  # type: ignore
        return iio
    except Exception:
        return None


@dataclass
class ClipAlignConfig:
    clip_name: str = "openai/clip-vit-base-patch32"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    sample_fps: Optional[float] = 6.0
    batch_size: int = 32
    local_files_only: bool = False

    # If later you have 3 pose prompts (list of 3 strings), you can enable segmentation.
    assume_equal_pose_segments: bool = False
    num_poses: int = 3


def load_modified_text(txt_path: str) -> str:
    with open(txt_path, "r", encoding="utf-8") as f:
        return f.read().strip()


def _l2_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return x / (x.norm(dim=-1, keepdim=True) + eps)


def read_video_frames(
    video_path: str,
    sample_fps: Optional[float] = 6.0,
) -> Dict[str, Any]:
    """
    Read video and return sampled frames as PIL Images + metadata.
    Uses OpenCV if installed; otherwise falls back to imageio.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    # ---- OpenCV path ----
    cv2 = _try_import_cv2()
    if cv2 is not None:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")

        orig_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_sec = total_frames / orig_fps if orig_fps > 0 else None

        if sample_fps is None:
            step = 1
            used_fps = orig_fps
        else:
            step = max(1, int(round(orig_fps / sample_fps)))
            used_fps = orig_fps / step

        frames: List[Image.Image] = []
        frame_indices: List[int] = []

        idx = 0
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if idx % step == 0:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                frames.append(Image.fromarray(frame_rgb))
                frame_indices.append(idx)
            idx += 1

        cap.release()

        return {
            "frames": frames,
            "frame_indices": frame_indices,
            "orig_fps": float(orig_fps),
            "used_fps": float(used_fps),
            "total_frames": int(total_frames),
            "duration_sec": float(duration_sec) if duration_sec is not None else None,
            "backend": "opencv",
        }

    # ---- imageio fallback ----
    iio = _try_import_imageio()
    if iio is None:
        raise ImportError(
            "No video backend found. Install one of:\n"
            "  pip install opencv-python\n"
            "or\n"
            "  pip install imageio imageio-ffmpeg\n"
        )

    meta = iio.immeta(video_path, plugin="ffmpeg")
    orig_fps = float(meta.get("fps", 30.0))
    frames_np = iio.imread(video_path, plugin="ffmpeg")  # (T,H,W,C)
    total_frames = int(frames_np.shape[0])
    duration_sec = total_frames / orig_fps if orig_fps > 0 else None

    if sample_fps is None:
        step = 1
        used_fps = orig_fps
    else:
        step = max(1, int(round(orig_fps / sample_fps)))
        used_fps = orig_fps / step

    frames: List[Image.Image] = []
    frame_indices: List[int] = []
    for idx in range(0, total_frames, step):
        frames.append(Image.fromarray(frames_np[idx]))
        frame_indices.append(idx)

    return {
        "frames": frames,
        "frame_indices": frame_indices,
        "orig_fps": float(orig_fps),
        "used_fps": float(used_fps),
        "total_frames": int(total_frames),
        "duration_sec": float(duration_sec) if duration_sec is not None else None,
        "backend": "imageio",
    }


@torch.no_grad()
def compute_clip_similarities(
    frames: List[Image.Image],
    prompt_text: Union[str, List[str]],
    cfg: ClipAlignConfig,
) -> Dict[str, Any]:
    """
    CLIP cosine similarity:
      - str prompt -> (N,)
      - list prompts -> (N, K)
    """
    #print("[CLIP] loading model...")
    model = CLIPModel.from_pretrained(
        cfg.clip_name,
        local_files_only=cfg.local_files_only
    ).to(cfg.device).eval()
    #print("[CLIP] loading processor...")
    processor = CLIPProcessor.from_pretrained(
        cfg.clip_name,
        local_files_only=cfg.local_files_only
    )
    #print("[CLIP] ready")

    if isinstance(prompt_text, str):
        texts = [prompt_text]
    else:
        if len(prompt_text) == 0:
            raise ValueError("prompt_text list is empty.")
        texts = prompt_text

    text_inputs = processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(cfg.device)
    text_emb = _l2_normalize(model.get_text_features(**text_inputs))  # (K,D)

    sims_all = []
    bs = cfg.batch_size
    for i in range(0, len(frames), bs):
        batch_frames = frames[i:i + bs]
        img_inputs = processor(images=batch_frames, return_tensors="pt").to(cfg.device)
        img_emb = _l2_normalize(model.get_image_features(**img_inputs))  # (B,D)
        sims = (img_emb @ text_emb.T).detach().cpu()  # (B,K)
        sims_all.append(sims)

    sims_all = torch.cat(sims_all, dim=0).numpy()  # (N,K)
    if isinstance(prompt_text, str):
        sims_all = sims_all[:, 0]  # (N,)

    return {"similarities": sims_all, "texts": texts}


def aggregate_scores(similarities: np.ndarray) -> Dict[str, Any]:
    """Keep it simple for now: global mean + min/max for debugging."""
    return {
        "global_mean": float(np.mean(similarities)),
        "global_min": float(np.min(similarities)),
        "global_max": float(np.max(similarities)),
    }


def evaluate_one_example(
    example_dir: str,
    results_root: str,
    video_name: str,
    text_name: str,
    cfg: ClipAlignConfig,
) -> Dict[str, Any]:
    """
    Evaluate:
      example_dir/video.mp4
      example_dir/modified_text.txt
    Save to:
      results_root/<example_name>/*
    """
    #print(f"[B] evaluating: {example_dir}")
    example_dir = os.path.normpath(example_dir)
    example_name = os.path.basename(example_dir.rstrip(os.sep))
    out_dir = os.path.join(results_root, example_name)
    os.makedirs(out_dir, exist_ok=True)

    video_path = os.path.join(example_dir, video_name)
    text_path = os.path.join(example_dir, text_name)
    #print("[B1] loading text...")

    prompt = load_modified_text(text_path)
    #print("[B2] reading video frames...")

    vid = read_video_frames(video_path, sample_fps=cfg.sample_fps)
    frames = vid["frames"]
    #print("[B3] computing CLIP similarity...")

    clip_res = compute_clip_similarities(frames, prompt, cfg)
    sims = clip_res["similarities"]
    #print("[B4] CLIP done, sims shape:", sims.shape)
    agg = aggregate_scores(sims)

    # Save artifacts
    framewise_path = os.path.join(out_dir, "clip_framewise.npy")
    summary_path = os.path.join(out_dir, "clip_summary.json")
    config_path = os.path.join(out_dir, "config.json")

    np.save(framewise_path, sims)

    summary = {
        "example_name": example_name,
        "example_dir": example_dir,
        "inputs": {"video": video_path, "text": text_path},
        "video_meta": {
            "orig_fps": vid["orig_fps"],
            "used_fps": vid["used_fps"],
            "total_frames": vid["total_frames"],
            "duration_sec": vid["duration_sec"],
            "sampled_frames": len(frames),
            "backend": vid["backend"],
        },
        "clip": {"clip_name": cfg.clip_name, "device": cfg.device},
        "aggregation": agg,
        "saved": {
            "framewise_npy": framewise_path,
            "summary_json": summary_path,
            "config_json": config_path,
        },
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)

    return summary


def evaluate_all_examples(
    project_root: str,
    results_root: str = "results",
    example_glob: str = "example*",
    video_name: str = "video.mp4",
    text_name: str = "modified_text.txt",
    cfg: Optional[ClipAlignConfig] = None,
) -> List[Dict[str, Any]]:
    """
    Find example folders under project_root (example1, example2, ...) and evaluate them all.
    Also writes a summary.csv under results_root.
    """
    cfg = cfg or ClipAlignConfig()
    project_root = os.path.abspath(project_root)
    results_root = os.path.join(project_root, results_root)
    os.makedirs(results_root, exist_ok=True)

    example_dirs = sorted(
        [p for p in glob.glob(os.path.join(project_root, example_glob)) if os.path.isdir(p)]
    )
    #print("[A] found example dirs:", example_dirs)
    all_summaries: List[Dict[str, Any]] = []
    for ex_dir in example_dirs:
        all_summaries.append(
            evaluate_one_example(
                example_dir=ex_dir,
                results_root=results_root,
                video_name=video_name,
                text_name=text_name,
                cfg=cfg,
            )
        )

    # Write summary.csv (simple)
    csv_path = os.path.join(results_root, "clip_summary.csv")
    lines = ["example_name,global_mean,global_min,global_max,sampled_frames,backend\n"]
    for s in all_summaries:
        agg = s["aggregation"]
        vm = s["video_meta"]
        lines.append(
            f'{s["example_name"]},{agg["global_mean"]},{agg["global_min"]},{agg["global_max"]},{vm["sampled_frames"]},{vm["backend"]}\n'
        )
    with open(csv_path, "w", encoding="utf-8") as f:
        f.writelines(lines)

    return all_summaries
