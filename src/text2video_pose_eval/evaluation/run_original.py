import argparse
import os
from pathlib import Path

from .methods import (
    AnatomicalValidityConfig,
    ClipAlignConfig,
    ImageSimilarityConfig,
    PoseOrderingConfig,
    TemporalSmoothnessConfig,
    evaluate_all_examples,
    evaluate_all_examples_anatomical,
    evaluate_all_examples_image_similarity,
    evaluate_all_examples_pose_ordering,
    evaluate_all_examples_temporal,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate original text-to-video outputs against pose prompts."
    )
    parser.add_argument("--examples-dir", default="data/examples", help="Folder containing example*/ directories.")
    parser.add_argument("--results-dir", default="results", help="Folder for evaluation artifacts.")
    parser.add_argument("--clip-model", default="openai/clip-vit-base-patch32", help="CLIP model name or local path.")
    parser.add_argument("--local-files-only", action="store_true", help="Load CLIP from local files only.")
    parser.add_argument("--video-name", default="video.mp4", help="Generated video filename in each example directory.")
    parser.add_argument("--text-name", default="modified_text.txt", help="Prompt filename in each example directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    examples_dir = Path(args.examples_dir).resolve()
    results_dir = Path(args.results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    clip_cfg = ClipAlignConfig(
        clip_name=args.clip_model,
        sample_fps=6.0,
        batch_size=8,
        local_files_only=args.local_files_only,
    )
    evaluate_all_examples(
        project_root=str(examples_dir),
        results_root=str(results_dir),
        example_glob="example*",
        video_name=args.video_name,
        text_name=args.text_name,
        cfg=clip_cfg,
    )

    ts_cfg = TemporalSmoothnessConfig(sample_fps=15.0)
    evaluate_all_examples_temporal(
        project_root=str(examples_dir),
        results_root=str(results_dir),
        example_glob="example*",
        video_name=args.video_name,
        cfg=ts_cfg,
        numeric_sort=True,
        numeric_only=True,
    )

    ssim_cfg = ImageSimilarityConfig(sample_fps=6.0)
    evaluate_all_examples_image_similarity(project_root=str(examples_dir), results_root=str(results_dir), cfg=ssim_cfg)

    order_cfg = PoseOrderingConfig(sample_fps=6.0, ambiguous_margin=0.03)
    evaluate_all_examples_pose_ordering(project_root=str(examples_dir), results_root=str(results_dir), cfg=order_cfg)

    anat_cfg = AnatomicalValidityConfig(sample_fps=6.0)
    evaluate_all_examples_anatomical(project_root=str(examples_dir), results_root=str(results_dir), cfg=anat_cfg)


if __name__ == "__main__":
    main()
